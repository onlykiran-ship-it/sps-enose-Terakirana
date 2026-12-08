"""Persistent stdin/stdout NDJSON worker with dataset_generation protection for Rust GUI."""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any
import numpy as np

from .capabilities import CapabilityBlockedError, DATASET_ORDER, get_capability, guard_capability
from .config import LabConfig, load_config
from .dsp.cleaning import CleaningConfig, clean_recording_channel
from .dsp.convolution import convolve_direct, kernel_frequency_response, make_kernel
from .dsp.features import extract_channel_features, extract_dataset_features
from .dsp.filters import apply_filter, compare_and_recommend_filters
from .dsp.multivariate import (
    apply_drift_compensation,
    compute_pca,
    compute_silhouette_ranking,
    evaluate_classification_groupkfold,
    evaluate_regression_groupkfold,
)
from .dsp.operations import cross_correlate, first_order_inverse_compensate, signal_operation
from .dsp.spectral import compute_fft, compute_stft, compute_welch_psd
from .exporter import export_analysis_bundle, sanitize_json
from .inventory import summarize_dataset_recordings
from .loaders import load_dataset
from .models import RecordingV2
from .validation import run_full_validation_suite


class ENoseWorker:
    """Stateful JSON-RPC-like line worker running 100% Python DSP computations."""

    def __init__(self, cfg: LabConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else load_config()
        self._datasets: dict[str, list[RecordingV2]] = {}
        self._feature_cache: dict[tuple[str, int | None, int | None], dict[str, Any]] = {}
        self.active_dataset_id: str | None = None
        self.dataset_generation: int = 0

    def _get_recordings(self, dataset_id: str) -> list[RecordingV2]:
        if dataset_id not in self._datasets:
            self._datasets[dataset_id] = load_dataset(dataset_id, cfg=self.cfg)
        return self._datasets[dataset_id]

    def _get_recording(self, dataset_id: str, recording_id: str | None = None, recording_index: int = 0) -> RecordingV2:
        recs = self._get_recordings(dataset_id)
        if not recs:
            raise ValueError(f"Dataset '{dataset_id}' has 0 recordings.")
        if recording_id is not None:
            for r in recs:
                if r.recording_id == recording_id:
                    return r
            raise KeyError(f"Recording '{recording_id}' not found in '{dataset_id}'.")
        idx = max(0, min(int(recording_index), len(recs) - 1))
        return recs[idx]

    def _get_features(
        self,
        dataset_id: str,
        max_recordings: int | None = None,
        max_channels: int | None = None,
    ) -> dict[str, Any]:
        key = (dataset_id, max_recordings, max_channels)
        if key not in self._feature_cache:
            recs = self._get_recordings(dataset_id)
            if max_recordings is not None:
                recs = recs[:max_recordings]
            self._feature_cache[key] = extract_dataset_features(
                recs, dataset_id=dataset_id, max_channels=max_channels
            )
        return self._feature_cache[key]

    def _check_generation(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_gen = req.get("dataset_generation")
        if req_gen is not None and int(req_gen) < self.dataset_generation:
            return {
                "ok": False,
                "stale": True,
                "error_code": "STALE_GENERATION",
                "error": f"Request generation {req_gen} < active generation {self.dataset_generation}.",
                "dataset_generation": self.dataset_generation,
            }
        return None

    def _build_cleaning_cfg(self, params: dict[str, Any]) -> CleaningConfig:
        return CleaningConfig(
            long_saturation_policy=str(params.get("long_saturation_policy", "reconstruct_warn")),
            remove_spikes=bool(params.get("remove_spikes", True)),
            spike_window=int(params.get("spike_window", 7)),
            spike_sigma=float(params.get("spike_sigma", 5.0)),
            baseline_mode=str(params.get("baseline_mode", "none")),
            detrend=bool(params.get("detrend", False)),
        )

    def _get_cleaned_signal(
        self,
        rec: RecordingV2,
        channel_name: str,
        params: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        c_cfg = self._build_cleaning_cfg(params)
        raw, cleaned, rep = clean_recording_channel(rec, channel_name, c_cfg)
        if not np.all(np.isfinite(cleaned)):
            valid_idx = np.where(np.isfinite(cleaned))[0]
            if valid_idx.size >= 2:
                cleaned = np.interp(np.arange(cleaned.size), valid_idx, cleaned[valid_idx])
            else:
                cleaned = np.nan_to_num(cleaned, nan=0.0)
        return raw, cleaned, rep.to_dict()

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("request_id")
        cmd = str(req.get("command", "")).strip()
        params = req.get("params") or {}

        try:
            if cmd == "ping":
                res = {
                    "ok": True,
                    "app_name": self.cfg.app_name,
                    "version": self.cfg.version,
                    "python_version": sys.version.split()[0],
                    "active_dataset_id": self.active_dataset_id,
                    "dataset_generation": self.dataset_generation,
                    "cached_datasets": sorted(self._datasets.keys()),
                }
            elif cmd == "get_capabilities":
                res = {
                    "ok": True,
                    "dataset_order": list(DATASET_ORDER),
                    "capabilities": [get_capability(ds).to_dict() for ds in DATASET_ORDER],
                }
            elif cmd == "get_inventory":
                inv_path = self.cfg.exports_root / "dataset_inventory_v2.json"
                if inv_path.exists() and not params.get("force_recompute", False):
                    data = json.loads(inv_path.read_text(encoding="utf-8"))
                    res = {"ok": True, "source": "cached_inventory_json", "inventory": data}
                else:
                    entries = [
                        summarize_dataset_recordings(ds, self._get_recordings(ds)).to_dict()
                        for ds in DATASET_ORDER
                    ]
                    res = {
                        "ok": True,
                        "source": "live_computed",
                        "inventory": {
                            "app_name": self.cfg.app_name,
                            "version": self.cfg.version,
                            "n_datasets": len(entries),
                            "total_recordings": sum(e["n_recordings"] for e in entries),
                            "datasets": entries,
                        },
                    }
            elif cmd == "select_dataset":
                ds_id = str(params["dataset_id"])
                req_gen = params.get("dataset_generation", req.get("dataset_generation"))
                if req_gen is not None and int(req_gen) > self.dataset_generation:
                    self.dataset_generation = int(req_gen)
                else:
                    self.dataset_generation += 1

                recs = self._get_recordings(ds_id)
                self.active_dataset_id = ds_id
                cap = get_capability(ds_id)
                rec_summaries = [
                    {
                        "recording_id": r.recording_id,
                        "label": r.label,
                        "label_code": r.label_code,
                        "n_samples": r.n_samples,
                        "n_invalid": r.audit.n_invalid_total,
                        "n_spikes": r.audit.n_spikes_total,
                        "has_warnings": bool(r.audit.warning_channels),
                        "has_excluded": bool(r.audit.excluded_channels),
                        "gas_channels": [c.name for c in r.gas_channels],
                        "env_channels": [c.name for c in r.env_channels],
                    }
                    for r in recs
                ]
                res = {
                    "ok": True,
                    "dataset_id": ds_id,
                    "dataset_generation": self.dataset_generation,
                    "capability": cap.to_dict(),
                    "summary": summarize_dataset_recordings(ds_id, recs).to_dict(),
                    "recordings": rec_summaries,
                }
            elif cmd == "shutdown":
                res = {"ok": True, "shutting_down": True}
            elif cmd == "run_validation_center":
                res = {"ok": True, "validation": run_full_validation_suite()}
            else:
                stale = self._check_generation(req)
                if stale is not None:
                    stale["request_id"] = req_id
                    return sanitize_json(stale)
                res = self._handle_dataset_command(cmd, params)

            res["request_id"] = req_id
            res.setdefault("dataset_generation", self.dataset_generation)
            return sanitize_json(res)

        except CapabilityBlockedError as exc:
            return sanitize_json({
                "ok": False,
                "request_id": req_id,
                "dataset_generation": self.dataset_generation,
                "error_code": "CAPABILITY_BLOCKED",
                "error": str(exc),
            })
        except (KeyError, ValueError, FileNotFoundError) as exc:
            return sanitize_json({
                "ok": False,
                "request_id": req_id,
                "dataset_generation": self.dataset_generation,
                "error_code": "INVALID_REQUEST",
                "error": str(exc),
            })
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            return sanitize_json({
                "ok": False,
                "request_id": req_id,
                "dataset_generation": self.dataset_generation,
                "error_code": "INTERNAL_ERROR",
                "error": str(exc),
            })

    def _handle_dataset_command(self, cmd: str, params: dict[str, Any]) -> dict[str, Any]:
        ds_id = str(params.get("dataset_id") or self.active_dataset_id or "beef")
        cap = get_capability(ds_id)

        if cmd == "get_recording_detail":
            rec = self._get_recording(ds_id, params.get("recording_id"), params.get("recording_index", 0))
            max_ch = int(params.get("max_channels", 12))
            gas_traces = {
                ch.name: rec.gas_data[:, idx].tolist()
                for idx, ch in enumerate(rec.gas_channels[:max_ch])
            }
            env_traces = (
                {ch.name: rec.env_data[:, idx].tolist() for idx, ch in enumerate(rec.env_channels)}
                if rec.env_data is not None
                else {}
            )
            return {
                "ok": True,
                "dataset_id": ds_id,
                "capability": cap.to_dict(),
                "recording": rec.to_metadata_dict(),
                "axis_values": rec.axis.values.tolist(),
                "gas_traces": gas_traces,
                "env_traces": env_traces,
                "targets_summary": {
                    k: (v.tolist()[:20] if isinstance(v, np.ndarray) else v)
                    for k, v in rec.targets.items()
                } if not cap.restricted_mode else {"restricted_mode": True},
            }

        if cmd == "run_cleaning":
            rec = self._get_recording(ds_id, params.get("recording_id"), params.get("recording_index", 0))
            ch_name = str(params.get("channel_name") or rec.gas_channels[0].name)
            raw_copy, _ = rec.get_channel_copy(ch_name)
            _, cleaned, rep = clean_recording_channel(rec, ch_name, self._build_cleaning_cfg(params))
            return {
                "ok": True,
                "dataset_id": ds_id,
                "recording_id": rec.recording_id,
                "channel_name": ch_name,
                "axis_values": rec.axis.values.tolist(),
                "axis_label": cap.axis_label,
                "raw": raw_copy.tolist(),
                "cleaned": cleaned.tolist(),
                "report": rep.to_dict(),
            }

        if cmd == "run_signal_operation":
            rec = self._get_recording(ds_id, params.get("recording_id"), params.get("recording_index", 0))
            ch1 = str(params.get("channel_1") or rec.gas_channels[0].name)
            ch2_default = rec.gas_channels[1].name if len(rec.gas_channels) > 1 else ch1
            ch2 = str(params.get("channel_2") or ch2_default)
            op = str(params.get("op", "sub"))
            _, x1, rep1 = self._get_cleaned_signal(rec, ch1, params)
            _, x2, _ = self._get_cleaned_signal(rec, ch2, params)
            dt = float(rec.axis.nominal_dt or 1.0)

            if op == "cross_correlate":
                tpl_len = max(5, min(len(x2) // 4, int(params.get("template_len", 60))))
                cc = cross_correlate(x1, x2[:tpl_len], demean=bool(params.get("demean", True)))
                return {
                    "ok": True,
                    "op": op,
                    "lags": cc["lags"].tolist(),
                    "output": cc["correlation"].tolist(),
                    "peak_lag": cc["peak_lag"],
                    "peak_value": cc["peak_value"],
                    "x1": x1.tolist(),
                    "x2": x2.tolist(),
                    "cleaning_report": rep1,
                }
            if op == "first_order_inverse":
                inv = first_order_inverse_compensate(
                    x1,
                    tau=float(params.get("tau", 10.0)),
                    dt=dt,
                    sg_window=int(params.get("sg_window", 9)),
                )
                return {
                    "ok": True,
                    "op": op,
                    "axis_values": rec.axis.values.tolist(),
                    "x1": x1.tolist(),
                    "output": inv["compensated"].tolist(),
                    "dy_dt": inv["dy_dt"].tolist(),
                    "tau": inv["tau"],
                    "cleaning_report": rep1,
                }

            _, ch1_info = rec.get_channel_copy(ch1)
            _, ch2_info = rec.get_channel_copy(ch2)
            op_res = signal_operation(
                x1,
                op=op,
                x2=x2,
                w1=float(params.get("w1", 0.5)),
                w2=float(params.get("w2", 0.5)),
                dt=dt,
                unit1=ch1_info.unit,
                unit2=ch2_info.unit,
                allow_unit_mismatch=bool(params.get("allow_unit_mismatch", False)),
            )
            return {
                "ok": True,
                "op": op,
                "axis_values": rec.axis.values.tolist(),
                "axis_label": cap.axis_label,
                "x1": x1.tolist(),
                "x2": x2.tolist(),
                "output": op_res["output"].tolist(),
                "rms_input": op_res["rms_input"],
                "rms_output": op_res["rms_output"],
                "energy_output": op_res["energy_output"],
                "warnings": op_res["warnings"],
                "cleaning_report": rep1,
            }

        if cmd == "run_convolution":
            rec = self._get_recording(ds_id, params.get("recording_id"), params.get("recording_index", 0))
            ch_name = str(params.get("channel_name") or rec.gas_channels[0].name)
            _, cleaned, rep = self._get_cleaned_signal(rec, ch_name, params)
            dt = float(rec.axis.nominal_dt or 1.0)
            fs = float(rec.axis.nominal_fs or 1.0)
            kernel_kind = str(params.get("kernel_kind", "gaussian"))
            size = int(params.get("size", 11))
            sigma = float(params.get("sigma", 2.0))
            polyorder = int(params.get("polyorder", 2))
            mode = str(params.get("mode", "same"))
            boundary = str(params.get("boundary", "odd_sym"))

            h = make_kernel(kernel_kind, size=size, sigma=sigma, polyorder=polyorder, dt=dt)
            y = convolve_direct(cleaned, h, mode=mode, boundary=boundary)
            fr = kernel_frequency_response(h, fs=fs) if cap.is_regular_sampling else None
            return {
                "ok": True,
                "dataset_id": ds_id,
                "recording_id": rec.recording_id,
                "channel_name": ch_name,
                "kernel_kind": kernel_kind,
                "kernel": h.tolist(),
                "delay_samples": (len(h) - 1) / 2.0,
                "mode": mode,
                "boundary": boundary,
                "axis_values": rec.axis.values.tolist(),
                "cleaned": cleaned.tolist(),
                "convolved": y.tolist(),
                "freq_response": {
                    "freqs": fr["freqs"].tolist(),
                    "mag_db": fr["mag_db"].tolist(),
                    "freq_unit": cap.frequency_unit,
                } if fr is not None else None,
                "cleaning_report": rep,
            }

        if cmd == "run_filter_lab":
            rec = self._get_recording(ds_id, params.get("recording_id"), params.get("recording_index", 0))
            ch_name = str(params.get("channel_name") or rec.gas_channels[0].name)
            raw, cleaned, rep = self._get_cleaned_signal(rec, ch_name, params)
            filter_name = str(params.get("filter_name", "savgol"))

            cutoff = params.get("cutoff", 0.1)
            if isinstance(cutoff, list):
                cutoff = (float(cutoff[0]), float(cutoff[1]))
            else:
                cutoff = float(cutoff)

            diag = apply_filter(
                cleaned,
                filter_name=filter_name,
                fs=rec.axis.nominal_fs,
                dt=rec.axis.nominal_dt,
                raw_values=raw,
                dataset_id=ds_id,
                is_regular_axis=rec.axis.is_regular,
                has_valid_nyquist=rec.axis.has_valid_nyquist,
                cutoff_in_hz=bool(params.get("cutoff_in_hz", True)),
                size=int(params.get("size", 11)),
                sigma=float(params.get("sigma", 2.0)),
                polyorder=int(params.get("polyorder", 2)),
                n_sigma=float(params.get("n_sigma", 3.0)),
                trim_frac=float(params.get("trim_frac", 0.2)),
                cutoff=cutoff,
                order=int(params.get("order", 4)),
                numtaps=int(params.get("numtaps", 31)),
                window=str(params.get("window", "hamming")),
                zero_phase=bool(params.get("zero_phase", True)),
            )

            recs_list = None
            if bool(params.get("include_recommendations", True)):
                recs_list = [
                    r.to_dict()
                    for r in compare_and_recommend_filters(
                        cleaned,
                        fs=rec.axis.nominal_fs,
                        dt=rec.axis.nominal_dt,
                        raw_values=raw,
                        dataset_id=ds_id,
                        is_regular_axis=rec.axis.is_regular,
                        has_valid_nyquist=rec.axis.has_valid_nyquist,
                    )
                ]

            return {
                "ok": True,
                "dataset_id": ds_id,
                "recording_id": rec.recording_id,
                "channel_name": ch_name,
                "axis_values": rec.axis.values.tolist(),
                "axis_label": cap.axis_label,
                "frequency_unit": cap.frequency_unit,
                "raw": raw.tolist(),
                "cleaned": cleaned.tolist(),
                "filtered": diag.filtered.tolist(),
                "residual": diag.residual.tolist(),
                "local_deviation": diag.local_deviation.tolist(),
                "cleaning_report": rep,
                "diagnostics": diag.to_summary_dict(),
                "recommendations": recs_list,
            }

        if cmd == "run_spectral":
            rec = self._get_recording(ds_id, params.get("recording_id"), params.get("recording_index", 0))
            ch_name = str(params.get("channel_name") or rec.gas_channels[0].name)
            _, cleaned, rep = self._get_cleaned_signal(rec, ch_name, params)
            fs = float(rec.axis.nominal_fs or 1.0)
            window = str(params.get("window", "hann"))
            nfft = params.get("nfft")
            nperseg = int(params.get("nperseg", min(128, max(16, len(cleaned) // 4))))
            overlap = float(params.get("overlap_frac", 0.5))

            fft_res = compute_fft(
                cleaned,
                fs=fs,
                window=window,
                nfft=int(nfft) if nfft else None,
                dataset_id=ds_id,
                is_regular_axis=rec.axis.is_regular,
            )
            psd_res = compute_welch_psd(
                cleaned,
                fs=fs,
                nperseg=nperseg,
                overlap_frac=overlap,
                window=window,
                dataset_id=ds_id,
                is_regular_axis=rec.axis.is_regular,
            )
            stft_res = None
            if cap.supports_stft and bool(params.get("include_stft", True)) and len(cleaned) >= 16:
                stft_res = compute_stft(
                    cleaned,
                    fs=fs,
                    nperseg=min(64, max(8, len(cleaned) // 4)),
                    overlap_frac=0.75,
                    window=window,
                    dataset_id=ds_id,
                    is_regular_axis=rec.axis.is_regular,
                )

            return {
                "ok": True,
                "dataset_id": ds_id,
                "recording_id": rec.recording_id,
                "channel_name": ch_name,
                "freq_unit": cap.frequency_unit,
                "fft": {
                    "freqs": fft_res["freqs"].tolist(),
                    "magnitude": fft_res["magnitude"].tolist(),
                    "magnitude_db": fft_res["magnitude_db"].tolist(),
                    "n_data": fft_res["n_data"],
                    "nfft": fft_res["nfft"],
                    "zero_padded": fft_res["zero_padded"],
                    "df_physical": fft_res["df_physical"],
                    "df_grid": fft_res["df_grid"],
                    "dominant_freq": fft_res["dominant_freq"],
                    "dominant_magnitude": fft_res["dominant_magnitude"],
                    "parseval": fft_res["parseval"],
                },
                "welch": {
                    "freqs": psd_res["freqs"].tolist(),
                    "psd": psd_res["psd"].tolist(),
                    "psd_db": psd_res["psd_db"].tolist(),
                    "nperseg": psd_res["nperseg"],
                    "df_segment": psd_res["df_segment"],
                },
                "stft": {
                    "freqs": stft_res["freqs"].tolist(),
                    "times": stft_res["times"].tolist(),
                    "magnitude_db": stft_res["magnitude_db"].tolist(),
                    "colormap": stft_res["colormap"],
                } if stft_res is not None else None,
                "cleaning_report": rep,
            }

        if cmd == "run_features":
            rec = self._get_recording(ds_id, params.get("recording_id"), params.get("recording_index", 0))
            ch_name = str(params.get("channel_name") or rec.gas_channels[0].name)
            _, cleaned, rep = self._get_cleaned_signal(rec, ch_name, params)
            ch_feats = extract_channel_features(
                cleaned,
                dt=float(rec.axis.nominal_dt or 1.0),
                fs=float(rec.axis.nominal_fs or 1.0),
                axis_unit=cap.axis_unit,
                phases=rec.phases,
                include_spectral=cap.supports_fft,
            )
            max_recs = int(params.get("max_recordings", 60))
            max_ch = int(params.get("max_channels", 8))
            ds_feats = self._get_features(ds_id, max_recordings=max_recs, max_channels=max_ch)
            return {
                "ok": True,
                "dataset_id": ds_id,
                "recording_id": rec.recording_id,
                "channel_name": ch_name,
                "channel_features": ch_feats,
                "dataset_feature_shape": list(ds_feats["X"].shape),
                "feature_names": ds_feats["feature_names"][:30],
                "fusion_mode": ds_feats["fusion_mode"],
                "cleaning_report": rep,
            }

        if cmd == "run_pca":
            max_recs = int(params.get("max_recordings", 120))
            max_ch = int(params.get("max_channels", 10))
            n_comp = int(params.get("n_components", 5))
            ds_feats = self._get_features(ds_id, max_recordings=max_recs, max_channels=max_ch)
            pca = compute_pca(ds_feats["X"], ds_feats["feature_names"], n_components=n_comp)
            return {
                "ok": True,
                "dataset_id": ds_id,
                "n_samples": pca["n_samples"],
                "n_features": pca["n_features"],
                "explained_variance_ratio": pca["explained_variance_ratio"].tolist(),
                "cumulative_variance_ratio": pca["cumulative_variance_ratio"].tolist(),
                "scores_pc1": pca["scores"][:, 0].tolist(),
                "scores_pc2": pca["scores"][:, 1].tolist() if pca["scores"].shape[1] > 1 else [],
                "labels": ds_feats["labels"],
                "recording_ids": ds_feats["recording_ids"],
                "top_loadings": pca["top_loadings"],
                "restricted_mode": cap.restricted_mode,
            }

        if cmd == "run_dataset_specific":
            return self._run_dataset_specific(ds_id, params)

        if cmd == "run_drift_compensation":
            guard_capability(ds_id, "drift_compensation")
            max_recs = params.get("max_recordings")
            max_ch = int(params.get("max_channels", 12))
            ds_feats = self._get_features(ds_id, max_recordings=max_recs, max_channels=max_ch)
            X = ds_feats["X"]
            chems = np.array([m["chemical"] for m in ds_feats["metadata"]])
            batches = np.array([m["batch"] for m in ds_feats["metadata"]])
            reps = np.array([m["replicate"] for m in ds_feats["metadata"]])

            sil = compute_silhouette_ranking(X, chems, batches)
            cal_mask = reps <= 2
            eval_mask = ~cal_mask
            method = str(params.get("method", "affine"))
            cal_chems = params.get("calibration_chemicals") or sil["recommended_calibration_chemicals"]
            drift_res = apply_drift_compensation(
                X[cal_mask],
                batches[cal_mask],
                chems[cal_mask],
                X[eval_mask],
                batches[eval_mask],
                method=method,
                calibration_chemicals=cal_chems,
            )
            pca_before = compute_pca(X[eval_mask], ds_feats["feature_names"], n_components=2)
            pca_after = compute_pca(drift_res["X_eval_corrected"], ds_feats["feature_names"], n_components=2)
            return {
                "ok": True,
                "dataset_id": ds_id,
                "method": method,
                "silhouette": sil,
                "calibration_chemicals_used": drift_res["calibration_chemicals_used"],
                "n_eval": int(np.sum(eval_mask)),
                "eval_batches": batches[eval_mask].tolist(),
                "eval_chemicals": chems[eval_mask].tolist(),
                "before_pc1": pca_before["scores"][:, 0].tolist(),
                "before_pc2": pca_before["scores"][:, 1].tolist(),
                "after_pc1": pca_after["scores"][:, 0].tolist(),
                "after_pc2": pca_after["scores"][:, 1].tolist(),
            }

        if cmd == "run_ml_eval":
            task = str(params.get("task", "classification"))
            max_recs = params.get("max_recordings")
            max_ch = int(params.get("max_channels", 10))
            ds_feats = self._get_features(ds_id, max_recordings=max_recs, max_channels=max_ch)
            if task == "regression":
                target_key = str(params.get("target_key", "Gas A"))
                if ds_id == "beef":
                    # Windowed TVC regression grouped by cut
                    recs = self._get_recordings(ds_id)
                    X_rows, y_tvc, groups = [], [], []
                    for rec in recs:
                        tvc = rec.targets["TVC"]
                        for w_i in range(10):
                            s0, s1 = w_i * 222, (w_i + 1) * 222
                            X_rows.append(np.mean(rec.gas_data[s0:s1, :], axis=0))
                            y_tvc.append(float(np.mean(tvc[s0:s1])))
                            groups.append(rec.group_id)
                    res_reg = evaluate_regression_groupkfold(
                        np.vstack(X_rows), np.array(y_tvc), groups, ds_id,
                        alpha=float(params.get("alpha", 1.0)), n_splits=int(params.get("n_splits", 6)),
                    )
                else:
                    y_arr = np.array([float(m[target_key]) for m in ds_feats["metadata"]], dtype=float)
                    res_reg = evaluate_regression_groupkfold(
                        ds_feats["X"], y_arr, ds_feats["groups"], ds_id,
                        alpha=float(params.get("alpha", 1.0)), n_splits=int(params.get("n_splits", 5)),
                    )
                return {"ok": True, "task": "regression", "result": res_reg}

            res_clf = evaluate_classification_groupkfold(
                ds_feats["X"],
                ds_feats["labels"],
                ds_feats["groups"],
                ds_id,
                model_name=str(params.get("model", "lda")),
                n_splits=int(params.get("n_splits", 5)),
                k_neighbors=int(params.get("k_neighbors", 5)),
            )
            return {"ok": True, "task": "classification", "result": res_clf}

        if cmd == "export_results":
            rec = self._get_recording(ds_id, params.get("recording_id"), params.get("recording_index", 0))
            ch_name = str(params.get("channel_name") or rec.gas_channels[0].name)
            filter_name = str(params.get("filter_name", "savgol"))
            f_params = dict(params.get("filter_params") or {})
            res_exp = export_analysis_bundle(
                recording=rec,
                channel_name=ch_name,
                output_dir=params.get("output_dir"),
                cfg=self.cfg,
                cleaning_cfg=self._build_cleaning_cfg(params),
                filter_name=filter_name,
                filter_params=f_params,
                include_png=bool(params.get("include_png", True)),
                include_svg=bool(params.get("include_svg", True)),
                include_signals_csv=bool(params.get("include_signals_csv", True)),
                include_features_csv=bool(params.get("include_features_csv", True)),
                include_summary_json=bool(params.get("include_summary_json", True)),
                prefix=params.get("prefix"),
            )
            return {"ok": True, "export": res_exp}

        raise ValueError(f"Unknown command '{cmd}'.")

    def _run_dataset_specific(self, ds_id: str, params: dict[str, Any]) -> dict[str, Any]:
        recs = self._get_recordings(ds_id)
        cap = get_capability(ds_id)
        rec = self._get_recording(ds_id, params.get("recording_id"), params.get("recording_index", 0))

        if ds_id == "beef":
            tvc = rec.targets["TVC"]
            qlbl = rec.targets["quality_label_series"]
            counts = {f"Class_{k}": int(np.sum(qlbl == k)) for k in (1, 2, 3, 4)}
            return {
                "ok": True,
                "dataset_id": ds_id,
                "title": "Beef Spoilage TVC & Quality Trajectory",
                "x": rec.axis.values.tolist(),
                "y": tvc.tolist(),
                "x_label": "Time (s)",
                "y_label": "TVC (log CFU/g)",
                "details": {"cut": rec.label, "class_minute_counts": counts},
            }

        if ds_id == "pork":
            codes = sorted({str(r.label_code) for r in recs})
            means = []
            for code in codes:
                sub = [np.mean(r.gas_data) for r in recs if r.label_code == code]
                means.append(float(np.mean(sub)))
            return {
                "ok": True,
                "dataset_id": ds_id,
                "title": "Pork Adulteration S000..S100 Mean Sensor Response",
                "x": list(range(len(codes))),
                "y": means,
                "categories": codes,
                "x_label": "Composition Code",
                "y_label": "Mean ADC Count",
                "details": {
                    "sample_and_hold_pct": rec.audit.sample_and_hold_pct,
                    "label_conflict_note": cap.label_conflict_note,
                },
            }

        if ds_id == "nh3_h2":
            gas_a = [float(r.targets["Gas A"]) for r in recs]
            gas_b = [float(r.targets["Gas B"]) for r in recs]
            peak_ch1 = [float(np.max(r.gas_data[:, 0])) for r in recs]
            return {
                "ok": True,
                "dataset_id": ds_id,
                "title": "NH3-H2 Mixture Concentration Blocks (35 Blocks)",
                "x": gas_a,
                "y": peak_ch1,
                "extra_gas_b": gas_b,
                "x_label": "Gas A / NH3 (ppm)",
                "y_label": "Feature 1 Peak",
                "details": {"n_blocks": len(recs), "axis_note": "sample_index (no Hz)"},
            }

        if ds_id == "explosives":
            # Restricted academic mode: generic waveform rise/decay dynamics only
            sig = rec.gas_data[:, 3] if rec.gas_data.shape[1] > 3 else rec.gas_data[:, 0]
            peak = float(np.max(sig))
            idx_63 = int(np.argmax(sig >= 0.632 * peak)) if peak > 0 else 0
            return {
                "ok": True,
                "dataset_id": ds_id,
                "title": "Restricted Generic Waveform Transient Dynamics (Tau Estimate)",
                "x": rec.axis.values.tolist(),
                "y": sig.tolist(),
                "x_label": "Time (s)",
                "y_label": "MOX_4 Waveform",
                "details": {
                    "restricted_mode": True,
                    "restriction_reason": cap.restriction_reason,
                    "tau_63pct_s": float(rec.axis.values[idx_63]),
                },
            }

        if ds_id == "polymer":
            _, cln, _ = clean_recording_channel(rec, rec.gas_channels[0].name)
            h_d = make_kernel("savgol_deriv", size=9, polyorder=2, dt=30.0)
            deriv = convolve_direct(cln, h_d, mode="same", boundary="odd_sym")
            return {
                "ok": True,
                "dataset_id": ds_id,
                "title": "Polymer Vapor Periodic Cycle Derivative (dR/dt)",
                "x": (rec.axis.values / 3600.0).tolist(),
                "y": deriv.tolist(),
                "x_label": "Time (h)",
                "y_label": "dR/dt (Ohm/s)",
                "details": {"ida_array": rec.recording_id, "n_samples": rec.n_samples},
            }

        if ds_id == "staircase":
            sig = rec.gas_data[:, 0]
            dv = float(rec.axis.nominal_dt or 0.2)
            dr_dv = np.gradient(sig, dv)
            return {
                "ok": True,
                "dataset_id": ds_id,
                "title": "Staircase Thermal Modulation Sensitivity dR/dV (2.6..5.4 V)",
                "x": rec.axis.values.tolist(),
                "y": dr_dv.tolist(),
                "x_label": "Heater Voltage (V)",
                "y_label": "dR/dV (response/V)",
                "details": {"odor_label": rec.label, "dv_V": dv, "frequency_unit": "cycles/V"},
            }

        if ds_id == "calibration":
            n_5000 = sum(1 for r in recs if r.audit.n_error_code_total > 0)
            b1 = sum(1 for r in recs if r.targets.get("batch") == "batch_1")
            b2 = sum(1 for r in recs if r.targets.get("batch") == "batch_2")
            return {
                "ok": True,
                "dataset_id": ds_id,
                "title": "Calibration -5000 Audit & Batch Distribution",
                "x": rec.axis.values.tolist(),
                "y": rec.gas_data[:, 0].tolist(),
                "x_label": "Time (s)",
                "y_label": "Gas_01",
                "details": {"batch_1_count": b1, "batch_2_count": b2, "files_with_minus5000": n_5000},
            }

        # fruit
        comm_counts: dict[str, int] = {}
        for r in recs:
            c = str(r.targets.get("commodity", "unknown"))
            comm_counts[c] = comm_counts.get(c, 0) + 1
        dts = np.diff(rec.axis.values)
        return {
            "ok": True,
            "dataset_id": ds_id,
            "title": "Fruit/Veg Async Multi-Rate Gap Profile (No Raw Interpolation)",
            "x": list(range(len(dts))),
            "y": dts.tolist(),
            "x_label": "Sample Step",
            "y_label": "Observed dt (s)",
            "details": {"commodity_streams": comm_counts, "fusion_mode": cap.feature_alignment_mode},
        }


def run_stdio_worker() -> int:
    """Run persistent NDJSON request/response loop over stdin/stdout."""
    worker = ENoseWorker()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            err_resp = sanitize_json({
                "ok": False,
                "error_code": "JSON_DECODE_ERROR",
                "error": str(exc),
            })
            sys.stdout.write(json.dumps(err_resp, allow_nan=False) + "\n")
            sys.stdout.flush()
            continue

        resp = worker.handle_request(req)
        sys.stdout.write(json.dumps(resp, allow_nan=False) + "\n")
        sys.stdout.flush()
        if req.get("command") == "shutdown":
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stdio_worker())
