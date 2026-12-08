"""Stage 4b: Time-domain & Spectral Feature Extraction (including async Fruit sample_id+label fusion)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any
import numpy as np

from ..capabilities import get_capability
from ..models import PhaseSegment, RecordingV2
from .cleaning import CleaningConfig, clean_signal


def extract_channel_features(
    signal: np.ndarray,
    dt: float = 1.0,
    fs: float = 1.0,
    axis_unit: str = "s",
    phases: list[PhaseSegment] | None = None,
    k_dft: int = 5,
    include_spectral: bool = True,
) -> dict[str, float]:
    """Extract time-domain (or voltage-domain) and spectral features from a cleaned 1D channel."""
    x = np.asarray(signal, dtype=np.float64)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        finite = np.array([0.0], dtype=np.float64)
    if not np.all(np.isfinite(x)):
        # Local linear fill if residual NaNs remain from excluded/warned channels
        idx_valid = np.where(np.isfinite(x))[0]
        if idx_valid.size >= 2:
            x = np.interp(np.arange(x.size), idx_valid, x[idx_valid])
        else:
            x = np.nan_to_num(x, nan=float(np.mean(finite)))

    n = x.size
    eff_dt = float(dt if dt > 0 else 1.0)
    eff_fs = float(fs if fs > 0 else 1.0 / eff_dt)

    # Baseline segment
    base_seg = next((p for p in (phases or []) if p.name == "baseline"), None)
    b0, b1 = (base_seg.start_idx, base_seg.end_idx) if base_seg else (0, max(1, min(n, max(3, n // 10))))
    b0 = max(0, min(b0, n - 1))
    b1 = max(b0 + 1, min(b1, n))
    y0 = float(np.mean(x[b0:b1]))
    x_rel = x - y0

    mean_v = float(np.mean(x))
    std_v = float(np.std(x))
    min_v = float(np.min(x))
    max_v = float(np.max(x))
    delta_v = float(max_v - min_v)
    peak_abs = float(np.max(np.abs(x_rel)))
    auc_v = float(np.trapezoid(x_rel, dx=eff_dt)) if n > 1 else 0.0

    # Gradient max |dR/dt| or |dR/dV|
    if n >= 2:
        grad = np.gradient(x, eff_dt)
        max_abs_grad = float(np.max(np.abs(grad)))
    else:
        max_abs_grad = 0.0

    steady_n = max(1, int(np.ceil(0.1 * n)))
    steady_v = float(np.mean(x[-steady_n:]))
    energy = float(np.sum(x_rel ** 2))

    # 10%-90% rise time to peak along axis
    if peak_abs > 1e-12 and n > 2:
        idx_peak = int(np.argmax(np.abs(x_rel)))
        seg_rise = np.abs(x_rel[: idx_peak + 1])
        i10 = np.argmax(seg_rise >= 0.1 * peak_abs)
        i90 = np.argmax(seg_rise >= 0.9 * peak_abs)
        rise_10_90 = float(max(0, i90 - i10) * eff_dt)
    else:
        rise_10_90 = 0.0

    grad_name = "max_abs_dR_dV" if axis_unit == "V" else "max_abs_dR_dt"
    feats: dict[str, float] = {
        "mean": mean_v,
        "std": std_v,
        "min": min_v,
        "max": max_v,
        "delta": delta_v,
        "peak_rel": peak_abs,
        "auc": auc_v,
        grad_name: max_abs_grad,
        "steady": steady_v,
        "rise_10_90": rise_10_90,
        "energy": energy,
    }

    if include_spectral and n >= 4:
        spec = np.fft.rfft(x_rel)
        freqs = np.fft.rfftfreq(n, d=eff_dt)
        mag = np.abs(spec)
        power = mag ** 2
        if mag.size > 1:
            dom_idx = int(np.argmax(mag[1:]) + 1)
            dom_freq = float(freqs[dom_idx])
        else:
            dom_freq = 0.0
        total_p = float(np.sum(power[1:])) if power.size > 1 else 0.0
        mid = max(2, freqs.size // 2)
        band_low = float(np.sum(power[1:mid])) if mid > 1 else 0.0
        band_high = float(np.sum(power[mid:])) if mid < power.size else 0.0
        centroid = float(np.sum(freqs[1:] * power[1:]) / total_p) if total_p > 1e-15 else 0.0

        feats["dominant_freq"] = dom_freq
        feats["band_power_low"] = band_low
        feats["band_power_high"] = band_high
        feats["spectral_centroid"] = centroid

        for k in range(1, k_dft + 1):
            feats[f"dft_mag_{k}"] = float(mag[k] / n) if k < mag.size else 0.0

    return feats


def _build_fruit_async_feature_matrix(
    recordings: list[RecordingV2],
    cleaning_cfg: CleaningConfig,
) -> dict[str, Any]:
    """Fuse Fruit MOS + NIR features strictly by (commodity, sample_id, label) without interpolating raw timelines."""
    # Group streams by (commodity, sample_id, label)
    grouped: dict[tuple[str, str, str], dict[str, RecordingV2]] = defaultdict(dict)
    for rec in recordings:
        comm = str(rec.targets.get("commodity", "unknown"))
        sid = str(rec.targets.get("sample_id", rec.recording_id))
        lbl = str(rec.label or "Unknown")
        sensor = str(rec.targets.get("sensor_family", "sensor"))
        grouped[(comm, sid, lbl)][sensor] = rec

    all_sensor_keys = sorted({s for m in grouped.values() for s in m.keys()})
    # Build canonical feature schema across sensors
    sample_rows: list[dict[str, float]] = []
    labels: list[str] = []
    groups: list[str] = []
    rec_ids: list[str] = []
    meta_rows: list[dict[str, Any]] = []

    for (comm, sid, lbl), sensor_map in sorted(grouped.items()):
        if lbl == "Unknown":
            continue
        row_feats: dict[str, float] = {}
        for sensor in all_sensor_keys:
            rec = sensor_map.get(sensor)
            if rec is None:
                continue
            for ch_idx, ch in enumerate(rec.gas_channels):
                _, cleaned, _ = clean_signal(rec.gas_data[:, ch_idx], cfg=cleaning_cfg, channel_name=ch.name)
                # Asynchronous stream: spectral features blocked (include_spectral=False)
                ch_feats = extract_channel_features(
                    cleaned,
                    dt=1.0,
                    fs=1.0,
                    axis_unit="sample",
                    phases=rec.phases,
                    include_spectral=False,
                )
                for fk, fv in ch_feats.items():
                    row_feats[f"{sensor}_{ch.name}_{fk}"] = fv
        if row_feats:
            sample_rows.append(row_feats)
            labels.append(lbl)
            groups.append(f"{comm}_{sid}")
            rec_ids.append(f"{comm}_{sid}_{lbl}")
            meta_rows.append({"commodity": comm, "sample_id": sid, "label": lbl})

    feature_names = sorted({k for r in sample_rows for k in r.keys()})
    X = np.zeros((len(sample_rows), len(feature_names)), dtype=np.float64)
    for i, r in enumerate(sample_rows):
        for j, fn in enumerate(feature_names):
            X[i, j] = r.get(fn, 0.0)

    return {
        "X": X,
        "feature_names": feature_names,
        "labels": labels,
        "groups": groups,
        "recording_ids": rec_ids,
        "metadata": meta_rows,
        "fusion_mode": "async_sample_id_label_no_raw_interpolation",
    }


def extract_dataset_features(
    recordings: list[RecordingV2],
    dataset_id: str,
    cleaning_cfg: CleaningConfig | None = None,
    k_dft: int = 5,
    max_channels: int | None = None,
) -> dict[str, Any]:
    """Extract clean feature matrix X (n_samples, n_features) for any of the 8 datasets."""
    cap = get_capability(dataset_id)
    c_cfg = cleaning_cfg if cleaning_cfg is not None else CleaningConfig(long_saturation_policy="reconstruct_warn")

    if cap.feature_alignment_mode == "async_sample_id_label":
        return _build_fruit_async_feature_matrix(recordings, c_cfg)

    rows: list[list[float]] = []
    feature_names: list[str] = []
    labels: list[str | None] = []
    groups: list[str] = []
    rec_ids: list[str] = []
    metadata: list[dict[str, Any]] = []

    dt = float(cap.nominal_dt or 1.0)
    fs = float(cap.nominal_fs or 1.0)
    include_spec = cap.supports_fft

    for r_idx, rec in enumerate(recordings):
        ch_list = rec.gas_channels[:max_channels] if max_channels else rec.gas_channels
        vec: list[float] = []
        cur_names: list[str] = []
        for c_i, ch in enumerate(ch_list):
            _, cleaned, _ = clean_signal(
                rec.gas_data[:, c_i], cfg=c_cfg, channel_name=ch.name, phases=rec.phases
            )
            fdict = extract_channel_features(
                cleaned,
                dt=dt,
                fs=fs,
                axis_unit=cap.axis_unit,
                phases=rec.phases,
                k_dft=k_dft,
                include_spectral=include_spec,
            )
            for fk, fv in fdict.items():
                vec.append(fv)
                if r_idx == 0:
                    cur_names.append(f"{ch.name}_{fk}")
        if r_idx == 0:
            feature_names = cur_names
        rows.append(vec)
        labels.append(None if cap.restricted_mode else rec.label)
        groups.append(rec.group_id)
        rec_ids.append(rec.recording_id)
        meta = dict(rec.targets) if not cap.restricted_mode else {"restricted_mode": True}
        rows_meta = {"recording_id": rec.recording_id, **meta}
        metadata.append(rows_meta)

    X = np.asarray(rows, dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "X": X,
        "feature_names": feature_names,
        "labels": labels,
        "groups": groups,
        "recording_ids": rec_ids,
        "metadata": metadata,
        "fusion_mode": "synchronized_series",
    }
