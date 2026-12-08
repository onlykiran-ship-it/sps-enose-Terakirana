"""Publication-grade scientific exporter (300 DPI PNG white bg, Vector SVG, CSVs, and Summary JSON)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .capabilities import get_capability
from .config import LabConfig, load_config
from .dsp.cleaning import CleaningConfig, clean_recording_channel
from .dsp.features import extract_channel_features
from .dsp.filters import apply_filter
from .dsp.spectral import compute_fft, compute_stft
from .models import RecordingV2


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types and replace NaN/Inf with None for strict RFC-8259 JSON."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if hasattr(obj, "to_dict"):
        return sanitize_json(obj.to_dict())
    return str(obj)


def _file_manifest_entry(path: Path) -> dict[str, Any]:
    exists = path.exists() and path.is_file()
    size = int(path.stat().st_size) if exists else 0
    return {
        "filename": path.name,
        "path": str(path).replace("\\", "/"),
        "exists": exists,
        "size_bytes": size,
        "verified": bool(exists and size > 0),
    }


def export_analysis_bundle(
    recording: RecordingV2,
    channel_name: str,
    output_dir: str | Path | None = None,
    cfg: LabConfig | None = None,
    cleaning_cfg: CleaningConfig | None = None,
    filter_name: str = "savgol",
    filter_params: dict[str, Any] | None = None,
    include_png: bool = True,
    include_svg: bool = True,
    include_signals_csv: bool = True,
    include_features_csv: bool = True,
    include_summary_json: bool = True,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Run full Stage 2 -> 3 -> 4 pipeline on one channel and export verified files to disk."""
    resolved_cfg = cfg if cfg is not None else load_config()
    cap = get_capability(recording.dataset_id)

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_rec = recording.recording_id.replace(" ", "_").replace("/", "_")
    safe_ch = channel_name.replace(" ", "_").replace("/", "_")
    bundle_name = prefix or f"{recording.dataset_id}_{safe_rec}_{safe_ch}_{ts_tag}"

    out_root = Path(output_dir) if output_dir is not None else (resolved_cfg.exports_root / bundle_name)
    out_root.mkdir(parents=True, exist_ok=True)

    # Stage 2: Cleaning
    c_cfg = cleaning_cfg or CleaningConfig(long_saturation_policy="reconstruct_warn")
    raw, cleaned, clean_rep = clean_recording_channel(recording, channel_name, c_cfg)

    # Ensure finite signal for filtering if excluded/all-NaN fallback
    if not np.all(np.isfinite(cleaned)):
        valid_idx = np.where(np.isfinite(cleaned))[0]
        if valid_idx.size >= 2:
            cleaned_for_filter = np.interp(np.arange(cleaned.size), valid_idx, cleaned[valid_idx])
        else:
            cleaned_for_filter = np.nan_to_num(cleaned, nan=0.0)
    else:
        cleaned_for_filter = cleaned

    # Stage 3: Digital Filtering
    f_params = dict(filter_params or {})
    diag = apply_filter(
        cleaned_for_filter,
        filter_name=filter_name,
        fs=recording.axis.nominal_fs,
        dt=recording.axis.nominal_dt,
        raw_values=raw,
        dataset_id=recording.dataset_id,
        is_regular_axis=recording.axis.is_regular,
        has_valid_nyquist=recording.axis.has_valid_nyquist,
        **f_params,
    )

    # Stage 4: Spectral (if allowed) & Features
    fft_res: dict[str, Any] | None = None
    stft_res: dict[str, Any] | None = None
    if cap.supports_fft and recording.axis.is_regular and diag.filtered.size >= 4:
        fft_res = compute_fft(
            diag.filtered,
            fs=float(recording.axis.nominal_fs or 1.0),
            window="hann",
            dataset_id=recording.dataset_id,
            is_regular_axis=recording.axis.is_regular,
        )
    if cap.supports_stft and recording.axis.is_regular and diag.filtered.size >= 32:
        try:
            stft_res = compute_stft(
                diag.filtered,
                fs=float(recording.axis.nominal_fs or 1.0),
                nperseg=min(64, max(8, diag.filtered.size // 4)),
                dataset_id=recording.dataset_id,
                is_regular_axis=recording.axis.is_regular,
            )
        except Exception:
            stft_res = None

    feats = extract_channel_features(
        diag.filtered,
        dt=float(recording.axis.nominal_dt or 1.0),
        fs=float(recording.axis.nominal_fs or 1.0),
        axis_unit=cap.axis_unit,
        phases=recording.phases,
        include_spectral=cap.supports_fft,
    )

    manifest: list[dict[str, Any]] = []

    # 1. Publication Plot (300 DPI PNG white bg + Vector SVG)
    if include_png or include_svg:
        n_panels = 4 if stft_res is not None else 3
        fig, axes = plt.subplots(n_panels, 1, figsize=(10.5, 3.0 * n_panels), dpi=300, facecolor="white")
        fig.patch.set_facecolor("white")
        x_ax = recording.axis.values

        # Panel 0: Raw / Cleaned vs Filtered
        ax0 = axes[0]
        ax0.set_facecolor("white")
        ax0.plot(x_ax, raw, color="#7C6F8E", alpha=0.55, linewidth=1.1, label="Raw")
        ax0.plot(x_ax, cleaned_for_filter, color="#A855F7", alpha=0.85, linewidth=1.2, label="Cleaned")
        ax0.plot(x_ax, diag.filtered, color="#E11D74", linewidth=1.8, label=f"Filtered ({filter_name})")
        ax0.set_title(
            f"{cap.display_name} | {recording.recording_id} | {channel_name} — Signal & Filter Comparison",
            color="#231138", fontsize=10.5, fontweight="bold", pad=8,
        )
        ax0.set_ylabel("Response", color="#231138", fontsize=9)
        ax0.grid(True, color="#EADBF2", linestyle="--", linewidth=0.6)
        ax0.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D8C2FA", fontsize=8)

        # Panel 1: Residual
        ax1 = axes[1]
        ax1.set_facecolor("white")
        ax1.plot(x_ax, diag.residual, color="#F06449", linewidth=1.1, label="Residual r[n] = x_cleaned - y_filtered")
        ax1.axhline(0.0, color="#9D8BB5", linewidth=0.8, linestyle=":")
        ax1.set_title(
            f"Residual Signal (RMSE={diag.residual_rmse:.4g}, Roughness Ratio={diag.roughness_ratio:.3f}, "
            f"Peak Shift={diag.peak_shift_samples} smp)",
            color="#231138", fontsize=9.5, fontweight="bold",
        )
        ax1.set_ylabel("Residual", color="#231138", fontsize=9)
        ax1.set_xlabel(cap.axis_label, color="#231138", fontsize=9)
        ax1.grid(True, color="#EADBF2", linestyle="--", linewidth=0.6)
        ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D8C2FA", fontsize=8)

        # Panel 2: Frequency Response |H(f)| / Spectrum OR Non-LTI Local Deviation
        ax2 = axes[2]
        ax2.set_facecolor("white")
        if diag.is_lti and diag.freq_response is not None:
            fr = diag.freq_response
            ax2.plot(fr["freqs"], fr["mag_db"], color="#8E24AA", linewidth=1.6, label="|H(f)| (dB)")
            ax2.set_ylim(-85, 5)
            ax2.set_ylabel("|H(f)| (dB)", color="#8E24AA", fontsize=9)
            ax2.set_xlabel(f"Frequency ({cap.frequency_unit})", color="#231138", fontsize=9)
            ax2.set_title("LTI Filter Magnitude Response |H(f)|", color="#231138", fontsize=9.5, fontweight="bold")
            if fft_res is not None:
                ax2_r = ax2.twinx()
                ax2_r.plot(fft_res["freqs"], fft_res["magnitude_db"], color="#6A11CB", alpha=0.45, linewidth=1.0, label="FFT (dB)")
                ax2_r.set_ylabel("Signal Spectrum (dB)", color="#6A11CB", fontsize=8.5)
        elif fft_res is not None:
            ax2.plot(fft_res["freqs"], fft_res["magnitude_db"], color="#6A11CB", linewidth=1.4, label="FFT Spectrum (dB)")
            ax2.set_ylabel("Magnitude (dB)", color="#231138", fontsize=9)
            ax2.set_xlabel(f"Frequency ({cap.frequency_unit})", color="#231138", fontsize=9)
            ax2.set_title("Spectrum (Non-LTI Filter: No H(f) Defined)", color="#231138", fontsize=9.5, fontweight="bold")
        else:
            ax2.plot(x_ax, diag.local_deviation, color="#D90429", linewidth=1.2, label="|x_cleaned - y_filtered|")
            ax2.set_ylabel("Local Deviation", color="#231138", fontsize=9)
            ax2.set_xlabel(cap.axis_label, color="#231138", fontsize=9)
            ax2.set_title("Non-LTI Local Deviation |x - y| (FFT/H(f) Not Applicable)", color="#231138", fontsize=9.5, fontweight="bold")
        ax2.grid(True, color="#EADBF2", linestyle="--", linewidth=0.6)
        ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D8C2FA", fontsize=8)

        # Panel 3: STFT Spectrogram (Viridis) if available
        if stft_res is not None:
            ax3 = axes[3]
            pcm = ax3.pcolormesh(
                stft_res["times"],
                stft_res["freqs"],
                stft_res["magnitude_db"],
                shading="auto",
                cmap="viridis",
            )
            ax3.set_title("STFT Spectrogram (dB, Viridis)", color="#231138", fontsize=9.5, fontweight="bold")
            ax3.set_xlabel(f"Time ({stft_res['axis_unit']})", color="#231138", fontsize=9)
            ax3.set_ylabel(f"Freq ({stft_res['freq_unit']})", color="#231138", fontsize=9)
            fig.colorbar(pcm, ax=ax3, label="dB", pad=0.02)

        fig.tight_layout(pad=1.6)
        if include_png:
            png_path = out_root / f"{bundle_name}.png"
            fig.savefig(png_path, format="png", dpi=300, facecolor="white", edgecolor="none")
            manifest.append({"kind": "png_300dpi", **_file_manifest_entry(png_path)})
        if include_svg:
            svg_path = out_root / f"{bundle_name}.svg"
            fig.savefig(svg_path, format="svg", facecolor="white", edgecolor="none")
            manifest.append({"kind": "svg_vector", **_file_manifest_entry(svg_path)})
        plt.close(fig)

    # 2. Signals CSV (Raw / Cleaned / Processed / Residual)
    if include_signals_csv:
        sig_csv_path = out_root / f"{bundle_name}_signals.csv"
        df_sig = pd.DataFrame({
            f"axis_{cap.axis_unit}": recording.axis.values,
            "raw": raw,
            "cleaned": cleaned,
            "filtered": diag.filtered,
            "residual": diag.residual,
            "local_deviation": diag.local_deviation,
        })
        df_sig.to_csv(sig_csv_path, index=False)
        manifest.append({"kind": "signals_csv", **_file_manifest_entry(sig_csv_path)})

    # 3. Features CSV
    if include_features_csv:
        feat_csv_path = out_root / f"{bundle_name}_features.csv"
        df_feat = pd.DataFrame([
            {"feature": k, "value": v, "recording_id": recording.recording_id, "channel": channel_name}
            for k, v in feats.items()
        ])
        df_feat.to_csv(feat_csv_path, index=False)
        manifest.append({"kind": "features_csv", **_file_manifest_entry(feat_csv_path)})

    # 4. Summary JSON
    summary_payload = sanitize_json({
        "app": resolved_cfg.app_name,
        "version": resolved_cfg.version,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": recording.dataset_id,
        "recording_id": recording.recording_id,
        "channel_name": channel_name,
        "capability": cap.to_dict(),
        "provenance": recording.provenance,
        "cleaning_report": clean_rep.to_dict(),
        "filter_diagnostics": diag.to_summary_dict(),
        "spectral_summary": {
            "dominant_freq": fft_res["dominant_freq"],
            "freq_unit": fft_res["freq_unit"],
            "df_physical": fft_res["df_physical"],
            "df_grid": fft_res["df_grid"],
            "parseval": fft_res["parseval"],
        } if fft_res is not None else None,
        "features": feats,
        "exported_files": manifest,
    })

    if include_summary_json:
        json_path = out_root / f"{bundle_name}_summary.json"
        # Include self-reference entry after writing or pre-register
        summary_payload["exported_files"].append({
            "kind": "summary_json",
            "filename": json_path.name,
            "path": str(json_path).replace("\\", "/"),
        })
        json_path.write_text(json.dumps(summary_payload, indent=2, allow_nan=False), encoding="utf-8")
        manifest.append({"kind": "summary_json", **_file_manifest_entry(json_path)})
        summary_payload["exported_files"] = manifest
        json_path.write_text(json.dumps(summary_payload, indent=2, allow_nan=False), encoding="utf-8")

    return {
        "output_dir": str(out_root).replace("\\", "/"),
        "bundle_name": bundle_name,
        "files": manifest,
        "all_verified": all(f["verified"] for f in manifest) and len(manifest) > 0,
    }
