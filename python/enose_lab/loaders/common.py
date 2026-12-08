"""Shared discovery, sampling-axis verification, and raw quality audit helpers."""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path
from typing import Iterable
import numpy as np

from ..config import LabConfig
from ..models import (
    AxisInfo,
    ChannelInfo,
    ChannelQualityMetrics,
    QualityAudit,
)


def is_junk_path(path: Path, ignore_patterns: Iterable[str] = ("__MACOSX", "._*", ".DS_Store", "Thumbs.db")) -> bool:
    """Return True if any path component matches macOS/OS metadata junk patterns."""
    patterns = tuple(ignore_patterns)
    for part in path.parts:
        for pat in patterns:
            if fnmatch(part, pat):
                return True
    return False


def discover_files(
    root: Path,
    suffixes: tuple[str, ...] = (".csv", ".txt", ".xlsx", ".h5"),
    ignore_patterns: Iterable[str] = ("__MACOSX", "._*", ".DS_Store", "Thumbs.db"),
    recursive: bool = True,
) -> list[Path]:
    """Dynamically discover data files under root while ignoring OS metadata junk."""
    if not root.exists():
        return []
    iterator = root.rglob("*") if recursive else root.iterdir()
    suffix_set = {s.lower() for s in suffixes}
    found: list[Path] = []
    for p in iterator:
        if not p.is_file():
            continue
        if is_junk_path(p.relative_to(root), ignore_patterns):
            continue
        if p.suffix.lower() in suffix_set:
            found.append(p)
    return sorted(found)


def _max_consecutive_true(mask: np.ndarray) -> int:
    if mask.size == 0 or not np.any(mask):
        return 0
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return int(np.max(ends - starts)) if len(starts) else 0


def _count_spikes_mad(values: np.ndarray, valid_mask: np.ndarray, threshold: float = 6.0) -> int:
    """Count extreme impulsive spikes on finite samples using robust first-difference MAD."""
    valid_vals = values[valid_mask]
    if valid_vals.size < 5:
        return 0
    # Second-difference captures isolated single-point impulses cleanly without penalizing trends.
    d2 = np.diff(valid_vals, n=2)
    if d2.size == 0:
        return 0
    med = float(np.median(d2))
    mad = float(np.median(np.abs(d2 - med))) * 1.4826
    if mad <= 1e-12:
        # Fallback to IQR or non-zero diff check when signal is mostly quantized/flat.
        abs_dev = np.abs(d2 - med)
        q75, q25 = np.percentile(d2, [75, 25])
        scale = float(q75 - q25) * 0.7413
        if scale <= 1e-12:
            return 0
        return int(np.sum(abs_dev > threshold * scale))
    return int(np.sum(np.abs(d2 - med) > threshold * mad))


def build_axis_info(
    axis_type: str,
    unit: str,
    values: np.ndarray,
    nominal_dt: float | None,
    nominal_fs: float | None,
    dt_jitter_rel_tolerance: float = 0.05,
    force_async: bool = False,
) -> AxisInfo:
    """Verify independent axis regularity and Nyquist validity from actual axis values."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return AxisInfo(
            axis_type=axis_type,
            unit=unit,
            values=arr,
            nominal_dt=nominal_dt,
            nominal_fs=nominal_fs,
            observed_dt_median=nominal_dt,
            observed_dt_min=nominal_dt,
            observed_dt_max=nominal_dt,
            is_regular=not force_async,
            has_valid_nyquist=not force_async and nominal_fs is not None,
        )

    diffs = np.diff(arr)
    finite_diffs = diffs[np.isfinite(diffs)]
    if finite_diffs.size == 0:
        return AxisInfo(
            axis_type=axis_type,
            unit=unit,
            values=arr,
            nominal_dt=nominal_dt,
            nominal_fs=nominal_fs,
            observed_dt_median=None,
            observed_dt_min=None,
            observed_dt_max=None,
            is_regular=False,
            has_valid_nyquist=False,
        )

    dt_med = float(np.median(finite_diffs))
    dt_min = float(np.min(finite_diffs))
    dt_max = float(np.max(finite_diffs))

    if force_async or dt_med <= 0.0:
        is_regular = False
    else:
        rel_dev = max(abs(dt_max - dt_med), abs(dt_min - dt_med)) / dt_med
        is_regular = bool(rel_dev <= dt_jitter_rel_tolerance and np.all(finite_diffs > 0))

    has_valid_nyquist = bool(is_regular and (nominal_fs is not None or dt_med > 0))
    return AxisInfo(
        axis_type=axis_type,
        unit=unit,
        values=arr,
        nominal_dt=nominal_dt,
        nominal_fs=nominal_fs,
        observed_dt_median=dt_med,
        observed_dt_min=dt_min,
        observed_dt_max=dt_max,
        is_regular=is_regular,
        has_valid_nyquist=has_valid_nyquist,
    )


def audit_channel(
    values: np.ndarray,
    channel_info: ChannelInfo,
    cfg: LabConfig,
) -> ChannelQualityMetrics:
    """Compute non-destructive raw quality audit metrics for a single channel."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    nan_mask = np.isnan(arr)
    inf_mask = np.isinf(arr)

    error_mask = np.zeros(n, dtype=bool)
    codes_found: list[float] = []
    finite_mask = np.isfinite(arr)
    for code in cfg.saturation_error_codes:
        m = finite_mask & np.isclose(arr, code, atol=1e-6)
        if np.any(m):
            codes_found.append(float(code))
            error_mask |= m

    invalid_mask = nan_mask | inf_mask | error_mask
    valid_mask = ~invalid_mask

    n_nan = int(np.sum(nan_mask))
    n_inf = int(np.sum(inf_mask))
    n_err = int(np.sum(error_mask))
    n_invalid = int(np.sum(invalid_mask))
    invalid_fraction = float(n_invalid / n) if n > 0 else 0.0
    max_consec = _max_consecutive_true(invalid_mask)

    valid_vals = arr[valid_mask]
    if valid_vals.size == 0:
        status = "excluded"
        std_valid = 0.0
        is_quasi_const = True
        repeat_frac = 1.0 if n > 1 else 0.0
        n_spikes = 0
    else:
        std_valid = float(np.std(valid_vals))
        is_quasi_const = std_valid <= cfg.quasi_constant_std_threshold
        n_spikes = _count_spikes_mad(arr, valid_mask, threshold=cfg.spike_zscore_threshold)

        if invalid_fraction >= 0.5 or valid_vals.size < 3:
            status = "excluded"
        elif n_invalid == 0:
            status = "valid"
        elif max_consec <= cfg.dropout_max_consecutive:
            status = "short_dropout"
        else:
            status = "retained_with_warning"

        # Sample-and-hold repeat fraction over consecutive valid finite pairs
        if n > 1:
            both_valid = valid_mask[:-1] & valid_mask[1:]
            if np.any(both_valid):
                eq_pairs = both_valid & (arr[:-1] == arr[1:])
                repeat_frac = float(np.sum(eq_pairs) / np.sum(both_valid))
            else:
                repeat_frac = 0.0
        else:
            repeat_frac = 0.0

    return ChannelQualityMetrics(
        channel_name=channel_info.name,
        kind=channel_info.kind,
        n_samples=n,
        n_nan=n_nan,
        n_inf=n_inf,
        n_error_code=n_err,
        error_codes_found=codes_found,
        n_invalid_total=n_invalid,
        invalid_fraction=invalid_fraction,
        max_consecutive_invalid=max_consec,
        status=status,
        n_spikes=n_spikes,
        is_quasi_constant=is_quasi_const,
        std_valid=std_valid,
        repeat_pair_fraction=repeat_frac,
    )


def audit_recording(
    axis: AxisInfo,
    gas_data: np.ndarray,
    gas_channels: list[ChannelInfo],
    env_data: np.ndarray | None,
    env_channels: list[ChannelInfo],
    cfg: LabConfig,
    notes: list[str] | None = None,
) -> QualityAudit:
    """Build complete QualityAudit for a recording."""
    ch_audits: list[ChannelQualityMetrics] = []
    for idx, ch in enumerate(gas_channels):
        ch_audits.append(audit_channel(gas_data[:, idx], ch, cfg))
    if env_data is not None:
        for idx, ch in enumerate(env_channels):
            ch_audits.append(audit_channel(env_data[:, idx], ch, cfg))

    gas_audits = [c for c in ch_audits if c.kind == "gas"]
    avg_hold_pct = (
        float(np.mean([c.repeat_pair_fraction for c in gas_audits]) * 100.0)
        if gas_audits
        else 0.0
    )

    return QualityAudit(
        n_samples=int(gas_data.shape[0]),
        n_gas_channels=len(gas_channels),
        n_env_channels=len(env_channels),
        n_invalid_total=sum(c.n_invalid_total for c in ch_audits),
        n_nan_total=sum(c.n_nan for c in ch_audits),
        n_inf_total=sum(c.n_inf for c in ch_audits),
        n_error_code_total=sum(c.n_error_code for c in ch_audits),
        n_spikes_total=sum(c.n_spikes for c in ch_audits),
        quasi_constant_channels=[c.channel_name for c in ch_audits if c.is_quasi_constant],
        excluded_channels=[c.channel_name for c in ch_audits if c.status == "excluded"],
        warning_channels=[c.channel_name for c in ch_audits if c.status == "retained_with_warning"],
        dt_regular=axis.is_regular,
        dt_median=axis.observed_dt_median,
        dt_min=axis.observed_dt_min,
        dt_max=axis.observed_dt_max,
        sample_and_hold_pct=avg_hold_pct,
        channel_audits=ch_audits,
        notes=list(notes or []),
    )
