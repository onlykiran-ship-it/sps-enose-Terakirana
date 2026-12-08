"""Stage 2: Signal Cleaning & Preprocessing (strictly BEFORE digital filtering)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import warnings
import numpy as np
from scipy import signal as sp_signal

from ..models import PhaseSegment, RecordingV2


@dataclass(frozen=True)
class CleaningConfig:
    """Parameters for non-destructive Stage 2 signal cleaning."""

    error_codes: tuple[float, ...] = (-5000.0,)
    dropout_max_consecutive: int = 5
    long_saturation_policy: str = "flag_nan"  # "flag_nan" | "reconstruct_warn"
    remove_spikes: bool = True
    spike_window: int = 7
    spike_sigma: float = 5.0
    baseline_mode: str = "none"  # "none" | "difference" | "relative" | "zscore"
    baseline_start_idx: int | None = None
    baseline_end_idx: int | None = None
    detrend: bool = False
    quasi_constant_std_threshold: float = 1e-9


@dataclass
class CleaningReport:
    """Audit trail comparing Raw vs Cleaned without mutating raw data."""

    channel_name: str
    n_samples: int
    n_invalid: int
    n_nan: int
    n_inf: int
    n_error_code: int
    n_short_dropout_points: int
    n_long_saturation_points: int
    n_spikes: int
    n_corrected: int
    status: str  # "valid" | "short_dropout_reconstructed" | "retained_with_warning" | "excluded"
    is_quasi_constant: bool
    baseline_mode: str
    baseline_value: float | None
    detrend_applied: bool
    spike_indices: list[int] = field(default_factory=list)
    invalid_indices: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0 or not np.any(mask):
        return []
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _detect_and_suppress_spikes(
    x: np.ndarray,
    valid_mask: np.ndarray,
    window: int = 7,
    n_sigma: float = 5.0,
) -> tuple[np.ndarray, list[int]]:
    """Vectorized Hampel MAD (1.4826) spike detection & local median replacement on finite samples."""
    out = x.copy()
    n = out.size
    if n < 5 or np.sum(valid_mask) < 5:
        return out, []

    k = max(3, int(window) | 1)
    half = k // 2

    # Global scale guard so flat segments don't trigger on quantization steps
    valid_vals = x[valid_mask]
    d1 = np.diff(valid_vals)
    global_mad = float(np.median(np.abs(d1 - np.median(d1)))) * 1.4826 if d1.size else 0.0
    min_scale = max(global_mad * 0.5, 1e-9)

    work = np.where(valid_mask, x, np.nan)
    padded = np.pad(work, (half, half), mode="constant", constant_values=np.nan)
    win_mat = np.lib.stride_tricks.sliding_window_view(padded, k)  # shape (n, k)

    if np.all(valid_mask):
        med = np.median(win_mat, axis=1)
        mad = np.median(np.abs(win_mat - med[:, None]), axis=1) * 1.4826
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(win_mat, axis=1)
            mad = np.nanmedian(np.abs(win_mat - med[:, None]), axis=1) * 1.4826

    scale = np.maximum(mad, min_scale)
    enough_valid = np.sum(np.isfinite(win_mat), axis=1) >= 3
    spike_mask = valid_mask & enough_valid & (np.abs(x - med) > n_sigma * scale)
    spike_indices = np.where(spike_mask)[0].tolist()
    if spike_indices:
        out[spike_mask] = med[spike_mask]

    return out, spike_indices


def clean_signal(
    raw_values: np.ndarray,
    cfg: CleaningConfig | None = None,
    channel_name: str = "signal",
    phases: list[PhaseSegment] | None = None,
) -> tuple[np.ndarray, np.ndarray, CleaningReport]:
    """Perform Stage 2 cleaning on a 1D signal while preserving raw_values untouched.

    Returns:
        (raw_copy, cleaned, CleaningReport)
    """
    c = cfg if cfg is not None else CleaningConfig()
    raw = np.array(raw_values, dtype=np.float64, copy=True)
    n = raw.size
    warnings: list[str] = []

    nan_mask = np.isnan(raw)
    inf_mask = np.isinf(raw)
    finite_mask = np.isfinite(raw)
    err_mask = np.zeros(n, dtype=bool)
    for code in c.error_codes:
        err_mask |= finite_mask & np.isclose(raw, code, atol=1e-6)

    invalid_mask = nan_mask | inf_mask | err_mask
    valid_mask = ~invalid_mask

    n_nan = int(np.sum(nan_mask))
    n_inf = int(np.sum(inf_mask))
    n_err = int(np.sum(err_mask))
    n_invalid = int(np.sum(invalid_mask))
    invalid_indices = np.where(invalid_mask)[0].tolist()

    # Distinguish short dropouts vs long saturation runs
    runs = _contiguous_runs(invalid_mask)
    short_mask = np.zeros(n, dtype=bool)
    long_mask = np.zeros(n, dtype=bool)
    for s, e in runs:
        if (e - s) <= c.dropout_max_consecutive:
            short_mask[s:e] = True
        else:
            long_mask[s:e] = True

    n_short = int(np.sum(short_mask))
    n_long = int(np.sum(long_mask))

    work = raw.copy()
    n_corrected = 0

    if np.sum(valid_mask) < 3 or (n > 0 and n_invalid / n >= 0.5):
        status = "excluded"
        warnings.append(
            f"Kanal '{channel_name}' ditandai EXCLUDED ({n_invalid}/{n} titik rusak/saturasi)."
        )
        # Replace error codes with NaN so -5000 never corrupts downstream plots
        work[invalid_mask] = np.nan
    else:
        valid_idx = np.where(valid_mask)[0]
        valid_vals = raw[valid_idx]

        # Always locally reconstruct short dropouts so linear filters/FFT remain valid
        if n_short > 0:
            short_idx = np.where(short_mask)[0]
            work[short_idx] = np.interp(short_idx, valid_idx, valid_vals)
            n_corrected += n_short

        if n_long > 0:
            status = "retained_with_warning"
            warnings.append(
                f"Kanal '{channel_name}' memiliki saturasi panjang ({n_long} titik > {c.dropout_max_consecutive} berturutan)."
            )
            if c.long_saturation_policy == "reconstruct_warn":
                long_idx = np.where(long_mask)[0]
                work[long_idx] = np.interp(long_idx, valid_idx, valid_vals)
                n_corrected += n_long
                warnings.append("Saturasi panjang direkonstruksi sementara untuk analisis dengan peringatan.")
            else:
                work[long_mask] = np.nan
        elif n_short > 0:
            status = "short_dropout_reconstructed"
        else:
            status = "valid"

    # Spike suppression BEFORE linear filtering (on finite entries of work)
    spike_indices: list[int] = []
    if c.remove_spikes and status != "excluded":
        finite_work = np.isfinite(work)
        work, spike_indices = _detect_and_suppress_spikes(
            work, finite_work, window=c.spike_window, n_sigma=c.spike_sigma
        )
        n_corrected += len(spike_indices)

    finite_vals = work[np.isfinite(work)]
    std_val = float(np.std(finite_vals)) if finite_vals.size > 0 else 0.0
    is_quasi_constant = std_val <= c.quasi_constant_std_threshold
    if is_quasi_constant:
        warnings.append(f"Kanal '{channel_name}' bersifat quasi-constant (std={std_val:.3e}); hindari pembagian zscore.")

    # Optional linear detrend (only on fully finite signal or segment)
    detrend_applied = False
    if c.detrend and np.all(np.isfinite(work)) and n >= 2:
        work = sp_signal.detrend(work, type="linear")
        detrend_applied = True
    elif c.detrend and not np.all(np.isfinite(work)):
        warnings.append("Detrend dilewati karena masih terdapat NaN dari saturasi panjang.")

    # Optional baseline correction (none | difference | relative | zscore)
    b_start = c.baseline_start_idx
    b_end = c.baseline_end_idx
    if b_start is None or b_end is None:
        base_seg = next((p for p in (phases or []) if p.name == "baseline"), None)
        if base_seg is not None:
            b_start, b_end = base_seg.start_idx, base_seg.end_idx
        else:
            b_start, b_end = 0, max(1, min(n, max(5, n // 10)))

    b_start = max(0, min(b_start, n))
    b_end = max(b_start + 1, min(b_end, n)) if n > 0 else 0

    baseline_val: float | None = None
    if c.baseline_mode != "none" and n > 0:
        base_slice = work[b_start:b_end]
        base_finite = base_slice[np.isfinite(base_slice)]
        if base_finite.size > 0:
            baseline_val = float(np.mean(base_finite))
        elif finite_vals.size > 0:
            baseline_val = float(np.mean(finite_vals))

        if baseline_val is not None:
            if c.baseline_mode == "difference":
                work = work - baseline_val
            elif c.baseline_mode == "relative":
                denom = baseline_val if abs(baseline_val) > 1e-9 else np.nan
                if np.isnan(denom):
                    warnings.append("Baseline ~0; koreksi relative dilewati untuk mencegah pembagian nol.")
                else:
                    work = (work - baseline_val) / baseline_val
            elif c.baseline_mode == "zscore":
                if is_quasi_constant or std_val <= 1e-9:
                    warnings.append("Kanal quasi-constant; koreksi zscore dikembalikan ke pusat nol tanpa pembagian std.")
                    work = work - (float(np.mean(finite_vals)) if finite_vals.size else 0.0)
                else:
                    mean_all = float(np.mean(finite_vals))
                    work = (work - mean_all) / std_val
            else:
                raise ValueError(f"Unknown baseline_mode '{c.baseline_mode}'.")

    report = CleaningReport(
        channel_name=channel_name,
        n_samples=n,
        n_invalid=n_invalid,
        n_nan=n_nan,
        n_inf=n_inf,
        n_error_code=n_err,
        n_short_dropout_points=n_short,
        n_long_saturation_points=n_long,
        n_spikes=len(spike_indices),
        n_corrected=n_corrected,
        status=status,
        is_quasi_constant=is_quasi_constant,
        baseline_mode=c.baseline_mode,
        baseline_value=baseline_val,
        detrend_applied=detrend_applied,
        spike_indices=spike_indices,
        invalid_indices=invalid_indices,
        warnings=warnings,
    )
    return raw, work, report


def clean_recording_channel(
    recording: RecordingV2,
    channel_name: str,
    cfg: CleaningConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, CleaningReport]:
    """Clean one channel of a RecordingV2 without mutating the recording."""
    raw_copy, _ = recording.get_channel_copy(channel_name)
    return clean_signal(raw_copy, cfg=cfg, channel_name=channel_name, phases=recording.phases)
