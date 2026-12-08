"""Stage 3: Digital Filtering (Linear Smoothing, Non-Linear Order-Statistic, Frequency-Selective) + Diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any
import numpy as np
from scipy import ndimage, signal as sp_signal

from ..capabilities import CapabilityBlockedError, get_capability, guard_capability
from .convolution import convolve_direct, kernel_frequency_response, make_kernel

LINEAR_SMOOTHING_FILTERS = ("moving_average", "gaussian", "savgol", "detrend")
NONLINEAR_FILTERS = ("median", "hampel", "trimmed_mean")
FREQ_SELECTIVE_FILTERS = (
    "fir_lowpass",
    "fir_highpass",
    "fir_bandpass",
    "butterworth_lowpass",
    "butterworth_highpass",
    "butterworth_bandpass",
)
ALL_FILTERS = LINEAR_SMOOTHING_FILTERS + NONLINEAR_FILTERS + FREQ_SELECTIVE_FILTERS


@dataclass
class FilterDiagnostics:
    """Complete quantitative and frequency/non-LTI diagnostics for a digital filter run."""

    filter_name: str
    family: str  # "linear_smoothing" | "nonlinear_order_stat" | "frequency_selective"
    is_lti: bool
    zero_phase: bool
    rms_raw: float
    rms_cleaned: float
    rms_filtered: float
    baseline_std: float
    roughness_ratio: float
    residual_rmse: float
    peak_shift_samples: int
    peak_amplitude_change_pct: float
    auc_change_pct: float
    execution_time_ms: float
    scipy_max_diff: float | None
    non_lti_warning: str | None
    filtered: np.ndarray
    residual: np.ndarray
    local_deviation: np.ndarray
    freq_response: dict[str, Any] | None

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("filtered", None)
        d.pop("residual", None)
        d.pop("local_deviation", None)
        if d.get("freq_response") is not None:
            fr = d["freq_response"]
            d["freq_response"] = {
                "freqs": np.asarray(fr["freqs"]).tolist(),
                "mag_db": np.asarray(fr["mag_db"]).tolist(),
                "phase_rad": np.asarray(fr["phase_rad"]).tolist(),
                "group_delay_samples": [
                    None if np.isnan(v) else float(v) for v in fr["group_delay_samples"]
                ],
                "zero_phase": bool(fr["zero_phase"]),
            }
        return d


@dataclass
class FilterRecommendation:
    """Scored entry for Adaptive Filter Comparison & Recommendation."""

    filter_name: str
    params: dict[str, Any]
    score: float
    roughness_ratio: float
    peak_amplitude_change_pct: float
    auc_change_pct: float
    peak_shift_samples: int
    residual_rmse: float
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def design_fir_windowed(
    pass_type: str,
    cutoff: float | tuple[float, float],
    fs: float,
    numtaps: int = 31,
    window: str = "hamming",
) -> tuple[np.ndarray, np.ndarray]:
    """Design windowed-sinc FIR filter manually and cross-check against scipy.signal.firwin."""
    if fs <= 0:
        raise ValueError("fs must be > 0.")
    nyq = 0.5 * fs
    taps = max(3, int(numtaps) | 1)  # odd length for type-I linear phase symmetry
    m = taps - 1
    n = np.arange(taps, dtype=np.float64) - m / 2.0
    win = sp_signal.get_window(window, taps, fftbins=False)

    def _ideal_lp(fc_hz: float) -> np.ndarray:
        if not (0 < fc_hz < nyq):
            raise ValueError(f"Cutoff {fc_hz} must lie in (0, Nyquist={nyq}).")
        fc_norm = fc_hz / fs
        return 2.0 * fc_norm * np.sinc(2.0 * fc_norm * n)

    if pass_type == "lowpass":
        fc = float(cutoff)
        h = _ideal_lp(fc) * win
        h /= np.sum(h)
        h_scipy = sp_signal.firwin(taps, fc, fs=fs, window=window, pass_zero="lowpass")
    elif pass_type == "highpass":
        fc = float(cutoff)
        h_lp = _ideal_lp(fc) * win
        delta = np.zeros(taps, dtype=np.float64)
        delta[m // 2] = 1.0
        h = delta - h_lp
        # Normalize gain at Nyquist keeping positive center-tap phase
        nyq_gain = np.sum(h * ((-1.0) ** (np.arange(taps) - m // 2)))
        if abs(nyq_gain) > 1e-12:
            h /= nyq_gain
        h_scipy = sp_signal.firwin(taps, fc, fs=fs, window=window, pass_zero="highpass")
    elif pass_type == "bandpass":
        f1, f2 = float(cutoff[0]), float(cutoff[1])
        if not (0 < f1 < f2 < nyq):
            raise ValueError(f"Bandpass cutoffs ({f1}, {f2}) must satisfy 0 < f1 < f2 < {nyq}.")
        h = (_ideal_lp(f2) - _ideal_lp(f1)) * win
        f_mid = 0.5 * (f1 + f2)
        mid_resp = np.abs(np.sum(h * np.exp(-1j * 2.0 * np.pi * (f_mid / fs) * np.arange(taps))))
        if mid_resp > 1e-12:
            h /= mid_resp
        h_scipy = sp_signal.firwin(taps, [f1, f2], fs=fs, window=window, pass_zero="bandpass")
    else:
        raise ValueError(f"Unknown FIR pass_type '{pass_type}'.")

    return h, h_scipy


def _manual_butter_lowpass_ba(order: int, fc: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """First-principles bilinear Butterworth lowpass design (used for validation vs SciPy)."""
    if not (0 < fc < 0.5 * fs):
        raise ValueError("fc must lie in (0, fs/2).")
    k2 = 2.0 * fs
    wc = k2 * np.tan(np.pi * fc / fs)
    k = np.arange(1, order + 1, dtype=np.float64)
    proto = np.exp(1j * np.pi * (2.0 * k + order - 1.0) / (2.0 * order))
    p = proto * wc
    pd = (k2 + p) / (k2 - p)
    zd = np.full(order, -1.0 + 0j)
    den = np.prod(k2 - p)
    kd = np.real((wc ** order) / den)
    b = np.real(np.poly(zd)) * kd
    a = np.real(np.poly(pd))
    return b, a


def design_butterworth_sos(
    pass_type: str,
    cutoff: float | tuple[float, float],
    fs: float,
    order: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Design Butterworth IIR in SOS form + transfer-function (b, a)."""
    if fs <= 0:
        raise ValueError("fs must be > 0.")
    nyq = 0.5 * fs
    ord_i = max(1, int(order))
    if pass_type in ("lowpass", "highpass"):
        fc = float(cutoff)
        if not (0 < fc < nyq):
            raise ValueError(f"Cutoff {fc} must lie in (0, Nyquist={nyq}).")
        wn: float | list[float] = fc
    elif pass_type == "bandpass":
        f1, f2 = float(cutoff[0]), float(cutoff[1])
        if not (0 < f1 < f2 < nyq):
            raise ValueError(f"Bandpass cutoffs ({f1}, {f2}) must satisfy 0 < f1 < f2 < {nyq}.")
        wn = [f1, f2]
    else:
        raise ValueError(f"Unknown Butterworth pass_type '{pass_type}'.")

    sos = sp_signal.butter(ord_i, wn, btype=pass_type, fs=fs, output="sos")
    b, a = sp_signal.sos2tf(sos)
    return sos, b, a


def _hampel_filter(x: np.ndarray, size: int = 7, n_sigma: float = 3.0) -> np.ndarray:
    k = max(3, int(size) | 1)
    half = k // 2
    padded = np.pad(x, (half, half), mode="edge")
    win_mat = np.lib.stride_tricks.sliding_window_view(padded, k)
    med = np.median(win_mat, axis=1)
    mad = np.median(np.abs(win_mat - med[:, None]), axis=1) * 1.4826
    replace = (mad > 1e-12) & (np.abs(x - med) > n_sigma * mad)
    return np.where(replace, med, x)


def _trimmed_mean_filter(x: np.ndarray, size: int = 7, trim_frac: float = 0.2) -> np.ndarray:
    k = max(3, int(size) | 1)
    half = k // 2
    padded = np.pad(x, (half, half), mode="edge")
    win_mat = np.sort(np.lib.stride_tricks.sliding_window_view(padded, k), axis=1)
    trim = int(np.floor(k * trim_frac))
    if 2 * trim >= k:
        return np.median(win_mat, axis=1)
    return np.mean(win_mat[:, trim : k - trim], axis=1)


def _compute_metrics(
    raw: np.ndarray,
    cleaned: np.ndarray,
    filtered: np.ndarray,
    dt: float,
) -> dict[str, Any]:
    rms_raw = float(np.sqrt(np.nanmean(raw ** 2))) if np.any(np.isfinite(raw)) else 0.0
    rms_cleaned = float(np.sqrt(np.mean(cleaned ** 2))) if cleaned.size else 0.0
    rms_filtered = float(np.sqrt(np.mean(filtered ** 2))) if filtered.size else 0.0

    b_len = max(3, min(cleaned.size, max(5, cleaned.size // 10)))
    baseline_std = float(np.std(filtered[:b_len])) if b_len > 1 else 0.0

    d_clean = np.diff(cleaned)
    d_filt = np.diff(filtered)
    std_dc = float(np.std(d_clean)) if d_clean.size else 0.0
    std_df = float(np.std(d_filt)) if d_filt.size else 0.0
    roughness_ratio = (std_df / std_dc) if std_dc > 1e-12 else 1.0

    residual = cleaned - filtered
    residual_rmse = float(np.sqrt(np.mean(residual ** 2))) if residual.size else 0.0

    # Peak relative to initial baseline
    base0 = float(np.mean(cleaned[:b_len]))
    c_rel = np.abs(cleaned - base0)
    f_rel = np.abs(filtered - float(np.mean(filtered[:b_len])))
    idx_c = int(np.argmax(c_rel)) if c_rel.size else 0
    idx_f = int(np.argmax(f_rel)) if f_rel.size else 0
    peak_shift = int(idx_f - idx_c)

    amp_c = float(c_rel[idx_c]) if c_rel.size else 0.0
    amp_f = float(f_rel[idx_f]) if f_rel.size else 0.0
    peak_amp_chg = ((amp_f - amp_c) / amp_c * 100.0) if amp_c > 1e-12 else 0.0

    auc_c = float(np.trapezoid(np.abs(cleaned - base0), dx=dt)) if cleaned.size > 1 else 0.0
    auc_f = float(np.trapezoid(np.abs(filtered - float(np.mean(filtered[:b_len]))), dx=dt)) if filtered.size > 1 else 0.0
    auc_chg = ((auc_f - auc_c) / auc_c * 100.0) if auc_c > 1e-12 else 0.0

    return {
        "rms_raw": rms_raw,
        "rms_cleaned": rms_cleaned,
        "rms_filtered": rms_filtered,
        "baseline_std": baseline_std,
        "roughness_ratio": roughness_ratio,
        "residual_rmse": residual_rmse,
        "peak_shift_samples": peak_shift,
        "peak_amplitude_change_pct": peak_amp_chg,
        "auc_change_pct": auc_chg,
    }


def apply_filter(
    cleaned_values: np.ndarray,
    filter_name: str,
    fs: float | None = 1.0,
    dt: float | None = 1.0,
    raw_values: np.ndarray | None = None,
    dataset_id: str | None = None,
    is_regular_axis: bool = True,
    has_valid_nyquist: bool = True,
    cutoff_in_hz: bool = True,
    size: int = 11,
    sigma: float = 2.0,
    polyorder: int = 2,
    n_sigma: float = 3.0,
    trim_frac: float = 0.2,
    cutoff: float | tuple[float, float] = 0.1,
    order: int = 4,
    numtaps: int = 31,
    window: str = "hamming",
    zero_phase: bool = True,
) -> FilterDiagnostics:
    """Apply Stage 3 filter on an already-cleaned 1D signal and compute mandatory diagnostics."""
    cleaned = np.asarray(cleaned_values, dtype=np.float64)
    raw = np.asarray(raw_values, dtype=np.float64) if raw_values is not None else cleaned.copy()
    if cleaned.size < 3:
        raise ValueError("Sinyal terlalu pendek (< 3 sampel) untuk pemfilteran.")
    if not np.all(np.isfinite(cleaned)):
        raise ValueError("Sinyal masih mengandung NaN/Inf. Jalankan Stage 2 Cleaning terlebih dahulu.")

    eff_dt = float(dt if dt and dt > 0 else (1.0 / fs if fs and fs > 0 else 1.0))
    eff_fs = float(fs if fs and fs > 0 else 1.0 / eff_dt)

    # Capability & Nyquist guards for frequency-selective filters
    if filter_name in FREQ_SELECTIVE_FILTERS:
        if not is_regular_axis or not has_valid_nyquist:
            raise CapabilityBlockedError(
                f"Filter selektif frekuensi '{filter_name}' diblokir: sumbu tidak beraturan atau Nyquist tidak valid."
            )
        if dataset_id is not None and cutoff_in_hz:
            guard_capability(dataset_id, "hz_filter")

    t0 = time.perf_counter()
    is_lti = True
    non_lti_warning: str | None = None
    freq_resp: dict[str, Any] | None = None
    scipy_max_diff: float | None = None
    used_zero_phase = False

    if filter_name == "moving_average":
        family = "linear_smoothing"
        h = make_kernel("moving_average", size=size)
        filtered = convolve_direct(cleaned, h, mode="same", boundary="odd_sym")
        if is_regular_axis and has_valid_nyquist:
            freq_resp = kernel_frequency_response(h, fs=eff_fs)

    elif filter_name == "gaussian":
        family = "linear_smoothing"
        h = make_kernel("gaussian", size=size, sigma=sigma)
        filtered = convolve_direct(cleaned, h, mode="same", boundary="odd_sym")
        if is_regular_axis and has_valid_nyquist:
            freq_resp = kernel_frequency_response(h, fs=eff_fs)

    elif filter_name == "savgol":
        family = "linear_smoothing"
        m_odd = max(3, int(size) | 1)
        if m_odd > cleaned.size:
            m_odd = cleaned.size if cleaned.size % 2 == 1 else cleaned.size - 1
        p_ord = min(int(polyorder), m_odd - 1)
        h = make_kernel("savgol_smooth", size=m_odd, polyorder=p_ord)
        filtered = convolve_direct(cleaned, h, mode="same", boundary="odd_sym")
        sp_out = sp_signal.savgol_filter(cleaned, window_length=m_odd, polyorder=p_ord, mode="interp")
        half = m_odd // 2
        if cleaned.size > 2 * half:
            scipy_max_diff = float(np.max(np.abs(filtered[half:-half] - sp_out[half:-half])))
        else:
            scipy_max_diff = float(np.max(np.abs(filtered - sp_out)))
        if is_regular_axis and has_valid_nyquist:
            freq_resp = kernel_frequency_response(h, fs=eff_fs)

    elif filter_name == "detrend":
        family = "linear_smoothing"
        is_lti = False
        filtered = sp_signal.detrend(cleaned, type="linear")
        non_lti_warning = "Linear detrend bergantung pada segmen global; tidak direpresentasikan oleh H(f) LTI."

    elif filter_name == "median":
        family = "nonlinear_order_stat"
        is_lti = False
        k = max(3, int(size) | 1)
        filtered = ndimage.median_filter(cleaned, size=k, mode="reflect")
        non_lti_warning = (
            "Filter non-linear (non-LTI): Median filter tidak memiliki fungsi transfer H(f); "
            "menampilkan grafik deviasi lokal |x_cleaned - y_filtered|."
        )

    elif filter_name == "hampel":
        family = "nonlinear_order_stat"
        is_lti = False
        filtered = _hampel_filter(cleaned, size=size, n_sigma=n_sigma)
        non_lti_warning = (
            "Filter non-linear (non-LTI): Hampel filter (MAD * 1.4826) tidak memiliki H(f); "
            "menampilkan grafik deviasi lokal |x_cleaned - y_filtered|."
        )

    elif filter_name == "trimmed_mean":
        family = "nonlinear_order_stat"
        is_lti = False
        filtered = _trimmed_mean_filter(cleaned, size=size, trim_frac=trim_frac)
        non_lti_warning = (
            "Filter non-linear (non-LTI): Trimmed-mean filter tidak memiliki H(f); "
            "menampilkan grafik deviasi lokal |x_cleaned - y_filtered|."
        )

    elif filter_name.startswith("fir_"):
        family = "frequency_selective"
        pass_type = filter_name.replace("fir_", "")
        h_manual, h_scipy = design_fir_windowed(pass_type, cutoff=cutoff, fs=eff_fs, numtaps=numtaps, window=window)
        scipy_max_diff = float(np.max(np.abs(h_manual - h_scipy)))
        if zero_phase:
            padlen = min(3 * len(h_manual), cleaned.size - 1)
            filtered = sp_signal.filtfilt(h_manual, [1.0], cleaned, padlen=padlen)
            used_zero_phase = True
        else:
            filtered = convolve_direct(cleaned, h_manual, mode="same", boundary="odd_sym")
        freq_resp = kernel_frequency_response(h_manual, fs=eff_fs, zero_phase=used_zero_phase)

    elif filter_name.startswith("butterworth_"):
        family = "frequency_selective"
        pass_type = filter_name.replace("butterworth_", "")
        sos, b, a = design_butterworth_sos(pass_type, cutoff=cutoff, fs=eff_fs, order=order)
        if pass_type == "lowpass":
            b_man, a_man = _manual_butter_lowpass_ba(order, float(cutoff), eff_fs)
            b_sp, a_sp = sp_signal.butter(order, float(cutoff), btype="lowpass", fs=eff_fs)
            scipy_max_diff = float(max(np.max(np.abs(b_man - b_sp)), np.max(np.abs(a_man - a_sp))))
        if zero_phase:
            padlen = min(3 * (2 * sos.shape[0] + 1), cleaned.size - 1)
            filtered = sp_signal.sosfiltfilt(sos, cleaned, padlen=padlen)
            used_zero_phase = True
        else:
            zi = sp_signal.sosfilt_zi(sos) * cleaned[0]
            filtered, _ = sp_signal.sosfilt(sos, cleaned, zi=zi)
        freq_resp = kernel_frequency_response(b, a, fs=eff_fs, zero_phase=used_zero_phase)

    else:
        raise ValueError(f"Unknown filter '{filter_name}'. Valid: {ALL_FILTERS}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    residual = cleaned - filtered
    local_dev = np.abs(residual)
    metrics = _compute_metrics(raw, cleaned, filtered, dt=eff_dt)

    return FilterDiagnostics(
        filter_name=filter_name,
        family=family,
        is_lti=is_lti,
        zero_phase=used_zero_phase,
        rms_raw=metrics["rms_raw"],
        rms_cleaned=metrics["rms_cleaned"],
        rms_filtered=metrics["rms_filtered"],
        baseline_std=metrics["baseline_std"],
        roughness_ratio=metrics["roughness_ratio"],
        residual_rmse=metrics["residual_rmse"],
        peak_shift_samples=metrics["peak_shift_samples"],
        peak_amplitude_change_pct=metrics["peak_amplitude_change_pct"],
        auc_change_pct=metrics["auc_change_pct"],
        execution_time_ms=elapsed_ms,
        scipy_max_diff=scipy_max_diff,
        non_lti_warning=non_lti_warning,
        filtered=filtered,
        residual=residual,
        local_deviation=local_dev,
        freq_response=freq_resp,
    )


def compare_and_recommend_filters(
    cleaned_values: np.ndarray,
    fs: float | None = 1.0,
    dt: float | None = 1.0,
    raw_values: np.ndarray | None = None,
    dataset_id: str | None = None,
    is_regular_axis: bool = True,
    has_valid_nyquist: bool = True,
) -> list[FilterRecommendation]:
    """Benchmark candidate filters and rank by peak/AUC preservation vs roughness reduction."""
    n = len(cleaned_values)
    eff_fs = float(fs if fs and fs > 0 else 1.0)
    win = min(11, n if n % 2 == 1 else max(3, n - 1))
    win = max(5, win) if n >= 5 else 3

    candidates: list[tuple[str, dict[str, Any], str]] = [
        ("savgol", {"size": win, "polyorder": min(2, win - 1)}, "Mempertahankan puncak & lengkungan sinyal sambil meredam derau."),
        ("gaussian", {"size": win, "sigma": max(1.0, win / 4.0)}, "Penghalusan bebas lobus samping tanpa overshoot Gibbs."),
        ("moving_average", {"size": max(3, min(9, win))}, "Penghalusan sederhana; rentan melebarkan tepi tajam."),
        ("median", {"size": max(3, min(7, win))}, "Menghilangkan spike impulsif tanpa menggeser tepi tangga."),
        ("hampel", {"size": max(5, min(9, win)), "n_sigma": 3.0}, "Koreksi pencilan lokal berbasis MAD tanpa mengubah sampel halus."),
        ("trimmed_mean", {"size": max(5, min(9, win)), "trim_frac": 0.2}, "Kompromi tahan spike & penghalusan lokal."),
    ]

    can_freq = is_regular_axis and has_valid_nyquist
    if dataset_id is not None:
        can_freq = can_freq and get_capability(dataset_id).supports_time_hz_filters

    if can_freq and n >= 16:
        fc = 0.15 * eff_fs
        candidates.append((
            "butterworth_lowpass",
            {"cutoff": fc, "order": 4, "zero_phase": True},
            "Zero-phase Butterworth LP: redaman tajam tanpa menggeser waktu puncak.",
        ))
        if n >= 35:
            candidates.append((
                "fir_lowpass",
                {"cutoff": fc, "numtaps": min(31, (n // 3) | 1), "window": "hamming", "zero_phase": True},
                "FIR Hamming zero-phase: stabil mutlak dan bebas distorsi fase.",
            ))

    recs: list[FilterRecommendation] = []
    for fname, params, base_rat in candidates:
        try:
            diag = apply_filter(
                cleaned_values,
                fname,
                fs=eff_fs,
                dt=dt,
                raw_values=raw_values,
                dataset_id=dataset_id,
                is_regular_axis=is_regular_axis,
                has_valid_nyquist=has_valid_nyquist,
                **params,
            )
        except Exception:
            continue

        # Score in [0, 100]: reward roughness reduction, penalize peak/AUC distortion & peak shift
        smooth_gain = max(0.0, 1.0 - diag.roughness_ratio) * 40.0
        peak_pres = max(0.0, 30.0 - abs(diag.peak_amplitude_change_pct) * 1.5)
        auc_pres = max(0.0, 20.0 - abs(diag.auc_change_pct) * 1.5)
        shift_pen = min(10.0, abs(diag.peak_shift_samples) * 2.5)
        score = float(max(0.0, min(100.0, smooth_gain + peak_pres + auc_pres + (10.0 - shift_pen))))

        recs.append(
            FilterRecommendation(
                filter_name=fname,
                params=params,
                score=round(score, 2),
                roughness_ratio=round(diag.roughness_ratio, 4),
                peak_amplitude_change_pct=round(diag.peak_amplitude_change_pct, 3),
                auc_change_pct=round(diag.auc_change_pct, 3),
                peak_shift_samples=diag.peak_shift_samples,
                residual_rmse=round(diag.residual_rmse, 6),
                rationale=base_rat,
            )
        )

    recs.sort(key=lambda r: r.score, reverse=True)
    return recs
