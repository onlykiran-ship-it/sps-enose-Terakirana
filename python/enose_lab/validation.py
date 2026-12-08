"""Validation Center: Mathematical benchmarks vs NumPy/SciPy & 8-dataset capability matrix verification."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy import signal as sp_signal
from sklearn.model_selection import GroupKFold

from .capabilities import CapabilityBlockedError, DATASET_ORDER, get_capability, guard_capability
from .dsp.cleaning import CleaningConfig, clean_signal
from .dsp.convolution import convolve_direct, convolve_fft, make_kernel
from .dsp.filters import (
    _manual_butter_lowpass_ba,
    apply_filter,
    compare_and_recommend_filters,
    design_fir_windowed,
)
from .dsp.spectral import (
    compute_dft_manual,
    compute_fft_radix2,
    compute_goertzel,
    verify_parseval,
)


def _check_entry(name: str, category: str, error: float, tolerance: float, detail: str) -> dict[str, Any]:
    return {
        "name": name,
        "category": category,
        "max_error": float(error),
        "tolerance": float(tolerance),
        "passed": bool(error <= tolerance),
        "detail": detail,
    }


def run_mathematical_benchmarks() -> list[dict[str, Any]]:
    """Run mathematical equivalence checks against NumPy & SciPy references."""
    rng = np.random.default_rng(2026)
    x = rng.normal(10.0, 2.5, size=128)
    h = make_kernel("gaussian", size=11, sigma=2.0)
    results: list[dict[str, Any]] = []

    # 1. Convolution direct vs np.convolve (full, same, valid)
    for mode in ("full", "same", "valid"):
        y_ours = convolve_direct(x, h, mode=mode, boundary="zero")
        y_ref = np.convolve(x, h, mode=mode)
        err = float(np.max(np.abs(y_ours - y_ref)))
        results.append(_check_entry(f"convolve_direct_{mode}_vs_numpy", "convolution", err, 1e-12, f"mode={mode}"))

    # 2. FFT convolution vs direct convolution
    y_fft_conv = convolve_fft(x, h, mode="same")
    y_dir_conv = convolve_direct(x, h, mode="same", boundary="zero")
    results.append(_check_entry(
        "convolve_fft_vs_direct", "convolution", float(np.max(np.abs(y_fft_conv - y_dir_conv))), 1e-11, "same mode"
    ))

    # 3. Manual DFT vs np.fft.fft
    X_man = compute_dft_manual(x)
    X_np = np.fft.fft(x)
    results.append(_check_entry(
        "dft_manual_vs_numpy", "spectral", float(np.max(np.abs(X_man - X_np))), 1e-10, "N=128"
    ))

    # 4. Radix-2 Cooley-Tukey FFT vs np.fft.fft
    X_r2 = compute_fft_radix2(x)
    results.append(_check_entry(
        "fft_radix2_vs_numpy", "spectral", float(np.max(np.abs(X_r2 - X_np))), 1e-10, "N=128"
    ))

    # 5. Goertzel single-bin vs np.fft.fft[k]
    k_bin = 7
    g_val = compute_goertzel(x, k_bin)
    results.append(_check_entry(
        "goertzel_vs_numpy_bin7", "spectral", float(abs(g_val - X_np[k_bin])), 1e-10, "bin k=7"
    ))

    # 6. Parseval energy conservation
    p_res = verify_parseval(x, X_man)
    results.append(_check_entry(
        "parseval_energy_theorem", "spectral", float(p_res["rel_error"]), 1e-11, "sum|x|^2 == sum|X|^2 / N"
    ))

    # 7. FIR windowed-sinc vs scipy.signal.firwin (LP, HP, BP)
    for ptype, fc in [("lowpass", 0.15), ("highpass", 0.2), ("bandpass", (0.1, 0.35))]:
        h_man, h_sp = design_fir_windowed(ptype, fc, fs=1.0, numtaps=31, window="hamming")
        results.append(_check_entry(
            f"fir_{ptype}_vs_scipy_firwin", "filters", float(np.max(np.abs(h_man - h_sp))), 1e-12, f"fc={fc}"
        ))

    # 8. Manual bilinear Butterworth vs scipy.signal.butter
    for order in (1, 2, 4):
        b_man, a_man = _manual_butter_lowpass_ba(order, fc=0.1, fs=1.0)
        b_sp, a_sp = sp_signal.butter(order, 0.1, btype="lowpass", fs=1.0)
        err = float(max(np.max(np.abs(b_man - b_sp)), np.max(np.abs(a_man - a_sp))))
        results.append(_check_entry(
            f"butter_order{order}_vs_scipy", "filters", err, 1e-11, f"order={order}, fc=0.1 Hz"
        ))

    # 9. Savitzky-Golay kernel vs scipy.signal.savgol_filter
    sg_diag = apply_filter(x, "savgol", fs=1.0, size=11, polyorder=2)
    results.append(_check_entry(
        "savgol_vs_scipy", "filters", float(sg_diag.scipy_max_diff or 0.0), 1e-11, "window=11, poly=2"
    ))

    # 10. Zero-phase Butterworth preserves symmetric peak index
    t = np.arange(200, dtype=np.float64)
    pulse = np.exp(-0.5 * ((t - 100.0) / 10.0) ** 2) + 0.02 * rng.normal(size=200)
    zp_diag = apply_filter(pulse, "butterworth_lowpass", fs=1.0, cutoff=0.1, order=4, zero_phase=True)
    results.append(_check_entry(
        "zero_phase_butterworth_peak_shift", "filters", float(abs(zp_diag.peak_shift_samples)), 1.0, "symmetric pulse"
    ))

    # 11. Stage 2 Cleaning removes -5000 short dropout & spikes without NaN
    dirty = pulse.copy()
    dirty[40:42] = -5000.0
    dirty[150] = 500.0
    _, cleaned, rep = clean_signal(dirty, CleaningConfig(long_saturation_policy="flag_nan"))
    clean_err = 0.0 if (np.all(np.isfinite(cleaned)) and rep.n_error_code == 2 and rep.n_spikes >= 1) else 1.0
    results.append(_check_entry(
        "cleaning_dropout_and_spike_removal", "cleaning", clean_err, 0.0, f"corrected={rep.n_corrected}"
    ))

    # 12. GroupKFold anti-leakage check
    groups = np.repeat(np.arange(10), 5)
    X_dummy = rng.normal(size=(50, 4))
    y_dummy = np.arange(50) % 2
    overlap_count = 0
    for tr, te in GroupKFold(n_splits=5).split(X_dummy, y_dummy, groups):
        if set(groups[tr]) & set(groups[te]):
            overlap_count += 1
    results.append(_check_entry(
        "groupkfold_zero_group_overlap", "ml_integrity", float(overlap_count), 0.0, "5-fold group isolation"
    ))

    return results


def run_capability_matrix_verification() -> list[dict[str, Any]]:
    """Verify scientific & academic capability guards for all 8 datasets."""
    expected_rules: dict[str, tuple[list[str], list[str]]] = {
        "beef": (["hz_filter", "fft", "stft", "classification", "regression"], ["drift_compensation"]),
        "pork": (["hz_filter", "fft", "stft", "classification"], ["regression", "drift_compensation"]),
        "nh3_h2": (["fft", "stft", "classification", "regression"], ["hz_filter", "drift_compensation"]),
        "explosives": (["hz_filter", "fft", "stft"], ["classification", "regression", "target_detection"]),
        "polymer": (["hz_filter", "fft", "stft"], ["classification", "regression", "target_detection"]),
        "staircase": (["fft", "classification"], ["hz_filter", "stft", "regression"]),
        "calibration": (["hz_filter", "fft", "stft", "classification", "drift_compensation"], ["regression"]),
        "fruit": (["classification"], ["hz_filter", "fft", "psd", "stft", "raw_timeline_interpolation"]),
    }

    checks: list[dict[str, Any]] = []
    for ds_id in DATASET_ORDER:
        cap = get_capability(ds_id)
        allowed_actions, blocked_actions = expected_rules[ds_id]
        failures: list[str] = []

        for act in allowed_actions:
            try:
                guard_capability(ds_id, act)
            except CapabilityBlockedError:
                failures.append(f"Expected '{act}' ALLOWED, got blocked")

        for act in blocked_actions:
            try:
                guard_capability(ds_id, act)
                failures.append(f"Expected '{act}' BLOCKED, got allowed")
            except CapabilityBlockedError:
                pass

        if ds_id == "pork" and not cap.label_conflict_note:
            failures.append("Missing pork label_conflict_note")
        if ds_id == "explosives" and not cap.restricted_mode:
            failures.append("Explosives restricted_mode must be True")

        checks.append({
            "dataset_id": ds_id,
            "display_name": cap.display_name,
            "axis_type": cap.axis_type,
            "frequency_unit": cap.frequency_unit,
            "restricted_mode": cap.restricted_mode,
            "passed": len(failures) == 0,
            "failures": failures,
        })

    return checks


def run_full_validation_suite() -> dict[str, Any]:
    """Execute both mathematical benchmarks and 8-dataset capability matrix verification."""
    benchmarks = run_mathematical_benchmarks()
    cap_checks = run_capability_matrix_verification()
    all_items = benchmarks + cap_checks
    n_passed = sum(1 for item in all_items if item["passed"])
    return {
        "all_passed": n_passed == len(all_items),
        "n_total": len(all_items),
        "n_passed": n_passed,
        "benchmarks": benchmarks,
        "capability_checks": cap_checks,
    }
