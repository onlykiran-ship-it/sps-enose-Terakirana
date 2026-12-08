"""Unit tests for Stage 2 Cleaning, Signal Operations, Convolution, Filters, and Spectral DSP."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sp_signal

from enose_lab.capabilities import CapabilityBlockedError
from enose_lab.dsp.cleaning import CleaningConfig, clean_signal
from enose_lab.dsp.convolution import convolve_direct, convolve_fft, kernel_frequency_response, make_kernel
from enose_lab.dsp.filters import (
    apply_filter,
    compare_and_recommend_filters,
    design_butterworth_sos,
    design_fir_windowed,
)
from enose_lab.dsp.operations import cross_correlate, first_order_inverse_compensate, signal_operation
from enose_lab.dsp.spectral import (
    compute_dft_manual,
    compute_fft,
    compute_fft_radix2,
    compute_goertzel,
    compute_stft,
    compute_welch_psd,
    verify_parseval,
)


def test_cleaning_short_dropout_vs_long_saturation_and_spikes():
    t = np.linspace(0, 10, 100)
    raw_orig = 100.0 + 5.0 * np.sin(t)
    dirty = raw_orig.copy()
    dirty[10] = np.nan
    dirty[11] = -5000.0  # 2-sample short dropout -> reconstructed
    dirty[30] = np.inf   # 1-sample short dropout -> reconstructed
    dirty[50] = 900.0    # isolated extreme spike -> suppressed before linear filter
    dirty[70:82] = -5000.0  # 12-sample long saturation -> retained_with_warning

    raw_snapshot = dirty.copy()
    raw_ret, cleaned, rep = clean_signal(
        dirty,
        CleaningConfig(dropout_max_consecutive=5, long_saturation_policy="flag_nan", remove_spikes=True),
        channel_name="G_test",
    )

    # Raw must remain untouched
    assert np.array_equal(dirty, raw_snapshot, equal_nan=True)
    assert np.array_equal(raw_ret, raw_snapshot, equal_nan=True)
    assert rep.status == "retained_with_warning"
    assert rep.n_nan == 1
    assert rep.n_inf == 1
    assert rep.n_error_code == 13
    assert rep.n_short_dropout_points == 3
    assert rep.n_long_saturation_points == 12
    assert rep.n_spikes >= 1
    assert 50 in rep.spike_indices
    assert np.isfinite(cleaned[10]) and np.isfinite(cleaned[11]) and np.isfinite(cleaned[30])
    assert cleaned[50] < 150.0  # Spike removed
    assert np.all(np.isnan(cleaned[70:82]))  # Long saturation flagged as NaN


def test_cleaning_excluded_and_quasi_constant_zscore_safe():
    arr = np.full(40, 42.0)
    _, cleaned_qc, rep_qc = clean_signal(arr, CleaningConfig(baseline_mode="zscore"), channel_name="QC")
    assert rep_qc.is_quasi_constant is True
    assert np.allclose(cleaned_qc, 0.0)
    assert np.all(np.isfinite(cleaned_qc))

    bad = np.full(40, -5000.0)
    bad[:5] = 10.0
    _, cleaned_ex, rep_ex = clean_signal(bad, channel_name="BAD")
    assert rep_ex.status == "excluded"
    assert np.sum(np.isnan(cleaned_ex)) == 35


def test_cleaning_baseline_modes_and_detrend():
    x = np.concatenate([np.full(20, 10.0), np.full(20, 20.0)])
    _, diff_sig, _ = clean_signal(x, CleaningConfig(baseline_mode="difference", remove_spikes=False))
    assert np.allclose(diff_sig[:20], 0.0)
    assert np.allclose(diff_sig[20:], 10.0)

    _, rel_sig, _ = clean_signal(x, CleaningConfig(baseline_mode="relative", remove_spikes=False))
    assert np.allclose(rel_sig[:20], 0.0)
    assert np.allclose(rel_sig[20:], 1.0)

    ramp = 5.0 + 0.5 * np.arange(50, dtype=float)
    _, det_sig, rep_det = clean_signal(ramp, CleaningConfig(detrend=True, remove_spikes=False))
    assert rep_det.detrend_applied is True
    assert np.max(np.abs(det_sig)) < 1e-11


def test_signal_operations_and_matched_filter_and_first_order():
    a = np.linspace(1.0, 10.0, 100)
    b = np.full(100, 2.0)
    res_add = signal_operation(a, "add", b, unit1="Ohm", unit2="Ohm")
    assert np.allclose(res_add["output"], a + b)

    with pytest.raises(ValueError):
        signal_operation(a, "add", b, unit1="Ohm", unit2="C", allow_unit_mismatch=False)

    res_w = signal_operation(a, "weighted", b, w1=0.7, w2=0.3)
    assert np.allclose(res_w["output"], 0.7 * a + 0.3 * b)

    # Matched filter recovers shifted template lag
    tpl = np.exp(-0.5 * ((np.arange(20) - 10.0) / 2.5) ** 2)
    sig = np.zeros(100)
    sig[40:60] = tpl
    cc_raw = cross_correlate(sig, tpl, demean=False)
    assert cc_raw["peak_lag"] == 40
    assert cc_raw["peak_value"] == pytest.approx(1.0, abs=1e-6)
    cc_dm = cross_correlate(sig + 50.0, tpl + 50.0, demean=True)
    assert cc_dm["peak_lag"] == 40

    # First-order inverse compensation speeds up exponential step response
    tau = 5.0
    t = np.arange(80, dtype=float)
    y = 1.0 - np.exp(-t / tau)
    inv = first_order_inverse_compensate(y, tau=tau, dt=1.0, sg_window=5, sg_polyorder=2)
    assert inv["compensated"][5] > y[5]


def test_convolution_modes_boundaries_and_fft_equivalence():
    rng = np.random.default_rng(123)
    x = rng.normal(5.0, 1.5, size=100)
    h = make_kernel("gaussian", size=9, sigma=1.5)

    for mode in ("full", "same", "valid"):
        y_dir = convolve_direct(x, h, mode=mode, boundary="zero")
        y_np = np.convolve(x, h, mode=mode)
        assert np.allclose(y_dir, y_np, atol=1e-12)

    y_fft = convolve_fft(x, h, mode="same")
    assert np.allclose(y_fft, convolve_direct(x, h, mode="same", boundary="zero"), atol=1e-11)

    # Constant signal with odd_sym/reflect/edge must have zero edge drop
    const = np.full(50, 25.0)
    for bnd in ("edge", "reflect", "odd_sym"):
        y_c = convolve_direct(const, h, mode="same", boundary=bnd)
        assert np.allclose(y_c, 25.0, atol=1e-12)

    fr = kernel_frequency_response(h, fs=1.0)
    assert fr["mag_db"][0] == pytest.approx(0.0, abs=1e-6)


def test_filters_lti_vs_non_lti_and_causal_vs_zerophase():
    rng = np.random.default_rng(7)
    t = np.arange(300, dtype=float)
    pulse = 10.0 * np.exp(-0.5 * ((t - 150.0) / 12.0) ** 2)
    noisy = pulse + 0.1 * rng.normal(size=300)

    # Causal Butterworth shifts peak; Zero-phase keeps peak centered
    diag_causal = apply_filter(noisy, "butterworth_lowpass", fs=1.0, cutoff=0.05, order=4, zero_phase=False)
    diag_zp = apply_filter(noisy, "butterworth_lowpass", fs=1.0, cutoff=0.05, order=4, zero_phase=True)
    assert diag_causal.is_lti is True and diag_causal.freq_response is not None
    assert abs(diag_causal.peak_shift_samples) > abs(diag_zp.peak_shift_samples)
    assert abs(diag_zp.peak_shift_samples) <= 2

    # FIR comparison vs SciPy firwin
    for ptype, fc in [("lowpass", 0.12), ("highpass", 0.2), ("bandpass", (0.08, 0.3))]:
        h_man, h_sp = design_fir_windowed(ptype, fc, fs=1.0, numtaps=31)
        assert np.allclose(h_man, h_sp, atol=1e-12)

    # Non-LTI filters must emit warning, no H(f), and reject isolated spike
    spiky = pulse.copy()
    spiky[80] = 200.0
    for nl_name in ("median", "hampel", "trimmed_mean"):
        diag_nl = apply_filter(spiky, nl_name, fs=1.0, size=7)
        assert diag_nl.is_lti is False
        assert diag_nl.freq_response is None
        assert diag_nl.non_lti_warning is not None
        assert np.allclose(diag_nl.local_deviation, np.abs(spiky - diag_nl.filtered))
        assert diag_nl.filtered[80] < 20.0

    # Adaptive filter recommendation returns scored sorted list
    recs = compare_and_recommend_filters(noisy, fs=1.0)
    assert len(recs) >= 6
    assert recs[0].score >= recs[-1].score


def test_dft_fft_goertzel_parseval_and_resolution():
    rng = np.random.default_rng(99)
    x = rng.normal(0.0, 1.0, size=64)
    X_np = np.fft.fft(x)

    assert np.allclose(compute_dft_manual(x), X_np, atol=1e-10)
    assert np.allclose(compute_fft_radix2(x), X_np, atol=1e-10)
    assert abs(compute_goertzel(x, 5) - X_np[5]) < 1e-10

    # Non-power-of-2 radix-2 pads cleanly to next pow2
    x_nonpow = rng.normal(0.0, 1.0, size=50)
    assert compute_fft_radix2(x_nonpow).size == 64

    # Parseval across all 4 windows
    fs = 10.0
    t = np.arange(128) / fs
    tone = 2.0 * np.cos(2.0 * np.pi * 1.5 * t)
    for win in ("rectangular", "hann", "hamming", "blackman"):
        res = compute_fft(tone, fs=fs, window=win, nfft=1024)
        assert res["parseval"]["passed"] is True
        assert res["parseval"]["rel_error"] < 1e-11
        assert res["df_physical"] == pytest.approx(fs / 128)
        assert res["df_grid"] == pytest.approx(fs / 1024)
        assert res["dominant_freq"] == pytest.approx(1.5, abs=0.05)

    psd = compute_welch_psd(tone, fs=fs, nperseg=64, overlap_frac=0.5)
    assert psd["freqs"].size == 33
    stft = compute_stft(tone, fs=fs, nperseg=32, overlap_frac=0.75)
    assert stft["colormap"] == "viridis"
    assert stft["magnitude_db"].shape[0] == 17
