"""Integration tests on real datasets verifying DSP/ML end-to-end and strict capability guards."""

from __future__ import annotations

import numpy as np
import pytest

from enose_lab.capabilities import CapabilityBlockedError, guard_capability
from enose_lab.config import load_config
from enose_lab.dsp.cleaning import CleaningConfig, clean_recording_channel
from enose_lab.dsp.features import extract_dataset_features
from enose_lab.dsp.filters import apply_filter
from enose_lab.dsp.multivariate import (
    apply_drift_compensation,
    compute_silhouette_ranking,
    evaluate_classification_groupkfold,
    evaluate_regression_groupkfold,
)
from enose_lab.dsp.spectral import compute_fft, compute_stft, compute_welch_psd
from enose_lab.loaders import load_dataset


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_explosives_allows_dsp_blocks_ml_and_target_detection(cfg):
    recs = load_dataset("explosives", cfg, max_recordings=12)
    _, cln, _ = clean_recording_channel(recs[0], "MOX_1")

    # Exploratory DSP allowed
    diag = apply_filter(cln, "butterworth_lowpass", fs=1.0, cutoff=0.1, order=4, dataset_id="explosives")
    assert diag.filtered.shape == cln.shape
    fft_res = compute_fft(cln, fs=1.0, dataset_id="explosives")
    assert fft_res["parseval"]["passed"] is True
    stft_res = compute_stft(cln, fs=1.0, nperseg=64, dataset_id="explosives")
    assert stft_res["magnitude_db"].ndim == 2

    # Labels suppressed and ML/target detection completely blocked
    feats = extract_dataset_features(recs, "explosives")
    assert all(lbl is None for lbl in feats["labels"])
    with pytest.raises(CapabilityBlockedError):
        evaluate_classification_groupkfold(feats["X"], ["A"] * 12, feats["groups"], "explosives")
    with pytest.raises(CapabilityBlockedError):
        evaluate_regression_groupkfold(feats["X"], np.zeros(12), feats["groups"], "explosives")
    with pytest.raises(CapabilityBlockedError):
        guard_capability("explosives", "target_detection")


def test_staircase_voltage_axis_blocks_hz_and_stft(cfg):
    recs = load_dataset("staircase", cfg, max_recordings=30)
    _, cln, _ = clean_recording_channel(recs[0], "MOS_01")

    fft_res = compute_fft(cln, fs=5.0, dataset_id="staircase")
    assert fft_res["freq_unit"] == "cycles/V"

    with pytest.raises(CapabilityBlockedError):
        apply_filter(cln, "butterworth_lowpass", fs=5.0, cutoff=1.0, dataset_id="staircase", cutoff_in_hz=True)
    with pytest.raises(CapabilityBlockedError):
        compute_stft(cln, fs=5.0, nperseg=8, dataset_id="staircase")

    feats = extract_dataset_features(recs, "staircase")
    assert any("max_abs_dR_dV" in fn for fn in feats["feature_names"])


def test_nh3_h2_blocks_hz_filters_and_runs_regression_groupkfold(cfg):
    recs = load_dataset("nh3_h2", cfg)
    _, cln, _ = clean_recording_channel(recs[0], "feature 1")

    fft_res = compute_fft(cln, fs=1.0, dataset_id="nh3_h2")
    assert fft_res["freq_unit"] == "cycles/sample"

    with pytest.raises(CapabilityBlockedError):
        apply_filter(cln, "fir_lowpass", fs=1.0, cutoff=0.1, dataset_id="nh3_h2", cutoff_in_hz=True)

    feats = extract_dataset_features(recs, "nh3_h2")
    y_a = np.array([m["Gas A"] for m in feats["metadata"]], dtype=float)
    y_b = np.array([m["Gas B"] for m in feats["metadata"]], dtype=float)
    reg_a = evaluate_regression_groupkfold(feats["X"], y_a, feats["groups"], "nh3_h2", alpha=1.0, n_splits=5)
    reg_b = evaluate_regression_groupkfold(feats["X"], y_b, feats["groups"], "nh3_h2", alpha=1.0, n_splits=5)
    assert reg_a["r2"] > 0.75
    assert reg_b["r2"] > 0.85


def test_polymer_allows_stft_blocks_classification_and_regression(cfg):
    recs = load_dataset("polymer", cfg, max_recordings=2)
    _, cln, _ = clean_recording_channel(recs[0], "Sensor 1")

    stft_res = compute_stft(cln, fs=1.0 / 30.0, nperseg=128, dataset_id="polymer")
    assert stft_res["magnitude_db"].shape[0] > 10

    feats = extract_dataset_features(recs, "polymer")
    with pytest.raises(CapabilityBlockedError):
        evaluate_classification_groupkfold(feats["X"], ["A", "B"], feats["groups"], "polymer")
    with pytest.raises(CapabilityBlockedError):
        evaluate_regression_groupkfold(feats["X"], np.zeros(2), feats["groups"], "polymer")


def test_fruit_blocks_spectral_hz_and_fuses_by_sample_id_label(cfg):
    recs = load_dataset("fruit", cfg)
    # Pick a recording with >= 10 points
    rec = next(r for r in recs if r.n_samples >= 20)
    _, cln, _ = clean_recording_channel(rec, rec.gas_channels[0].name)

    with pytest.raises(CapabilityBlockedError):
        compute_fft(cln, fs=1.0, dataset_id="fruit", is_regular_axis=rec.axis.is_regular)
    with pytest.raises(CapabilityBlockedError):
        compute_welch_psd(cln, fs=1.0, dataset_id="fruit", is_regular_axis=rec.axis.is_regular)
    with pytest.raises(CapabilityBlockedError):
        compute_stft(cln, fs=1.0, dataset_id="fruit", is_regular_axis=rec.axis.is_regular)
    with pytest.raises(CapabilityBlockedError):
        apply_filter(
            cln, "butterworth_lowpass", fs=1.0, cutoff=0.1,
            dataset_id="fruit", is_regular_axis=rec.axis.is_regular, has_valid_nyquist=rec.axis.has_valid_nyquist
        )

    feats = extract_dataset_features(recs, "fruit")
    assert feats["fusion_mode"] == "async_sample_id_label_no_raw_interpolation"
    clf = evaluate_classification_groupkfold(feats["X"], feats["labels"], feats["groups"], "fruit", model_name="knn", n_splits=5)
    assert clf["accuracy_mean"] > clf["permutation_baseline_accuracy"]


def test_beef_tvc_regression_groupkfold_by_cut(cfg):
    recs = load_dataset("beef", cfg)
    # Build windowed segments per cut while keeping cut_name as GroupKFold group_id!
    X_rows, y_tvc, groups = [], [], []
    for rec in recs:
        # 12 cuts x 10 non-overlapping 222-min windows
        tvc_series = rec.targets["TVC"]
        for w_i in range(10):
            s0, s1 = w_i * 222, (w_i + 1) * 222
            seg_means = np.mean(rec.gas_data[s0:s1, :], axis=0)
            X_rows.append(seg_means)
            y_tvc.append(float(np.mean(tvc_series[s0:s1])))
            groups.append(rec.group_id)

    reg = evaluate_regression_groupkfold(
        np.vstack(X_rows), np.array(y_tvc), groups, dataset_id="beef", alpha=1.0, n_splits=6
    )
    assert reg["n_groups"] == 12
    assert "GroupKFold" in reg["cv_strategy"]
    assert np.isfinite(reg["rmse"])


def test_pork_and_calibration_integration(cfg):
    pork = load_dataset("pork", cfg)
    f_pork = extract_dataset_features(pork, "pork")
    clf_pork = evaluate_classification_groupkfold(f_pork["X"], f_pork["labels"], f_pork["groups"], "pork", model_name="lda")
    assert clf_pork["accuracy_mean"] > 0.80

    cal = load_dataset("calibration", cfg, max_recordings=80)
    f_cal = extract_dataset_features(cal, "calibration", max_channels=10)
    assert np.all(np.isfinite(f_cal["X"]))
