"""Unit & regression tests for PCA, Silhouette Ranking, Drift Compensation, and Anti-Leakage GroupKFold."""

from __future__ import annotations

import numpy as np
import pytest

from enose_lab.dsp.multivariate import (
    apply_drift_compensation,
    compute_pca,
    compute_silhouette_ranking,
    evaluate_classification_groupkfold,
    evaluate_regression_groupkfold,
)
from enose_lab.validation import run_full_validation_suite


def test_pca_handles_quasi_constant_columns():
    rng = np.random.default_rng(1)
    X = np.column_stack([
        rng.normal(0, 2, size=30),
        rng.normal(0, 1, size=30),
        np.full(30, 5.0),  # zero variance
    ])
    res = compute_pca(X, feature_names=["a", "b", "const"], n_components=3)
    assert np.all(np.isfinite(res["scores"]))
    assert np.isclose(np.sum(res["explained_variance_ratio"]), 1.0, atol=1e-6)


def test_groupkfold_prevents_correlated_duplicate_leakage():
    """Verify GroupKFold blocks inflated accuracy when replicates within a group are identical."""
    rng = np.random.default_rng(42)
    # 10 subjects/groups, each with 6 nearly-identical samples, randomly assigned class 0 or 1
    # A leaky random KFold would memorize subject fingerprints (~100%), while GroupKFold (~50%) is honest.
    n_groups = 10
    reps_per_group = 6
    group_centroids = rng.normal(0, 5.0, size=(n_groups, 8))
    group_labels = np.array([f"C{g % 2}" for g in range(n_groups)])

    X_list, y_list, g_list = [], [], []
    for g in range(n_groups):
        for _ in range(reps_per_group):
            X_list.append(group_centroids[g] + rng.normal(0, 0.01, size=8))
            y_list.append(group_labels[g])
            g_list.append(f"subj_{g}")

    X = np.vstack(X_list)
    res = evaluate_classification_groupkfold(
        X, y_list, g_list, dataset_id="pork", model_name="knn", n_splits=5, k_neighbors=1
    )
    # Because group centroids are random noise wrt class labels, honest GroupKFold cannot exceed random (~0.5)
    assert res["n_groups"] == n_groups
    assert res["accuracy_mean"] < 0.85


def test_groupkfold_regression_and_permutation_baseline():
    rng = np.random.default_rng(10)
    n_groups = 12
    X_list, y_list, g_list = [], [], []
    for g in range(n_groups):
        conc = float(g * 25.0)
        for _ in range(3):
            x_row = np.array([conc * 0.1, conc * 0.05 + rng.normal(0, 0.1), rng.normal(0, 1.0)])
            X_list.append(x_row)
            y_list.append(conc)
            g_list.append(f"blk_{g}")

    res = evaluate_regression_groupkfold(
        np.vstack(X_list), np.array(y_list), g_list, dataset_id="nh3_h2", alpha=0.1, n_splits=6
    )
    assert res["r2"] > 0.95
    assert res["permutation_baseline_r2"] < 0.2


def test_silhouette_and_heldout_drift_compensation():
    rng = np.random.default_rng(77)
    # Chemical A stable across batches; Chemical B shifted strongly in batch_2
    X_b1_A = rng.normal(0.0, 0.3, size=(10, 4))
    X_b2_A = rng.normal(0.05, 0.3, size=(10, 4))
    X_b1_B = rng.normal(5.0, 0.3, size=(10, 4))
    X_b2_B = rng.normal(12.0, 0.3, size=(10, 4))

    X = np.vstack([X_b1_A, X_b2_A, X_b1_B, X_b2_B])
    chems = np.array(["ChemA"] * 20 + ["ChemB"] * 20)
    batches = np.array(["batch_1"] * 10 + ["batch_2"] * 10 + ["batch_1"] * 10 + ["batch_2"] * 10)

    sil = compute_silhouette_ranking(X, chems, batches)
    assert sil["ranking"][0]["chemical"] == "ChemA"
    assert sil["ranking"][1]["chemical"] == "ChemB"
    assert sil["ranking"][0]["silhouette"] < sil["ranking"][1]["silhouette"]

    # Fit affine/additive drift compensation strictly on first half (calib), evaluate on second half (held-out)
    cal_idx = np.r_[0:5, 10:15, 20:25, 30:35]
    eval_idx = np.r_[5:10, 15:20, 25:30, 35:40]
    for method in ("additive", "ratio", "affine"):
        d_res = apply_drift_compensation(
            X[cal_idx], batches[cal_idx], chems[cal_idx],
            X[eval_idx], batches[eval_idx],
            method=method,
        )
        assert d_res["X_eval_corrected"].shape == X[eval_idx].shape
        assert np.all(np.isfinite(d_res["X_eval_corrected"]))


def test_validation_center_suite_all_pass():
    report = run_full_validation_suite()
    assert report["all_passed"] is True
    assert report["n_passed"] == report["n_total"]
