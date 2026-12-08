"""Stage 4c: PCA (StandardScaler+SVD), Calibration Silhouette Ranking, Drift Compensation, and GroupKFold ML."""

from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..capabilities import guard_capability


def compute_pca(
    X: np.ndarray,
    feature_names: list[str] | None = None,
    n_components: int = 5,
    top_k_loadings: int = 8,
) -> dict[str, Any]:
    """Compute PCA via StandardScaler + SVD with quasi-constant feature protection."""
    mat = np.asarray(X, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2:
        raise ValueError("PCA membutuhkan matriks fitur 2D dengan minimal 2 sampel.")

    n_samples, n_feats = mat.shape
    names = feature_names if feature_names is not None else [f"f_{i}" for i in range(n_feats)]

    # Guard against zero-variance / quasi-constant columns before scaling
    stds = np.std(mat, axis=0)
    means = np.mean(mat, axis=0)
    safe_stds = np.where(stds > 1e-12, stds, 1.0)
    Z = (mat - means) / safe_stds
    Z[:, stds <= 1e-12] = 0.0

    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    eigvals = (S ** 2) / max(1, n_samples - 1)
    total_var = float(np.sum(eigvals))
    evr = eigvals / total_var if total_var > 1e-15 else np.zeros_like(eigvals)
    cum_evr = np.cumsum(evr)

    k = min(int(n_components), Vt.shape[0])
    scores = Z @ Vt[:k, :].T
    loadings = Vt[:k, :]

    top_loadings: list[dict[str, Any]] = []
    for pc_idx in range(min(3, k)):
        w = loadings[pc_idx]
        order = np.argsort(np.abs(w))[::-1][:top_k_loadings]
        top_loadings.append({
            "pc": f"PC{pc_idx + 1}",
            "features": [
                {"name": names[j], "loading": float(w[j]), "abs_loading": float(abs(w[j]))}
                for j in order
            ],
        })

    return {
        "n_samples": n_samples,
        "n_features": n_feats,
        "n_components": k,
        "scores": scores,
        "explained_variance": eigvals[:k],
        "explained_variance_ratio": evr[:k],
        "cumulative_variance_ratio": cum_evr[:k],
        "loadings": loadings,
        "top_loadings": top_loadings,
    }


def compute_silhouette_ranking(
    X: np.ndarray,
    chemicals: list[str] | np.ndarray,
    batches: list[str] | np.ndarray,
) -> dict[str, Any]:
    """Compute per-chemical Silhouette Coefficient between Batch 1 and Batch 2 (Calibration dataset).

    Low silhouette (~0) indicates overlapping batches (low drift -> stable calibration candidate).
    High silhouette (~1) indicates strong batch separation (severe drift).
    """
    mat = np.asarray(X, dtype=np.float64)
    chem_arr = np.asarray(chemicals)
    batch_arr = np.asarray(batches)

    unique_chems = sorted(set(chem_arr.tolist()))
    ranking: list[dict[str, Any]] = []

    for chem in unique_chems:
        mask = chem_arr == chem
        sub_X = mat[mask]
        sub_b = batch_arr[mask]
        unique_b = sorted(set(sub_b.tolist()))
        if len(unique_b) < 2 or sub_X.shape[0] < 4:
            continue

        stds = np.std(sub_X, axis=0)
        keep = stds > 1e-12
        if not np.any(keep):
            continue
        sub_Z = StandardScaler().fit_transform(sub_X[:, keep])
        b_codes = np.array([unique_b.index(b) for b in sub_b])
        s_score = float(silhouette_score(sub_Z, b_codes))
        s_samples = silhouette_samples(sub_Z, b_codes)
        ranking.append({
            "chemical": str(chem),
            "silhouette": s_score,
            "silhouette_std": float(np.std(s_samples)),
            "n_batch_1": int(np.sum(b_codes == 0)),
            "n_batch_2": int(np.sum(b_codes == 1)),
            "drift_severity": "low_stable_candidate" if s_score < 0.15 else ("moderate" if s_score < 0.35 else "high_drift"),
        })

    ranking.sort(key=lambda d: d["silhouette"])
    return {
        "n_chemicals": len(ranking),
        "ranking": ranking,
        "recommended_calibration_chemicals": [r["chemical"] for r in ranking[:4]],
        "most_drifted_chemicals": [r["chemical"] for r in ranking[-4:]][::-1],
    }


def apply_drift_compensation(
    X_calib: np.ndarray,
    batches_calib: list[str] | np.ndarray,
    chemicals_calib: list[str] | np.ndarray,
    X_eval: np.ndarray,
    batches_eval: list[str] | np.ndarray,
    method: str = "affine",
    reference_batch: str = "batch_1",
    target_batch: str = "batch_2",
    calibration_chemicals: list[str] | None = None,
) -> dict[str, Any]:
    """Fit cross-batch drift compensation STRICTLY on X_calib subset and apply to held-out X_eval.

    Supported methods:
      - 'additive': x_corr = x - (mu_target - mu_ref)
      - 'ratio':    x_corr = x * (mu_ref / mu_target)
      - 'affine':   x_corr = (x - mu_target) * (std_ref / std_target) + mu_ref
    """
    Xc = np.asarray(X_calib, dtype=np.float64)
    Xe = np.asarray(X_eval, dtype=np.float64)
    bc = np.asarray(batches_calib)
    cc = np.asarray(chemicals_calib)
    be = np.asarray(batches_eval)

    chem_mask = np.isin(cc, calibration_chemicals) if calibration_chemicals else np.ones(len(cc), dtype=bool)
    ref_mask = (bc == reference_batch) & chem_mask
    tgt_mask = (bc == target_batch) & chem_mask

    if not np.any(ref_mask) or not np.any(tgt_mask):
        raise ValueError("Subset kalibrasi harus memuat sampel dari reference_batch dan target_batch.")

    # Match overlapping calibration chemicals to avoid class-imbalance bias in shift estimation
    common_chems = sorted(set(cc[ref_mask].tolist()) & set(cc[tgt_mask].tolist()))
    if common_chems:
        ref_means = np.mean([np.mean(Xc[(bc == reference_batch) & (cc == ch)], axis=0) for ch in common_chems], axis=0)
        tgt_means = np.mean([np.mean(Xc[(bc == target_batch) & (cc == ch)], axis=0) for ch in common_chems], axis=0)
    else:
        ref_means = np.mean(Xc[ref_mask], axis=0)
        tgt_means = np.mean(Xc[tgt_mask], axis=0)

    ref_stds = np.std(Xc[ref_mask], axis=0)
    tgt_stds = np.std(Xc[tgt_mask], axis=0)

    Xe_corr = Xe.copy()
    apply_mask = be == target_batch

    if method == "additive":
        shift = tgt_means - ref_means
        Xe_corr[apply_mask] = Xe[apply_mask] - shift
    elif method == "ratio":
        scale = np.where(np.abs(tgt_means) > 1e-9, ref_means / tgt_means, 1.0)
        Xe_corr[apply_mask] = Xe[apply_mask] * scale
    elif method == "affine":
        scale = np.where(tgt_stds > 1e-9, ref_stds / tgt_stds, 1.0)
        Xe_corr[apply_mask] = (Xe[apply_mask] - tgt_means) * scale + ref_means
    else:
        raise ValueError(f"Unknown drift compensation method '{method}'. Expected additive|ratio|affine.")

    return {
        "method": method,
        "reference_batch": reference_batch,
        "target_batch": target_batch,
        "calibration_chemicals_used": common_chems,
        "n_calib_ref": int(np.sum(ref_mask)),
        "n_calib_tgt": int(np.sum(tgt_mask)),
        "n_eval_transformed": int(np.sum(apply_mask)),
        "X_eval_corrected": Xe_corr,
    }


def evaluate_classification_groupkfold(
    X: np.ndarray,
    y: list[str] | np.ndarray,
    groups: list[str] | np.ndarray,
    dataset_id: str,
    model_name: str = "lda",
    n_splits: int = 5,
    k_neighbors: int = 5,
    run_permutation_baseline: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """Leakage-free GroupKFold classification (LDA or k-NN) with StandardScaler inside Pipeline & permutation check."""
    guard_capability(dataset_id, "classification")
    guard_capability(dataset_id, "target_detection")

    mat = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=str)
    g_arr = np.asarray(groups, dtype=str)

    unique_groups = np.unique(g_arr)
    unique_classes = sorted(set(y_arr.tolist()))
    if len(unique_classes) < 2:
        raise ValueError("Klasifikasi membutuhkan minimal 2 kelas.")
    eff_splits = min(int(n_splits), len(unique_groups))
    if eff_splits < 2:
        raise ValueError("GroupKFold membutuhkan minimal 2 grup unik.")

    def _make_pipe() -> Pipeline:
        if model_name.lower() == "lda":
            clf = LinearDiscriminantAnalysis()
        elif model_name.lower() in ("knn", "k-nn"):
            clf = KNeighborsClassifier(n_neighbors=max(1, int(k_neighbors)))
        else:
            raise ValueError(f"Unknown classifier '{model_name}'. Expected lda|knn.")
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    gkf = GroupKFold(n_splits=eff_splits)
    fold_accs: list[float] = []
    fold_f1s: list[float] = []
    y_true_all: list[str] = []
    y_pred_all: list[str] = []

    for train_idx, test_idx in gkf.split(mat, y_arr, g_arr):
        pipe = _make_pipe()
        pipe.fit(mat[train_idx], y_arr[train_idx])
        preds = pipe.predict(mat[test_idx])
        fold_accs.append(float(accuracy_score(y_arr[test_idx], preds)))
        fold_f1s.append(float(f1_score(y_arr[test_idx], preds, average="macro", zero_division=0)))
        y_true_all.extend(y_arr[test_idx].tolist())
        y_pred_all.extend(preds.tolist())

    cm = confusion_matrix(y_true_all, y_pred_all, labels=unique_classes).tolist()

    perm_acc_mean: float | None = None
    if run_permutation_baseline:
        rng = np.random.default_rng(random_state)
        y_perm = rng.permutation(y_arr)
        perm_accs: list[float] = []
        for train_idx, test_idx in gkf.split(mat, y_perm, g_arr):
            pipe = _make_pipe()
            pipe.fit(mat[train_idx], y_perm[train_idx])
            preds_p = pipe.predict(mat[test_idx])
            perm_accs.append(float(accuracy_score(y_perm[test_idx], preds_p)))
        perm_acc_mean = float(np.mean(perm_accs))

    return {
        "dataset_id": dataset_id,
        "model": model_name,
        "cv_strategy": f"GroupKFold({eff_splits})",
        "n_samples": int(mat.shape[0]),
        "n_groups": int(len(unique_groups)),
        "class_names": unique_classes,
        "accuracy_mean": float(np.mean(fold_accs)),
        "accuracy_std": float(np.std(fold_accs)),
        "f1_macro_mean": float(np.mean(fold_f1s)),
        "fold_accuracies": fold_accs,
        "confusion_matrix": cm,
        "permutation_baseline_accuracy": perm_acc_mean,
    }


def evaluate_regression_groupkfold(
    X: np.ndarray,
    y: np.ndarray,
    groups: list[str] | np.ndarray,
    dataset_id: str,
    alpha: float = 1.0,
    n_splits: int = 5,
    run_permutation_baseline: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """Leakage-free GroupKFold Ridge Regression with StandardScaler inside Pipeline & permutation check."""
    guard_capability(dataset_id, "regression")

    mat = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    g_arr = np.asarray(groups, dtype=str)

    unique_groups = np.unique(g_arr)
    eff_splits = min(int(n_splits), len(unique_groups))
    if eff_splits < 2:
        raise ValueError("GroupKFold membutuhkan minimal 2 grup unik.")

    gkf = GroupKFold(n_splits=eff_splits)
    y_true_all = np.zeros_like(y_arr)
    y_pred_all = np.zeros_like(y_arr)
    seen = np.zeros(y_arr.size, dtype=bool)

    for train_idx, test_idx in gkf.split(mat, y_arr, g_arr):
        pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=float(alpha)))])
        pipe.fit(mat[train_idx], y_arr[train_idx])
        preds = pipe.predict(mat[test_idx])
        y_true_all[test_idx] = y_arr[test_idx]
        y_pred_all[test_idx] = preds
        seen[test_idx] = True

    r2 = float(r2_score(y_true_all[seen], y_pred_all[seen]))
    rmse = float(np.sqrt(mean_squared_error(y_true_all[seen], y_pred_all[seen])))
    mae = float(mean_absolute_error(y_true_all[seen], y_pred_all[seen]))

    perm_r2: float | None = None
    if run_permutation_baseline:
        rng = np.random.default_rng(random_state)
        y_perm = rng.permutation(y_arr)
        yp_pred = np.zeros_like(y_arr)
        for train_idx, test_idx in gkf.split(mat, y_perm, g_arr):
            pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=float(alpha)))])
            pipe.fit(mat[train_idx], y_perm[train_idx])
            yp_pred[test_idx] = pipe.predict(mat[test_idx])
        perm_r2 = float(r2_score(y_perm[seen], yp_pred[seen]))

    return {
        "dataset_id": dataset_id,
        "model": f"Ridge(alpha={alpha})",
        "cv_strategy": f"GroupKFold({eff_splits})",
        "n_samples": int(mat.shape[0]),
        "n_groups": int(len(unique_groups)),
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "y_true": y_true_all[seen].tolist(),
        "y_pred": y_pred_all[seen].tolist(),
        "permutation_baseline_r2": perm_r2,
    }
