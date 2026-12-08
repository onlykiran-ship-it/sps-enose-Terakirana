"""100% Python Computational DSP Engine for E-NOSE SIGNAL LAB V2.0."""

from .cleaning import CleaningConfig, CleaningReport, clean_recording_channel, clean_signal
from .operations import cross_correlate, first_order_inverse_compensate, signal_operation
from .convolution import convolve_direct, convolve_fft, kernel_frequency_response, make_kernel
from .filters import (
    FilterDiagnostics,
    FilterRecommendation,
    apply_filter,
    compare_and_recommend_filters,
    design_butterworth_sos,
    design_fir_windowed,
)
from .spectral import (
    compute_dft_manual,
    compute_fft,
    compute_goertzel,
    compute_stft,
    compute_welch_psd,
    verify_parseval,
)
from .features import extract_channel_features, extract_dataset_features
from .multivariate import (
    apply_drift_compensation,
    compute_pca,
    compute_silhouette_ranking,
    evaluate_classification_groupkfold,
    evaluate_regression_groupkfold,
)

__all__ = [
    "CleaningConfig",
    "CleaningReport",
    "clean_signal",
    "clean_recording_channel",
    "signal_operation",
    "cross_correlate",
    "first_order_inverse_compensate",
    "convolve_direct",
    "convolve_fft",
    "make_kernel",
    "kernel_frequency_response",
    "FilterDiagnostics",
    "FilterRecommendation",
    "design_fir_windowed",
    "design_butterworth_sos",
    "apply_filter",
    "compare_and_recommend_filters",
    "compute_dft_manual",
    "compute_fft",
    "compute_goertzel",
    "compute_welch_psd",
    "compute_stft",
    "verify_parseval",
    "extract_channel_features",
    "extract_dataset_features",
    "compute_pca",
    "compute_silhouette_ranking",
    "apply_drift_compensation",
    "evaluate_classification_groupkfold",
    "evaluate_regression_groupkfold",
]
