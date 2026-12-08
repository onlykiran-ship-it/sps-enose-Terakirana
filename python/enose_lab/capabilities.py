"""Dataset capability matrix and scientific domain guards for all 8 E-Nose datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass


class CapabilityBlockedError(ValueError):
    """Raised when an operation violates a dataset's physical, sampling, or academic guard."""


@dataclass(frozen=True)
class DatasetCapability:
    """Formal DSP & ML capability specification for one dataset."""

    dataset_id: str
    order_index: int
    display_name: str
    short_description: str
    axis_type: str  # time | sample_index | heater_voltage | timestamp_async
    axis_label: str
    axis_unit: str
    frequency_unit: str  # Hz | cycles/sample | cycles/V | blocked
    nominal_dt: float | None
    nominal_fs: float | None
    is_regular_sampling: bool
    has_valid_nyquist: bool
    supports_time_hz_filters: bool
    supports_fft: bool
    supports_stft: bool
    supports_derivative_dt: bool
    supports_derivative_dv: bool
    supports_classification: bool
    supports_regression: bool
    supports_target_detection: bool
    supports_drift_compensation: bool
    restricted_mode: bool
    restriction_reason: str | None = None
    label_conflict_note: str | None = None
    feature_alignment_mode: str = "synchronized_series"

    def to_dict(self) -> dict:
        return asdict(self)


CAPABILITY_MATRIX: dict[str, DatasetCapability] = {
    "beef": DatasetCapability(
        dataset_id="beef",
        order_index=1,
        display_name="01 Beef Cuts Spoilage",
        short_description="12 potongan daging sapi, 11 sensor MOS (MQ), Ts=60 s (fs=1/60 Hz), label kualitas 1-4 & regresi TVC.",
        axis_type="time",
        axis_label="Time (s)",
        axis_unit="s",
        frequency_unit="Hz",
        nominal_dt=60.0,
        nominal_fs=1.0 / 60.0,
        is_regular_sampling=True,
        has_valid_nyquist=True,
        supports_time_hz_filters=True,
        supports_fft=True,
        supports_stft=True,
        supports_derivative_dt=True,
        supports_derivative_dv=False,
        supports_classification=True,
        supports_regression=True,
        supports_target_detection=True,
        supports_drift_compensation=False,
        restricted_mode=False,
    ),
    "pork": DatasetCapability(
        dataset_id="pork",
        order_index=2,
        display_name="02 Pork Adulteration",
        short_description="420 rekaman CSV (S000..S100 x 60 ulangan), 8 MQ + Suhu/RH, durasi 120 s (Ts=2.0 s, fs=0.5 Hz).",
        axis_type="time",
        axis_label="Time (s)",
        axis_unit="s",
        frequency_unit="Hz",
        nominal_dt=2.0,
        nominal_fs=0.5,
        is_regular_sampling=True,
        has_valid_nyquist=True,
        supports_time_hz_filters=True,
        supports_fft=True,
        supports_stft=True,
        supports_derivative_dt=True,
        supports_derivative_dv=False,
        supports_classification=True,
        supports_regression=False,
        supports_target_detection=True,
        supports_drift_compensation=False,
        restricted_mode=False,
        label_conflict_note=(
            "Konflik metadata S000..S100: Documents.pdf (IEEE DataPort) menafsirkan kode 0/10/25/50/75/90/100 "
            "sebagai gram daging sapi dalam 100 g campuran (kombinasi 1=100 g sapi, kombinasi 7=100 g babi), "
            "sedangkan modul SPS & artikel acuan menafsirkan S000..S100 sebagai persentase daging babi. "
            "Kode asli S000..S100 dipertahankan apa adanya."
        ),
    ),
    "nh3_h2": DatasetCapability(
        dataset_id="nh3_h2",
        order_index=3,
        display_name="03 NH3-H2 Mixture",
        short_description="35 blok x 1501 sampel, 10 kanal ternormalisasi, sumbu sample_index (tanpa Hz terverifikasi), regresi Gas A & Gas B.",
        axis_type="sample_index",
        axis_label="Sample Index",
        axis_unit="sample",
        frequency_unit="cycles/sample",
        nominal_dt=1.0,
        nominal_fs=1.0,
        is_regular_sampling=True,
        has_valid_nyquist=True,
        supports_time_hz_filters=False,
        supports_fft=True,
        supports_stft=True,
        supports_derivative_dt=False,
        supports_derivative_dv=False,
        supports_classification=True,
        supports_regression=True,
        supports_target_detection=True,
        supports_drift_compensation=False,
        restricted_mode=False,
        restriction_reason="Tidak ada timestamp atau laju cuplik Hz terverifikasi; filter IIR/FIR berbasis Hz dinonaktifkan, spektrum dalam cycles/sample.",
    ),
    "explosives": DatasetCapability(
        dataset_id="explosives",
        order_index=4,
        display_name="04 Mixed Explosives (Restricted DSP)",
        short_description="HDF5 420x7x300 (6 MOX + 1 suhu, fs=1 Hz). MODE AKADEMIK TERBATAS: hanya DSP gelombang generik.",
        axis_type="time",
        axis_label="Time (s)",
        axis_unit="s",
        frequency_unit="Hz",
        nominal_dt=1.0,
        nominal_fs=1.0,
        is_regular_sampling=True,
        has_valid_nyquist=True,
        supports_time_hz_filters=True,
        supports_fft=True,
        supports_stft=True,
        supports_derivative_dt=True,
        supports_derivative_dv=False,
        supports_classification=False,
        supports_regression=False,
        supports_target_detection=False,
        supports_drift_compensation=False,
        restricted_mode=True,
        restriction_reason=(
            "RESTRICTED ACADEMIC MODE = GENERIC WAVEFORM DSP ONLY. "
            "Klasifikasi, deteksi target, dan peringatan ancaman diblokir total di backend Python & UI."
        ),
    ),
    "polymer": DatasetCapability(
        dataset_id="polymer",
        order_index=5,
        display_name="05 Polymer Vapor IDA Arrays",
        short_description="8 larik IDA x 3800 sampel x 7 sensor resistansi (Ts=30 s). Tanpa label/konsentrasi di file XLSX.",
        axis_type="time",
        axis_label="Time (s)",
        axis_unit="s",
        frequency_unit="Hz",
        nominal_dt=30.0,
        nominal_fs=1.0 / 30.0,
        is_regular_sampling=True,
        has_valid_nyquist=True,
        supports_time_hz_filters=True,
        supports_fft=True,
        supports_stft=True,
        supports_derivative_dt=True,
        supports_derivative_dv=False,
        supports_classification=False,
        supports_regression=False,
        supports_target_detection=False,
        supports_drift_compensation=False,
        restricted_mode=False,
        restriction_reason="File XLSX sheet 'Raw Data' hanya memuat 8 larik x 3800 x 7 resistansi tanpa kolom label atau konsentrasi.",
    ),
    "staircase": DatasetCapability(
        dataset_id="staircase",
        order_index=6,
        display_name="06 Staircase Thermal Mod.",
        short_description="99 sampel x 30 MOS x 15 langkah tegangan pemanas (2.6..5.4 V, dV=0.2 V). Mendukung dR/dV & FFT cycles/V.",
        axis_type="heater_voltage",
        axis_label="Heater Voltage (V)",
        axis_unit="V",
        frequency_unit="cycles/V",
        nominal_dt=0.2,
        nominal_fs=5.0,
        is_regular_sampling=True,
        has_valid_nyquist=True,
        supports_time_hz_filters=False,
        supports_fft=True,
        supports_stft=False,
        supports_derivative_dt=False,
        supports_derivative_dv=True,
        supports_classification=True,
        supports_regression=False,
        supports_target_detection=True,
        supports_drift_compensation=False,
        restricted_mode=False,
        restriction_reason="Sumbu independen adalah tegangan heater (V), bukan waktu; filter berbasis Hz dan STFT waktu dinonaktifkan.",
    ),
    "calibration": DatasetCapability(
        dataset_id="calibration",
        order_index=7,
        display_name="07 Calibration Chemicals",
        short_description="419 rekaman TXT Batch 1 & 2, 39 kanal gas + 7 env, fs=1 Hz. Audit -5000, PCA, Silhouette, & Drift Compensation.",
        axis_type="time",
        axis_label="Time (s)",
        axis_unit="s",
        frequency_unit="Hz",
        nominal_dt=1.0,
        nominal_fs=1.0,
        is_regular_sampling=True,
        has_valid_nyquist=True,
        supports_time_hz_filters=True,
        supports_fft=True,
        supports_stft=True,
        supports_derivative_dt=True,
        supports_derivative_dv=False,
        supports_classification=True,
        supports_regression=False,
        supports_target_detection=True,
        supports_drift_compensation=True,
        restricted_mode=False,
    ),
    "fruit": DatasetCapability(
        dataset_id="fruit",
        order_index=8,
        display_name="08 Fruits & Vegetables",
        short_description="10 komoditas, MOS (MQ4, MQ135, TGS2602) + AS7263 NIR asinkron/multi-rate. Gabung fitur via sample_id + label.",
        axis_type="timestamp_async",
        axis_label="Elapsed Time (s, async)",
        axis_unit="s",
        frequency_unit="blocked",
        nominal_dt=None,
        nominal_fs=None,
        is_regular_sampling=False,
        has_valid_nyquist=False,
        supports_time_hz_filters=False,
        supports_fft=False,
        supports_stft=False,
        supports_derivative_dt=False,
        supports_derivative_dv=False,
        supports_classification=True,
        supports_regression=False,
        supports_target_detection=True,
        supports_drift_compensation=False,
        restricted_mode=False,
        restriction_reason=(
            "Aliran sensor asinkron/multi-rate dengan jeda besar antar sesi; "
            "FFT global, STFT global, filter Hz, dan interpolasi timeline mentah diblokir."
        ),
        feature_alignment_mode="async_sample_id_label",
    ),
}

DATASET_ORDER: tuple[str, ...] = tuple(
    k for k, _ in sorted(CAPABILITY_MATRIX.items(), key=lambda kv: kv[1].order_index)
)


def get_capability(dataset_id: str) -> DatasetCapability:
    """Return DatasetCapability for dataset_id or raise KeyError."""
    if dataset_id not in CAPABILITY_MATRIX:
        raise KeyError(f"Unknown dataset_id '{dataset_id}'. Valid keys: {list(DATASET_ORDER)}")
    return CAPABILITY_MATRIX[dataset_id]


def guard_capability(dataset_id: str, action: str) -> DatasetCapability:
    """Enforce scientific & academic capability guards for a requested operation."""
    cap = get_capability(dataset_id)
    checks: dict[str, tuple[bool, str]] = {
        "hz_filter": (
            cap.supports_time_hz_filters,
            f"Filter berbasis Hz diblokir untuk dataset '{dataset_id}' ({cap.restriction_reason or cap.axis_type}).",
        ),
        "fft": (
            cap.supports_fft,
            f"FFT global diblokir untuk dataset '{dataset_id}' ({cap.restriction_reason or cap.axis_type}).",
        ),
        "psd": (
            cap.supports_fft,
            f"Welch PSD global diblokir untuk dataset '{dataset_id}' ({cap.restriction_reason or cap.axis_type}).",
        ),
        "stft": (
            cap.supports_stft,
            f"STFT diblokir untuk dataset '{dataset_id}' ({cap.restriction_reason or cap.axis_type}).",
        ),
        "classification": (
            cap.supports_classification,
            f"Klasifikasi diblokir untuk dataset '{dataset_id}' ({cap.restriction_reason or 'tidak tersedia'}).",
        ),
        "regression": (
            cap.supports_regression,
            f"Regresi diblokir untuk dataset '{dataset_id}' ({cap.restriction_reason or 'tidak ada target kontinu'}).",
        ),
        "target_detection": (
            cap.supports_target_detection,
            f"Deteksi target/ancaman diblokir untuk dataset '{dataset_id}' ({cap.restriction_reason or 'restricted'}).",
        ),
        "drift_compensation": (
            cap.supports_drift_compensation,
            f"Cross-batch drift compensation hanya berlaku untuk dataset 'calibration', bukan '{dataset_id}'.",
        ),
        "raw_timeline_interpolation": (
            cap.feature_alignment_mode != "async_sample_id_label",
            f"Interpolasi timeline mentah antar sensor diblokir untuk dataset '{dataset_id}'; gabungkan fitur via sample_id + label.",
        ),
    }
    if action in checks:
        allowed, message = checks[action]
        if not allowed:
            raise CapabilityBlockedError(message)
    return cap
