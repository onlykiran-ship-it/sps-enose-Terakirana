"""Unified data models for E-NOSE SIGNAL LAB V2.0 (RecordingV2 and Audit structures)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import numpy as np


@dataclass(frozen=True)
class ChannelInfo:
    """Metadata describing a single measurement channel."""

    name: str
    kind: str  # "gas" | "environment"
    unit: str
    sensor_type: str
    index: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AxisInfo:
    """Independent axis metadata & verified sampling regularity."""

    axis_type: str  # "time" | "sample_index" | "heater_voltage" | "timestamp_async"
    unit: str
    values: np.ndarray
    nominal_dt: float | None
    nominal_fs: float | None
    observed_dt_median: float | None
    observed_dt_min: float | None
    observed_dt_max: float | None
    is_regular: bool
    has_valid_nyquist: bool

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "axis_type": self.axis_type,
            "unit": self.unit,
            "n_points": int(len(self.values)),
            "start": float(self.values[0]) if len(self.values) else None,
            "end": float(self.values[-1]) if len(self.values) else None,
            "nominal_dt": self.nominal_dt,
            "nominal_fs": self.nominal_fs,
            "observed_dt_median": self.observed_dt_median,
            "observed_dt_min": self.observed_dt_min,
            "observed_dt_max": self.observed_dt_max,
            "is_regular": self.is_regular,
            "has_valid_nyquist": self.has_valid_nyquist,
        }


@dataclass(frozen=True)
class PhaseSegment:
    """Experimental phase interval in sample indices [start_idx, end_idx)."""

    name: str  # "preparation" | "baseline" | "exposure" | "recovery" | "full_session"
    start_idx: int
    end_idx: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChannelQualityMetrics:
    """Detailed per-channel data quality audit."""

    channel_name: str
    kind: str
    n_samples: int
    n_nan: int
    n_inf: int
    n_error_code: int
    error_codes_found: list[float]
    n_invalid_total: int
    invalid_fraction: float
    max_consecutive_invalid: int
    status: str  # "valid" | "short_dropout" | "retained_with_warning" | "excluded"
    n_spikes: int
    is_quasi_constant: bool
    std_valid: float
    repeat_pair_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QualityAudit:
    """Recording-level audit summary preserving raw provenance."""

    n_samples: int
    n_gas_channels: int
    n_env_channels: int
    n_invalid_total: int
    n_nan_total: int
    n_inf_total: int
    n_error_code_total: int
    n_spikes_total: int
    quasi_constant_channels: list[str]
    excluded_channels: list[str]
    warning_channels: list[str]
    dt_regular: bool
    dt_median: float | None
    dt_min: float | None
    dt_max: float | None
    sample_and_hold_pct: float
    channel_audits: list[ChannelQualityMetrics] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_gas_channels": self.n_gas_channels,
            "n_env_channels": self.n_env_channels,
            "n_invalid_total": self.n_invalid_total,
            "n_nan_total": self.n_nan_total,
            "n_inf_total": self.n_inf_total,
            "n_error_code_total": self.n_error_code_total,
            "n_spikes_total": self.n_spikes_total,
            "quasi_constant_channels": list(self.quasi_constant_channels),
            "excluded_channels": list(self.excluded_channels),
            "warning_channels": list(self.warning_channels),
            "dt_regular": self.dt_regular,
            "dt_median": self.dt_median,
            "dt_min": self.dt_min,
            "dt_max": self.dt_max,
            "sample_and_hold_pct": self.sample_and_hold_pct,
            "channel_audits": [c.to_dict() for c in self.channel_audits],
            "notes": list(self.notes),
        }


@dataclass
class RecordingV2:
    """Unified multi-dataset recording representation. Raw arrays are immutable by convention."""

    recording_id: str
    dataset_id: str
    source_file: str
    axis: AxisInfo
    gas_data: np.ndarray  # shape (N, C_gas), float64
    gas_channels: list[ChannelInfo]
    env_data: np.ndarray | None  # shape (N, C_env), float64 or None
    env_channels: list[ChannelInfo]
    label: str | None
    label_code: str | None
    targets: dict[str, Any]
    group_id: str
    phases: list[PhaseSegment]
    provenance: dict[str, Any]
    audit: QualityAudit

    def __post_init__(self) -> None:
        self.gas_data = np.asarray(self.gas_data, dtype=np.float64)
        self.gas_data.setflags(write=False)
        if self.env_data is not None:
            self.env_data = np.asarray(self.env_data, dtype=np.float64)
            self.env_data.setflags(write=False)
        self.axis.values = np.asarray(self.axis.values, dtype=np.float64)
        self.axis.values.setflags(write=False)

    @property
    def n_samples(self) -> int:
        return int(self.gas_data.shape[0])

    @property
    def all_channel_names(self) -> list[str]:
        return [c.name for c in self.gas_channels] + [c.name for c in self.env_channels]

    def get_channel_copy(self, channel_name: str) -> tuple[np.ndarray, ChannelInfo]:
        """Return a writable copy of the requested raw channel and its metadata."""
        for idx, ch in enumerate(self.gas_channels):
            if ch.name == channel_name:
                return self.gas_data[:, idx].copy(), ch
        if self.env_data is not None:
            for idx, ch in enumerate(self.env_channels):
                if ch.name == channel_name:
                    return self.env_data[:, idx].copy(), ch
        raise KeyError(f"Channel '{channel_name}' not found in recording '{self.recording_id}'.")

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "recording_id": self.recording_id,
            "dataset_id": self.dataset_id,
            "source_file": self.source_file,
            "n_samples": self.n_samples,
            "axis": self.axis.to_summary_dict(),
            "gas_channels": [c.to_dict() for c in self.gas_channels],
            "env_channels": [c.to_dict() for c in self.env_channels],
            "label": self.label,
            "label_code": self.label_code,
            "group_id": self.group_id,
            "phases": [p.to_dict() for p in self.phases],
            "provenance": self.provenance,
            "audit": self.audit.to_dict(),
        }
