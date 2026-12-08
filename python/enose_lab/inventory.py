"""Dataset inventory & quality audit across all 8 E-Nose datasets (Milestone 1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np

from .capabilities import DATASET_ORDER, get_capability
from .config import LabConfig, load_config
from .loaders import load_dataset
from .models import RecordingV2


@dataclass
class DatasetInventoryEntry:
    """Aggregated quality, sampling, and capability audit for one dataset."""

    dataset_id: str
    order_index: int
    display_name: str
    n_recordings: int
    median_n_samples: float
    min_n_samples: int
    max_n_samples: int
    n_gas_channels: int
    n_env_channels: int
    axis_type: str
    axis_unit: str
    frequency_unit: str
    nominal_fs: float | None
    all_dt_regular: bool
    total_invalid_points: int
    total_nan: int
    total_inf: int
    total_error_codes: int
    total_spikes: int
    recordings_with_invalid: int
    recordings_with_warnings: int
    recordings_with_excluded: int
    quasi_constant_channels: list[str]
    avg_sample_and_hold_pct: float
    labels_summary: list[str]
    capability: dict[str, Any]
    sample_recording_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_dataset_recordings(dataset_id: str, recordings: list[RecordingV2]) -> DatasetInventoryEntry:
    """Aggregate audit metrics over all loaded RecordingV2 instances of one dataset."""
    cap = get_capability(dataset_id)
    if not recordings:
        raise ValueError(f"No recordings loaded for dataset '{dataset_id}'.")

    lengths = [r.n_samples for r in recordings]
    quasi_set: set[str] = set()
    labels_set: set[str] = set()
    total_inv = 0
    total_nan = 0
    total_inf = 0
    total_err = 0
    total_spikes = 0
    rec_with_inv = 0
    rec_with_warn = 0
    rec_with_excl = 0
    hold_pcts: list[float] = []
    all_reg = True

    for r in recordings:
        a = r.audit
        total_inv += a.n_invalid_total
        total_nan += a.n_nan_total
        total_inf += a.n_inf_total
        total_err += a.n_error_code_total
        total_spikes += a.n_spikes_total
        if a.n_invalid_total > 0:
            rec_with_inv += 1
        if a.warning_channels:
            rec_with_warn += 1
        if a.excluded_channels:
            rec_with_excl += 1
        quasi_set.update(a.quasi_constant_channels)
        hold_pcts.append(a.sample_and_hold_pct)
        all_reg = all_reg and a.dt_regular
        if r.label is not None:
            labels_set.add(str(r.label))

    return DatasetInventoryEntry(
        dataset_id=dataset_id,
        order_index=cap.order_index,
        display_name=cap.display_name,
        n_recordings=len(recordings),
        median_n_samples=float(np.median(lengths)),
        min_n_samples=int(min(lengths)),
        max_n_samples=int(max(lengths)),
        n_gas_channels=len(recordings[0].gas_channels),
        n_env_channels=len(recordings[0].env_channels),
        axis_type=cap.axis_type,
        axis_unit=cap.axis_unit,
        frequency_unit=cap.frequency_unit,
        nominal_fs=cap.nominal_fs,
        all_dt_regular=all_reg,
        total_invalid_points=total_inv,
        total_nan=total_nan,
        total_inf=total_inf,
        total_error_codes=total_err,
        total_spikes=total_spikes,
        recordings_with_invalid=rec_with_inv,
        recordings_with_warnings=rec_with_warn,
        recordings_with_excluded=rec_with_excl,
        quasi_constant_channels=sorted(quasi_set),
        avg_sample_and_hold_pct=float(np.mean(hold_pcts)) if hold_pcts else 0.0,
        labels_summary=sorted(labels_set)[:20],
        capability=cap.to_dict(),
        sample_recording_ids=[r.recording_id for r in recordings[:5]],
    )


def dataset_inventory(
    cfg: LabConfig | None = None,
    dataset_ids: list[str] | tuple[str, ...] | None = None,
    max_recordings_per_dataset: int | None = None,
    save_json_path: Path | None = None,
) -> dict[str, Any]:
    """Run full non-destructive raw ingestion & quality audit across all 8 datasets."""
    resolved_cfg = cfg if cfg is not None else load_config()
    targets = list(dataset_ids) if dataset_ids is not None else list(DATASET_ORDER)

    entries: list[DatasetInventoryEntry] = []
    for ds_id in targets:
        recs = load_dataset(ds_id, cfg=resolved_cfg, max_recordings=max_recordings_per_dataset)
        entries.append(summarize_dataset_recordings(ds_id, recs))

    report = {
        "app_name": resolved_cfg.app_name,
        "version": resolved_cfg.version,
        "n_datasets": len(entries),
        "total_recordings": sum(e.n_recordings for e in entries),
        "datasets": [e.to_dict() for e in entries],
    }

    if save_json_path is not None:
        save_json_path.parent.mkdir(parents=True, exist_ok=True)
        save_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
