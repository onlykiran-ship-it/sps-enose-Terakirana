"""Unified dynamic registry for all 8 E-Nose dataset loaders."""

from __future__ import annotations

from typing import Callable

from ..capabilities import DATASET_ORDER, DatasetCapability, get_capability
from ..config import LabConfig, load_config
from ..models import RecordingV2
from .beef import load_beef
from .calibration import load_calibration
from .explosives import load_explosives
from .fruit import load_fruit
from .nh3_h2 import load_nh3_h2
from .polymer import load_polymer
from .pork import load_pork
from .staircase import load_staircase

LoaderFunc = Callable[[LabConfig, int | None], list[RecordingV2]]

LOADER_REGISTRY: dict[str, LoaderFunc] = {
    "beef": load_beef,
    "pork": load_pork,
    "nh3_h2": load_nh3_h2,
    "explosives": load_explosives,
    "polymer": load_polymer,
    "staircase": load_staircase,
    "calibration": load_calibration,
    "fruit": load_fruit,
}


def list_datasets() -> list[DatasetCapability]:
    """Return ordered DatasetCapability objects for datasets 01..08."""
    return [get_capability(ds_id) for ds_id in DATASET_ORDER]


def load_dataset(
    dataset_id: str,
    cfg: LabConfig | None = None,
    max_recordings: int | None = None,
) -> list[RecordingV2]:
    """Load recordings for one dataset by dataset_id."""
    if dataset_id not in LOADER_REGISTRY:
        raise KeyError(f"Unknown dataset_id '{dataset_id}'. Available: {list(LOADER_REGISTRY.keys())}")
    resolved_cfg = cfg if cfg is not None else load_config()
    return LOADER_REGISTRY[dataset_id](resolved_cfg, max_recordings=max_recordings)


__all__ = [
    "LOADER_REGISTRY",
    "list_datasets",
    "load_dataset",
    "load_beef",
    "load_pork",
    "load_nh3_h2",
    "load_explosives",
    "load_polymer",
    "load_staircase",
    "load_calibration",
    "load_fruit",
]
