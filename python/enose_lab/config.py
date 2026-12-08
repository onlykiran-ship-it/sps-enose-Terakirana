"""Configuration loader for E-NOSE SIGNAL LAB V2.0."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.toml"


@dataclass(frozen=True)
class LabConfig:
    """Resolved project paths, dataset directory mappings, and quality thresholds."""

    app_name: str
    version: str
    institution: str
    course: str
    lecturer: str
    project_root: Path
    datasheets_root: Path
    exports_root: Path
    ignore_patterns: tuple[str, ...]
    dataset_dirs: dict[str, Path]
    quasi_constant_std_threshold: float
    dropout_max_consecutive: int
    saturation_error_codes: tuple[float, ...]
    spike_zscore_threshold: float
    dt_jitter_rel_tolerance: float
    raw: dict[str, Any]


def load_config(config_path: str | Path | None = None) -> LabConfig:
    """Load and resolve configuration from config.toml."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("rb") as f:
        raw = tomllib.load(f)

    app_cfg = raw.get("app", {})
    paths_cfg = raw.get("paths", {})
    ds_cfg = raw.get("datasets", {})
    q_cfg = raw.get("quality", {})

    project_root = Path(paths_cfg.get("project_root", path.parent))
    datasheets_root = Path(paths_cfg.get("datasheets_root", project_root / "Datasheets"))
    exports_root = Path(paths_cfg.get("exports_root", project_root / "exports"))

    dataset_dirs = {
        key: datasheets_root / rel
        for key, rel in ds_cfg.get("directories", {}).items()
    }

    return LabConfig(
        app_name=str(app_cfg.get("name", "E-NOSE SIGNAL LAB V2.0")),
        version=str(app_cfg.get("version", "2.0.0")),
        institution=str(app_cfg.get("institution", "")),
        course=str(app_cfg.get("course", "")),
        lecturer=str(app_cfg.get("lecturer", "")),
        project_root=project_root,
        datasheets_root=datasheets_root,
        exports_root=exports_root,
        ignore_patterns=tuple(ds_cfg.get("ignore_patterns", ["__MACOSX", "._*", ".DS_Store"])),
        dataset_dirs=dataset_dirs,
        quasi_constant_std_threshold=float(q_cfg.get("quasi_constant_std_threshold", 1e-9)),
        dropout_max_consecutive=int(q_cfg.get("dropout_max_consecutive", 5)),
        saturation_error_codes=tuple(float(v) for v in q_cfg.get("saturation_error_codes", [-5000.0])),
        spike_zscore_threshold=float(q_cfg.get("spike_zscore_threshold", 6.0)),
        dt_jitter_rel_tolerance=float(q_cfg.get("dt_jitter_rel_tolerance", 0.05)),
        raw=raw,
    )
