"""Loader for Dataset 07: Calibration Chemicals (Batch 1 jiaozhun & Batch 2 jiaozhdf)."""

from __future__ import annotations

import re
import numpy as np
import pandas as pd

from ..capabilities import get_capability
from ..config import LabConfig
from ..models import ChannelInfo, PhaseSegment, RecordingV2
from .common import audit_recording, build_axis_info, discover_files

_CAL_NAME_RE = re.compile(r"^(\d{8})-([a-zA-Z0-9_]+)-(\d+)ppm-(\d+)$")


def load_calibration(cfg: LabConfig, max_recordings: int | None = None) -> list[RecordingV2]:
    """Load Calibration Chemicals TXT files from Batch 1 (jiaozhun) and Batch 2 (jiaozhdf)."""
    cap = get_capability("calibration")
    ds_dir = cfg.dataset_dirs["calibration"]
    dataset_root = ds_dir / "data" / "dataset"
    if not dataset_root.exists():
        dataset_root = ds_dir

    batch_dirs = [
        ("batch_1", dataset_root / "jiaozhun"),
        ("batch_2", dataset_root / "jiaozhdf"),
    ]
    file_entries: list[tuple[str, str, object]] = []
    for batch_name, bdir in batch_dirs:
        if not bdir.exists():
            continue
        for fpath in discover_files(bdir, suffixes=(".txt",), ignore_patterns=cfg.ignore_patterns, recursive=False):
            file_entries.append((batch_name, bdir.name, fpath))

    if not file_entries:
        raise FileNotFoundError(f"No calibration .txt files found under {dataset_root}")

    if max_recordings is not None:
        file_entries = file_entries[:max_recordings]

    env_channels = [
        ChannelInfo(name=f"Env_{i + 1:02d}", kind="environment", unit="env_unit", sensor_type="Environment", index=i)
        for i in range(7)
    ]
    gas_channels = [
        ChannelInfo(name=f"Gas_{i + 1:02d}", kind="gas", unit="sensor_response", sensor_type="MOX-39", index=i)
        for i in range(39)
    ]

    recordings: list[RecordingV2] = []
    for batch_name, subdir_name, fpath in file_entries:
        df = pd.read_csv(fpath, header=None, sep=r"\s+", engine="c")
        numeric_block = df.iloc[:, 5:51].to_numpy(dtype=np.float64)
        env_mat = numeric_block[:, 0:7]
        gas_mat = numeric_block[:, 7:46]

        n = gas_mat.shape[0]
        time_s = np.arange(n, dtype=np.float64) * float(cap.nominal_dt or 1.0)
        axis = build_axis_info(
            axis_type=cap.axis_type,
            unit=cap.axis_unit,
            values=time_s,
            nominal_dt=cap.nominal_dt,
            nominal_fs=cap.nominal_fs,
            dt_jitter_rel_tolerance=cfg.dt_jitter_rel_tolerance,
        )

        # Phases from acquisition protocol (Class_test.py: [2, 1, 6, 0, 15] * 60 s)
        phases = [
            PhaseSegment(name="preparation", start_idx=0, end_idx=min(120, n)),
            PhaseSegment(name="baseline", start_idx=min(120, n), end_idx=min(180, n)),
            PhaseSegment(name="exposure", start_idx=min(180, n), end_idx=min(540, n)),
            PhaseSegment(name="recovery", start_idx=min(540, n), end_idx=n),
        ]

        stem = fpath.stem
        m = _CAL_NAME_RE.match(stem)
        if m:
            acq_date, chemical, conc_ppm_str, rep_str = m.groups()
            conc_ppm = int(conc_ppm_str)
            rep = int(rep_str)
        else:
            parts = stem.split("-")
            acq_date = parts[0] if len(parts) > 0 else "unknown"
            chemical = parts[1] if len(parts) > 1 else stem
            conc_ppm = 0
            rep = 0

        audit = audit_recording(axis, gas_mat, gas_channels, env_mat, env_channels, cfg)
        rec_id = f"cal_{batch_name}_{stem}"
        recordings.append(
            RecordingV2(
                recording_id=rec_id,
                dataset_id="calibration",
                source_file=str(fpath.relative_to(cfg.datasheets_root)),
                axis=axis,
                gas_data=gas_mat,
                gas_channels=gas_channels,
                env_data=env_mat,
                env_channels=env_channels,
                label=chemical,
                label_code=f"{chemical}_{conc_ppm}ppm",
                targets={
                    "chemical": chemical,
                    "concentration_ppm": conc_ppm,
                    "replicate": rep,
                    "batch": batch_name,
                    "batch_folder": subdir_name,
                    "acq_date": acq_date,
                },
                group_id=f"{batch_name}_{chemical}_{conc_ppm}ppm_rep{rep}",
                phases=phases,
                provenance={
                    "loader": "load_calibration",
                    "batch": batch_name,
                    "batch_folder": subdir_name,
                    "device_id": str(df.iloc[0, 4]) if df.shape[1] > 4 else "P13",
                    "fs_hz": 1.0,
                },
                audit=audit,
            )
        )

    return recordings
