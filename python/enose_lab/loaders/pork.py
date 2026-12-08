"""Loader for Dataset 02: Pork Adulteration (Data_Pork_Adulteration/*.csv)."""

from __future__ import annotations

import re
import numpy as np
import pandas as pd

from ..capabilities import get_capability
from ..config import LabConfig
from ..models import ChannelInfo, PhaseSegment, RecordingV2
from .common import audit_recording, build_axis_info, discover_files

PORK_GAS_NAMES = ("MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138")
PORK_ENV_NAMES = ("Temperature", "Humidity")
_FILENAME_RE = re.compile(r"^(S\d{3})_(\d+)$", re.IGNORECASE)


def load_pork(cfg: LabConfig, max_recordings: int | None = None) -> list[RecordingV2]:
    """Load Pork Adulteration CSV recordings while preserving original codes S000..S100."""
    cap = get_capability("pork")
    ds_dir = cfg.dataset_dirs["pork"]
    data_dir = ds_dir / "Data_Pork_Adulteration"
    search_root = data_dir if data_dir.exists() else ds_dir

    csv_files = discover_files(search_root, suffixes=(".csv",), ignore_patterns=cfg.ignore_patterns)
    if not csv_files:
        raise FileNotFoundError(f"No .csv files found in {search_root}")
    if max_recordings is not None:
        csv_files = csv_files[:max_recordings]

    gas_channels = [
        ChannelInfo(name=name, kind="gas", unit="ADC_count", sensor_type="MOS", index=i)
        for i, name in enumerate(PORK_GAS_NAMES)
    ]
    env_channels = [
        ChannelInfo(name="Temperature", kind="environment", unit="C", sensor_type="Temp", index=0),
        ChannelInfo(name="Humidity", kind="environment", unit="%RH", sensor_type="RH", index=1),
    ]

    recordings: list[RecordingV2] = []
    for fpath in csv_files:
        stem = fpath.stem
        m = _FILENAME_RE.match(stem)
        if m:
            code = m.group(1).upper()
            rep = int(m.group(2))
        else:
            code = stem.split("_")[0].upper()
            rep = 0

        df = pd.read_csv(fpath, header=None)
        arr = df.to_numpy(dtype=np.float64)
        gas_mat = arr[:, :8]
        env_mat = arr[:, 8:10] if arr.shape[1] >= 10 else None
        active_env_channels = env_channels if env_mat is not None else []

        n = gas_mat.shape[0]
        time_s = np.arange(n, dtype=np.float64) * float(cap.nominal_dt or 2.0)
        axis = build_axis_info(
            axis_type=cap.axis_type,
            unit=cap.axis_unit,
            values=time_s,
            nominal_dt=cap.nominal_dt,
            nominal_fs=cap.nominal_fs,
            dt_jitter_rel_tolerance=cfg.dt_jitter_rel_tolerance,
        )

        # 60 samples (120 s at 2 s/sample): exposure cycle
        phases = [PhaseSegment(name="exposure", start_idx=0, end_idx=n)]
        audit = audit_recording(axis, gas_mat, gas_channels, env_mat, active_env_channels, cfg)

        recordings.append(
            RecordingV2(
                recording_id=f"pork_{stem}",
                dataset_id="pork",
                source_file=str(fpath.relative_to(cfg.datasheets_root)),
                axis=axis,
                gas_data=gas_mat,
                gas_channels=gas_channels,
                env_data=env_mat,
                env_channels=active_env_channels,
                label=code,
                label_code=code,
                targets={
                    "composition_code": code,
                    "numeric_code_pct": int(code[1:]) if code[1:].isdigit() else None,
                    "replicate": rep,
                },
                group_id=f"{code}_rep{rep}",
                phases=phases,
                provenance={
                    "loader": "load_pork",
                    "original_code": code,
                    "replicate": rep,
                    "duration_s": 120.0,
                    "fs_hz": cap.nominal_fs,
                    "label_conflict_note": cap.label_conflict_note,
                },
                audit=audit,
            )
        )

    return recordings
