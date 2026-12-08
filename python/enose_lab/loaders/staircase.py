"""Loader for Dataset 06: Staircase Thermal Modulation (99 samples x 30 MOS x 15 V steps)."""

from __future__ import annotations

import numpy as np
import openpyxl

from ..capabilities import get_capability
from ..config import LabConfig
from ..models import ChannelInfo, PhaseSegment, RecordingV2
from .common import audit_recording, build_axis_info


def load_staircase(cfg: LabConfig, max_recordings: int | None = None) -> list[RecordingV2]:
    """Load data.xlsx (99x450) and label.xlsx (99x1) as heater-voltage-axis recordings."""
    cap = get_capability("staircase")
    ds_dir = cfg.dataset_dirs["staircase"]
    data_path = ds_dir / "data.xlsx"
    label_path = ds_dir / "label.xlsx"
    if not data_path.exists() or not label_path.exists():
        raise FileNotFoundError(f"Expected data.xlsx and label.xlsx in {ds_dir}")

    wb_d = openpyxl.load_workbook(data_path, read_only=True, data_only=True)
    wb_l = openpyxl.load_workbook(label_path, read_only=True, data_only=True)
    try:
        ws_d = wb_d[wb_d.sheetnames[0]]
        ws_l = wb_l[wb_l.sheetnames[0]]
        data_rows = [
            [float(v) if v is not None else np.nan for v in r]
            for r in ws_d.iter_rows(values_only=True)
            if r is not None and any(v is not None for v in r)
        ]
        labels = [
            int(r[0]) for r in ws_l.iter_rows(values_only=True)
            if r is not None and r[0] is not None
        ]
    finally:
        wb_d.close()
        wb_l.close()

    n_samples = min(len(data_rows), len(labels))
    if max_recordings is not None:
        n_samples = min(n_samples, max_recordings)

    # 15 voltage steps: 2.6 V to 5.4 V in 0.2 V increments
    voltages = np.round(2.6 + np.arange(15, dtype=np.float64) * 0.2, 4)
    gas_channels = [
        ChannelInfo(name=f"MOS_{s + 1:02d}", kind="gas", unit="response_unit", sensor_type="MOS-Thermal", index=s)
        for s in range(30)
    ]

    rel_src = str(data_path.relative_to(cfg.datasheets_root))
    recordings: list[RecordingV2] = []
    for idx in range(n_samples):
        flat = np.asarray(data_rows[idx], dtype=np.float64)
        # 30 sensors x 15 voltage steps -> transpose to (15 voltage steps, 30 sensors)
        gas_mat = flat[:450].reshape(30, 15).T
        lbl_int = labels[idx]
        lbl_str = f"Odor_{lbl_int:02d}"

        axis = build_axis_info(
            axis_type=cap.axis_type,
            unit=cap.axis_unit,
            values=voltages,
            nominal_dt=cap.nominal_dt,
            nominal_fs=cap.nominal_fs,
            dt_jitter_rel_tolerance=cfg.dt_jitter_rel_tolerance,
        )
        phases = [PhaseSegment(name="full_session", start_idx=0, end_idx=15)]
        audit = audit_recording(
            axis,
            gas_mat,
            gas_channels,
            None,
            [],
            cfg,
            notes=["Sumbu adalah tegangan pemanas (2.6..5.4 V, dV=0.2 V), bukan waktu."],
        )

        recordings.append(
            RecordingV2(
                recording_id=f"staircase_{idx:03d}_{lbl_str}",
                dataset_id="staircase",
                source_file=f"{rel_src}#row_{idx + 1}",
                axis=axis,
                gas_data=gas_mat,
                gas_channels=gas_channels,
                env_data=None,
                env_channels=[],
                label=lbl_str,
                label_code=str(lbl_int),
                targets={"odor_class": lbl_int, "sample_row": idx},
                group_id=f"sample_{idx:03d}",
                phases=phases,
                provenance={
                    "loader": "load_staircase",
                    "axis": "heater_voltage_V",
                    "dv_V": 0.2,
                    "voltage_range_V": [2.6, 5.4],
                },
                audit=audit,
            )
        )

    return recordings
