"""Loader for Dataset 05: Polymer Vapor IDA Arrays (8 arrays x 3800 x 7 resistance)."""

from __future__ import annotations

import numpy as np
import openpyxl

from ..capabilities import get_capability
from ..config import LabConfig
from ..models import ChannelInfo, PhaseSegment, RecordingV2
from .common import audit_recording, build_axis_info, discover_files


def load_polymer(cfg: LabConfig, max_recordings: int | None = None) -> list[RecordingV2]:
    """Load the 8 IDA sensor arrays (each 3800 x 7) from sheet 'Raw Data'."""
    cap = get_capability("polymer")
    ds_dir = cfg.dataset_dirs["polymer"]
    xlsx_files = discover_files(ds_dir, suffixes=(".xlsx",), ignore_patterns=cfg.ignore_patterns)
    if not xlsx_files:
        raise FileNotFoundError(f"No .xlsx file found in {ds_dir}")
    xlsx_path = xlsx_files[0]
    rel_src = str(xlsx_path.relative_to(cfg.datasheets_root))

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        sheet_name = "Raw Data" if "Raw Data" in wb.sheetnames else wb.sheetnames[0]
        ws = wb[sheet_name]
        rows_iter = ws.iter_rows(values_only=True)
        row_arrays = list(next(rows_iter))
        row_sensors = list(next(rows_iter))

        data_rows: list[list[float]] = []
        for row in rows_iter:
            if row is None or all(v is None for v in row):
                continue
            data_rows.append([float(v) if v is not None else np.nan for v in row[:56]])
    finally:
        wb.close()

    full_mat = np.asarray(data_rows, dtype=np.float64)
    n_samples = full_mat.shape[0]
    time_s = np.arange(n_samples, dtype=np.float64) * float(cap.nominal_dt or 30.0)

    n_arrays = full_mat.shape[1] // 7
    if max_recordings is not None:
        n_arrays = min(n_arrays, max_recordings)

    recordings: list[RecordingV2] = []
    for arr_idx in range(n_arrays):
        col_start = arr_idx * 7
        col_end = col_start + 7
        ida_raw_name = row_arrays[col_start] if col_start < len(row_arrays) and row_arrays[col_start] else f"IDA #{arr_idx + 1}"
        ida_name = str(ida_raw_name).strip()
        sensor_labels = [
            str(row_sensors[c]).strip() if c < len(row_sensors) and row_sensors[c] else f"Sensor {c - col_start + 1}"
            for c in range(col_start, col_end)
        ]

        gas_mat = full_mat[:, col_start:col_end]
        gas_channels = [
            ChannelInfo(name=sname, kind="gas", unit="Ohm", sensor_type="Polymer-Composite", index=i)
            for i, sname in enumerate(sensor_labels)
        ]
        axis = build_axis_info(
            axis_type=cap.axis_type,
            unit=cap.axis_unit,
            values=time_s,
            nominal_dt=cap.nominal_dt,
            nominal_fs=cap.nominal_fs,
            dt_jitter_rel_tolerance=cfg.dt_jitter_rel_tolerance,
        )
        phases = [PhaseSegment(name="full_session", start_idx=0, end_idx=n_samples)]
        audit = audit_recording(
            axis,
            gas_mat,
            gas_channels,
            None,
            [],
            cfg,
            notes=["Tidak ada kolom label/konsentrasi di sheet 'Raw Data'; klasifikasi/regresi dinonaktifkan."],
        )

        rec_id = f"polymer_IDA_{arr_idx + 1}"
        recordings.append(
            RecordingV2(
                recording_id=rec_id,
                dataset_id="polymer",
                source_file=f"{rel_src}::{sheet_name}::{ida_name}",
                axis=axis,
                gas_data=gas_mat,
                gas_channels=gas_channels,
                env_data=None,
                env_channels=[],
                label=None,
                label_code=None,
                targets={},
                group_id=f"IDA_{arr_idx + 1}",
                phases=phases,
                provenance={
                    "loader": "load_polymer",
                    "ida_array": ida_name,
                    "sheet": sheet_name,
                    "ts_s": 30.0,
                    "has_labels_in_file": False,
                },
                audit=audit,
            )
        )

    return recordings
