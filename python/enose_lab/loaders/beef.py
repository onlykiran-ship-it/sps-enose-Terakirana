"""Loader for Dataset 01: Beef Cuts Spoilage (e-nose_dataset_12_beef_cuts.xlsx)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import openpyxl

from ..capabilities import get_capability
from ..config import LabConfig
from ..models import ChannelInfo, PhaseSegment, RecordingV2
from .common import audit_recording, build_axis_info, discover_files


def _tvc_to_quality_label(tvc: float) -> int:
    if tvc < 3.0:
        return 1
    if tvc < 4.0:
        return 2
    if tvc < 5.0:
        return 3
    return 4


def load_beef(cfg: LabConfig, max_recordings: int | None = None) -> list[RecordingV2]:
    """Load all 12 sheets from the Beef Cuts Spoilage Excel workbook."""
    cap = get_capability("beef")
    ds_dir = cfg.dataset_dirs["beef"]
    xlsx_files = discover_files(ds_dir, suffixes=(".xlsx",), ignore_patterns=cfg.ignore_patterns)
    if not xlsx_files:
        raise FileNotFoundError(f"No .xlsx file found in {ds_dir}")
    xlsx_path = xlsx_files[0]
    rel_src = str(xlsx_path.relative_to(cfg.datasheets_root))

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    recordings: list[RecordingV2] = []
    try:
        sheet_names = wb.sheetnames
        if max_recordings is not None:
            sheet_names = sheet_names[:max_recordings]
        for sheet_name in sheet_names:
            ws = wb[sheet_name]
            rows_iter = ws.iter_rows(values_only=True)
            header = [str(h).strip() if h is not None else "" for h in next(rows_iter)]
            col_idx = {name: i for i, name in enumerate(header)}

            gas_names = [h for h in header if h.startswith("MQ")]
            minutes: list[float] = []
            tvc_vals: list[float] = []
            quality_labels: list[int] = []
            gas_rows: list[list[float]] = []

            for row in rows_iter:
                if row is None or all(v is None for v in row):
                    continue
                minute = float(row[col_idx["Minute"]])
                tvc = float(row[col_idx["TVC"]])
                raw_lbl = row[col_idx["Label"]]
                if isinstance(raw_lbl, (int, float)) and not isinstance(raw_lbl, bool):
                    q_lbl = int(raw_lbl)
                else:
                    q_lbl = _tvc_to_quality_label(tvc)

                minutes.append(minute)
                tvc_vals.append(tvc)
                quality_labels.append(q_lbl)
                gas_rows.append([
                    float(row[col_idx[g]]) if row[col_idx[g]] is not None else np.nan
                    for g in gas_names
                ])

            # Minute 1..2220 -> time_s starting at 0 or minute*60? Using (Minute - Minute[0]) * 60
            # preserves Ts = 60 s and exact relative elapsed seconds; also store raw Minute in targets.
            min_arr = np.asarray(minutes, dtype=np.float64)
            time_s = (min_arr - min_arr[0]) * 60.0
            gas_mat = np.asarray(gas_rows, dtype=np.float64)

            axis = build_axis_info(
                axis_type=cap.axis_type,
                unit=cap.axis_unit,
                values=time_s,
                nominal_dt=cap.nominal_dt,
                nominal_fs=cap.nominal_fs,
                dt_jitter_rel_tolerance=cfg.dt_jitter_rel_tolerance,
            )
            gas_channels = [
                ChannelInfo(name=name, kind="gas", unit="resistance_file_unit", sensor_type="MOS", index=i)
                for i, name in enumerate(gas_names)
            ]

            n = gas_mat.shape[0]
            # Continuous spoilage trajectory: segment by quality phases 1..4 if present
            phases = [PhaseSegment(name="full_session", start_idx=0, end_idx=n)]
            audit = audit_recording(axis, gas_mat, gas_channels, None, [], cfg)
            rec_id = f"beef_{sheet_name}"
            majority_label = str(int(np.bincount(quality_labels).argmax())) if quality_labels else "unknown"

            recordings.append(
                RecordingV2(
                    recording_id=rec_id,
                    dataset_id="beef",
                    source_file=f"{rel_src}::{sheet_name}",
                    axis=axis,
                    gas_data=gas_mat,
                    gas_channels=gas_channels,
                    env_data=None,
                    env_channels=[],
                    label=sheet_name,
                    label_code=majority_label,
                    targets={
                        "TVC": np.asarray(tvc_vals, dtype=np.float64),
                        "quality_label_series": np.asarray(quality_labels, dtype=np.int64),
                        "minute_series": min_arr,
                        "cut_name": sheet_name,
                    },
                    group_id=sheet_name,
                    phases=phases,
                    provenance={
                        "loader": "load_beef",
                        "sheet": sheet_name,
                        "raw_columns": header,
                        "fs_hz": cap.nominal_fs,
                        "ts_s": cap.nominal_dt,
                    },
                    audit=audit,
                )
            )
    finally:
        wb.close()

    return recordings
