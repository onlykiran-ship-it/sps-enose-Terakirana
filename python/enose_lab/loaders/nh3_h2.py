"""Loader for Dataset 03: NH3-H2 Gas Mixture (Private Dataset mix NH3H2.csv)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..capabilities import get_capability
from ..config import LabConfig
from ..models import ChannelInfo, PhaseSegment, RecordingV2
from .common import audit_recording, build_axis_info, discover_files


def load_nh3_h2(cfg: LabConfig, max_recordings: int | None = None) -> list[RecordingV2]:
    """Load the 35 contiguous mixture blocks from Private Dataset mix NH3H2.csv."""
    cap = get_capability("nh3_h2")
    ds_dir = cfg.dataset_dirs["nh3_h2"]
    csv_files = discover_files(ds_dir, suffixes=(".csv",), ignore_patterns=cfg.ignore_patterns)
    if not csv_files:
        raise FileNotFoundError(f"No .csv file found in {ds_dir}")
    csv_path = csv_files[0]
    rel_src = str(csv_path.relative_to(cfg.datasheets_root))

    df = pd.read_csv(csv_path)
    feature_cols = [f"feature {i}" for i in range(1, 11)]
    gas_channels = [
        ChannelInfo(name=col, kind="gas", unit="normalized", sensor_type="Normalized-Array", index=i)
        for i, col in enumerate(feature_cols)
    ]

    # Split into contiguous blocks where (Gas A, Gas B, Label) stays constant
    block_ids = (
        df[["Gas A", "Gas B", "Label"]] != df[["Gas A", "Gas B", "Label"]].shift()
    ).any(axis=1).cumsum()

    recordings: list[RecordingV2] = []
    for block_idx, (_, grp) in enumerate(df.groupby(block_ids, sort=False)):
        if max_recordings is not None and block_idx >= max_recordings:
            break
        gas_mat = grp[feature_cols].to_numpy(dtype=np.float64)
        gas_a = float(grp["Gas A"].iloc[0])
        gas_b = float(grp["Gas B"].iloc[0])
        lbl = str(int(grp["Label"].iloc[0])) if pd.notna(grp["Label"].iloc[0]) else "unknown"

        n = gas_mat.shape[0]
        sample_idx = np.arange(n, dtype=np.float64)
        axis = build_axis_info(
            axis_type=cap.axis_type,
            unit=cap.axis_unit,
            values=sample_idx,
            nominal_dt=cap.nominal_dt,
            nominal_fs=cap.nominal_fs,
            dt_jitter_rel_tolerance=cfg.dt_jitter_rel_tolerance,
        )

        # Heuristic phase markers: 1501-sample block (~initial baseline + exposure + recovery)
        phases = [PhaseSegment(name="full_session", start_idx=0, end_idx=n)]
        audit = audit_recording(
            axis,
            gas_mat,
            gas_channels,
            None,
            [],
            cfg,
            notes=["Sumbu adalah sample_index tanpa timestamp/Hz terverifikasi; spektrum dalam cycles/sample."],
        )

        rec_id = f"nh3h2_blk{block_idx:02d}_NH3_{gas_a:g}_H2_{gas_b:g}"
        recordings.append(
            RecordingV2(
                recording_id=rec_id,
                dataset_id="nh3_h2",
                source_file=f"{rel_src}#block_{block_idx:02d}",
                axis=axis,
                gas_data=gas_mat,
                gas_channels=gas_channels,
                env_data=None,
                env_channels=[],
                label=f"Label_{lbl}",
                label_code=lbl,
                targets={
                    "Gas A": gas_a,
                    "Gas B": gas_b,
                    "NH3_ppm": gas_a,
                    "H2_ppm": gas_b,
                    "mixture_label": lbl,
                    "block_index": block_idx,
                },
                group_id=f"block_{block_idx:02d}",
                phases=phases,
                provenance={
                    "loader": "load_nh3_h2",
                    "block_index": block_idx,
                    "fs_cycles_per_sample": 1.0,
                    "hz_verified": False,
                },
                audit=audit,
            )
        )

    return recordings
