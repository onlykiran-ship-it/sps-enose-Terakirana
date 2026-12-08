"""Loader for Dataset 04: Mixed Explosives (RESTRICTED ACADEMIC MODE: Generic Waveform DSP Only)."""

from __future__ import annotations

import h5py
import numpy as np

from ..capabilities import get_capability
from ..config import LabConfig
from ..models import ChannelInfo, PhaseSegment, RecordingV2
from .common import audit_recording, build_axis_info, discover_files


def load_explosives(cfg: LabConfig, max_recordings: int | None = None) -> list[RecordingV2]:
    """Load Mixed Explosives HDF5 waveforms in strict GENERIC_WAVEFORM_DSP_ONLY academic mode.

    Classification, target detection, and threat labels are intentionally stripped and blocked.
    """
    cap = get_capability("explosives")
    ds_dir = cfg.dataset_dirs["explosives"]
    h5_files = discover_files(ds_dir, suffixes=(".h5",), ignore_patterns=cfg.ignore_patterns)
    if not h5_files:
        raise FileNotFoundError(f"No .h5 file found in {ds_dir}")
    h5_path = h5_files[0]
    rel_src = str(h5_path.relative_to(cfg.datasheets_root))

    with h5py.File(h5_path, "r") as hf:
        key = "dataset_1" if "dataset_1" in hf else list(hf.keys())[0]
        raw_tensor = hf[key][:]  # shape (420, 7, 300)

    n_total = raw_tensor.shape[0]
    if max_recordings is not None:
        n_total = min(n_total, max_recordings)

    # Channel 0 is temperature sensor (env); channels 1..6 are 6 MOX gas sensors
    gas_channels = [
        ChannelInfo(name=f"MOX_{i}", kind="gas", unit="ADC_response", sensor_type="MOX", index=i - 1)
        for i in range(1, 7)
    ]
    env_channels = [
        ChannelInfo(name="Temperature", kind="environment", unit="sensor_unit", sensor_type="Temp", index=0)
    ]

    time_s = np.arange(raw_tensor.shape[2], dtype=np.float64) * float(cap.nominal_dt or 1.0)
    recordings: list[RecordingV2] = []
    for idx in range(n_total):
        sample_mat = raw_tensor[idx]  # shape (7, 300)
        gas_mat = sample_mat[1:7, :].T  # (300, 6)
        env_mat = sample_mat[0:1, :].T  # (300, 1)

        axis = build_axis_info(
            axis_type=cap.axis_type,
            unit=cap.axis_unit,
            values=time_s,
            nominal_dt=cap.nominal_dt,
            nominal_fs=cap.nominal_fs,
            dt_jitter_rel_tolerance=cfg.dt_jitter_rel_tolerance,
        )
        n = gas_mat.shape[0]
        phases = [PhaseSegment(name="exposure", start_idx=0, end_idx=n)]
        audit = audit_recording(
            axis,
            gas_mat,
            gas_channels,
            env_mat,
            env_channels,
            cfg,
            notes=[
                "RESTRICTED ACADEMIC MODE: GENERIC WAVEFORM DSP ONLY. "
                "Label target/ancaman tidak dimuat; klasifikasi & deteksi target diblokir."
            ],
        )

        recordings.append(
            RecordingV2(
                recording_id=f"explosives_wf_{idx:03d}",
                dataset_id="explosives",
                source_file=f"{rel_src}::sample_{idx:03d}",
                axis=axis,
                gas_data=gas_mat,
                gas_channels=gas_channels,
                env_data=env_mat,
                env_channels=env_channels,
                label="GENERIC_WAVEFORM_ONLY",
                label_code="RESTRICTED",
                targets={},
                group_id=f"wf_{idx:03d}",
                phases=phases,
                provenance={
                    "loader": "load_explosives",
                    "restricted_mode": True,
                    "academic_guard": "GENERIC_WAVEFORM_DSP_ONLY",
                    "fs_hz": 1.0,
                    "labels_suppressed": True,
                },
                audit=audit,
            )
        )

    return recordings
