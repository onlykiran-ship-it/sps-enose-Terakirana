"""Loader for Dataset 08: Fruits & Vegetables (Asynchronous/Multi-Rate MOS + AS7263 NIR)."""

from __future__ import annotations

from collections import defaultdict
import numpy as np
import pandas as pd

from ..capabilities import get_capability
from ..config import LabConfig
from ..models import ChannelInfo, PhaseSegment, RecordingV2
from .common import audit_recording, build_axis_info, discover_files

_NIR_BANDS = ("NIR_610nm", "NIR_680nm", "NIR_730nm", "NIR_760nm", "NIR_810nm", "NIR_860nm")


def _parse_value_cell(cell: object) -> tuple[str, list[float]]:
    text = str(cell).strip()
    if ":" in text:
        sid, payload = text.split(":", 1)
    else:
        sid, payload = "unknown", text
    nums: list[float] = []
    for tok in payload.split(","):
        tok = tok.strip()
        try:
            nums.append(float(tok))
        except ValueError:
            nums.append(np.nan)
    return sid.strip(), nums


def load_fruit(cfg: LabConfig, max_recordings: int | None = None) -> list[RecordingV2]:
    """Load Fruits & Vegetables asynchronous MOS and NIR sensor streams per (commodity, sensor, sample_id).

    CRITICAL SCIENTIFIC GUARD: Never interpolates raw timelines across sensors.
    Multi-sensor fusion must happen at extracted-feature level keyed by (commodity, sample_id, label).
    """
    cap = get_capability("fruit")
    ds_dir = cfg.dataset_dirs["fruit"]
    dataset_root = ds_dir / "Dataset"
    if not dataset_root.exists():
        dataset_root = ds_dir

    csv_files = discover_files(dataset_root, suffixes=(".csv",), ignore_patterns=cfg.ignore_patterns)
    if not csv_files:
        raise FileNotFoundError(f"No .csv files found in {dataset_root}")

    # First pass: collect known sample_id -> majority label per commodity from CSVs that have label/level
    commodity_sid_labels: dict[tuple[str, str], list[str]] = defaultdict(list)
    parsed_frames: list[tuple[object, str, str, str, pd.DataFrame]] = []

    for fpath in csv_files:
        rel_parts = fpath.relative_to(dataset_root).parts
        category = rel_parts[0] if len(rel_parts) >= 3 else "Unknown"
        commodity = rel_parts[1] if len(rel_parts) >= 3 else fpath.parent.name
        fname_lower = fpath.stem.lower()
        if "as7263" in fname_lower:
            sensor_family = "as7263_nir"
        elif "mq135" in fname_lower:
            sensor_family = "mq135"
        elif "mq4" in fname_lower:
            sensor_family = "mq4"
        elif "tgs2602" in fname_lower:
            sensor_family = "tgs2602"
        else:
            sensor_family = fname_lower

        df = pd.read_csv(fpath)
        label_col = "label" if "label" in df.columns else ("level" if "level" in df.columns else None)
        parsed = df["value"].apply(_parse_value_cell)
        df = df.copy()
        df["_sample_id"] = [p[0] for p in parsed]
        df["_values"] = [p[1] for p in parsed]
        df["_ts"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
        df["_label"] = df[label_col].where(df[label_col].notna(), None) if label_col is not None else None

        if label_col is not None:
            for sid, lbl in zip(df["_sample_id"], df["_label"]):
                if lbl is not None and pd.notna(lbl):
                    lbl_str = str(lbl).strip()
                    if lbl_str and lbl_str.lower() != "nan":
                        commodity_sid_labels[(commodity, sid)].append(lbl_str)

        parsed_frames.append((fpath, category, commodity, sensor_family, df))

    recordings: list[RecordingV2] = []
    for fpath, category, commodity, sensor_family, df in parsed_frames:
        rel_src = str(fpath.relative_to(cfg.datasheets_root))
        is_nir = sensor_family == "as7263_nir"
        has_label_col = df["_label"].notna().any()

        for sid, grp in df.groupby("_sample_id", sort=False):
            if max_recordings is not None and len(recordings) >= max_recordings:
                return recordings

            grp_sorted = grp.sort_values("_ts", kind="mergesort")
            ts_series = grp_sorted["_ts"]
            valid_ts = ts_series.dropna()
            if len(valid_ts) > 0:
                t0 = valid_ts.iloc[0]
                elapsed_s = (ts_series - t0).dt.total_seconds().to_numpy(dtype=np.float64)
            else:
                elapsed_s = np.arange(len(grp_sorted), dtype=np.float64)

            val_lists = grp_sorted["_values"].tolist()
            max_cols = max((len(v) for v in val_lists), default=1)
            mat = np.full((len(val_lists), max_cols), np.nan, dtype=np.float64)
            for r_i, v_list in enumerate(val_lists):
                mat[r_i, :len(v_list)] = v_list

            if is_nir:
                gas_channels = [
                    ChannelInfo(
                        name=_NIR_BANDS[c] if c < len(_NIR_BANDS) else f"NIR_ch{c + 1}",
                        kind="gas",
                        unit="reflectance",
                        sensor_type="AS7263-NIR",
                        index=c,
                    )
                    for c in range(max_cols)
                ]
            else:
                gas_channels = [
                    ChannelInfo(
                        name=f"{sensor_family.upper()}",
                        kind="gas",
                        unit="V_or_ADC",
                        sensor_type=sensor_family.upper(),
                        index=0,
                    )
                ]

            axis = build_axis_info(
                axis_type=cap.axis_type,
                unit=cap.axis_unit,
                values=elapsed_s,
                nominal_dt=None,
                nominal_fs=None,
                dt_jitter_rel_tolerance=cfg.dt_jitter_rel_tolerance,
                force_async=True,
            )

            # Determine label: prefer row majority label, else cross-sensor lookup by (commodity, sample_id)
            lbl_source = "file_column"
            if has_label_col:
                lbl_vals = [
                    str(v).strip()
                    for v in grp_sorted["_label"]
                    if v is not None and pd.notna(v) and str(v).strip().lower() != "nan"
                ]
                lbl = max(set(lbl_vals), key=lbl_vals.count) if lbl_vals else "Unknown"
            else:
                inferred = commodity_sid_labels.get((commodity, sid), [])
                if inferred:
                    lbl = max(set(inferred), key=inferred.count)
                    lbl_source = "inferred_from_sibling_sensor_sample_id"
                else:
                    lbl = "Unknown"
                    lbl_source = "missing_in_csv"

            n = mat.shape[0]
            phases = [PhaseSegment(name="full_session", start_idx=0, end_idx=n)]
            notes = [
                "Aliran asinkron/multi-rate dengan jeda antar sesi; FFT/STFT global & interpolasi timeline mentah diblokir."
            ]
            if lbl_source != "file_column":
                notes.append(f"Label file tidak tersedia ({lbl_source}): label='{lbl}'.")

            audit = audit_recording(axis, mat, gas_channels, None, [], cfg, notes=notes)
            rec_id = f"fruit_{commodity}_{sensor_family}_{sid}".replace(" ", "_")

            recordings.append(
                RecordingV2(
                    recording_id=rec_id,
                    dataset_id="fruit",
                    source_file=f"{rel_src}#{sid}",
                    axis=axis,
                    gas_data=mat,
                    gas_channels=gas_channels,
                    env_data=None,
                    env_channels=[],
                    label=lbl,
                    label_code=lbl,
                    targets={
                        "commodity": commodity,
                        "category": category,
                        "sample_id": sid,
                        "sensor_family": sensor_family,
                        "ripeness_label": lbl,
                        "timestamps_iso": [t.isoformat() if pd.notna(t) else None for t in ts_series],
                    },
                    group_id=f"{commodity}_{sid}",
                    phases=phases,
                    provenance={
                        "loader": "load_fruit",
                        "category": category,
                        "commodity": commodity,
                        "sensor_family": sensor_family,
                        "sample_id": sid,
                        "label_source": lbl_source,
                        "async_multi_rate": True,
                    },
                    audit=audit,
                )
            )

    return recordings
