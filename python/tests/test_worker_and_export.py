"""Milestone 4 tests: persistent stdin/stdout JSON worker, dataset_generation guard, and 300 DPI exports."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
from PIL import Image
import pytest

from enose_lab.config import load_config
from enose_lab.exporter import export_analysis_bundle
from enose_lab.loaders import load_dataset


def test_export_bundle_300dpi_png_svg_csv_json(tmp_path):
    cfg = load_config()
    beef = load_dataset("beef", cfg, max_recordings=1)
    res_lti = export_analysis_bundle(
        beef[0],
        "MQ135",
        output_dir=tmp_path / "beef_lti",
        cfg=cfg,
        filter_name="butterworth_lowpass",
        filter_params={"cutoff": 0.002, "order": 4, "zero_phase": True},
        prefix="verify_beef",
    )
    assert res_lti["all_verified"] is True
    assert len(res_lti["files"]) == 5

    # Verify PNG is 300 DPI and white background
    png_path = tmp_path / "beef_lti" / "verify_beef.png"
    assert png_path.exists()
    with Image.open(png_path) as im:
        dpi = im.info.get("dpi")
        assert dpi is not None
        assert round(dpi[0]) == 300 and round(dpi[1]) == 300
        corner = im.convert("RGB").getpixel((0, 0))
        assert corner == (255, 255, 255)

    # Verify SVG vector output
    svg_path = tmp_path / "beef_lti" / "verify_beef.svg"
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text and "</svg>" in svg_text

    # Verify Signals CSV and Features CSV
    sig_df = pd.read_csv(tmp_path / "beef_lti" / "verify_beef_signals.csv")
    assert {"raw", "cleaned", "filtered", "residual", "local_deviation"}.issubset(sig_df.columns)
    assert len(sig_df) == 2220

    feat_df = pd.read_csv(tmp_path / "beef_lti" / "verify_beef_features.csv")
    assert len(feat_df) >= 10

    # Verify Summary JSON
    summary = json.loads((tmp_path / "beef_lti" / "verify_beef_summary.json").read_text(encoding="utf-8"))
    assert summary["dataset_id"] == "beef"
    assert summary["filter_diagnostics"]["is_lti"] is True
    assert all(f["verified"] for f in summary["exported_files"])


def test_export_non_lti_with_calibration_dropout(tmp_path):
    cfg = load_config()
    cal = load_dataset("calibration", cfg, max_recordings=40)
    rec = next((r for r in cal if r.audit.n_error_code_total > 0), cal[0])
    res_nl = export_analysis_bundle(
        rec,
        "Gas_01",
        output_dir=tmp_path / "cal_hampel",
        cfg=cfg,
        filter_name="hampel",
        filter_params={"size": 9, "n_sigma": 3.0},
        prefix="verify_cal",
    )
    assert res_nl["all_verified"] is True
    summary = json.loads((tmp_path / "cal_hampel" / "verify_cal_summary.json").read_text(encoding="utf-8"))
    assert summary["filter_diagnostics"]["is_lti"] is False
    assert summary["filter_diagnostics"]["non_lti_warning"] is not None


def test_persistent_stdio_worker_and_generation_protection(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])

    proc = subprocess.Popen(
        [sys.executable, "-m", "enose_lab.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )

    def send(payload: dict) -> dict:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, "Worker stdout closed unexpectedly"
        return json.loads(line)

    try:
        r_ping = send({"request_id": 1, "command": "ping"})
        assert r_ping["ok"] is True
        assert r_ping["dataset_generation"] == 0

        r_caps = send({"request_id": 2, "command": "get_capabilities"})
        assert r_caps["ok"] is True
        assert len(r_caps["capabilities"]) == 8

        # Select beef (generation 1)
        r_sel1 = send({
            "request_id": 3,
            "command": "select_dataset",
            "params": {"dataset_id": "beef", "dataset_generation": 1},
        })
        assert r_sel1["ok"] is True
        assert r_sel1["dataset_generation"] == 1
        assert len(r_sel1["recordings"]) == 12

        # Run Filter Lab on beef at generation 1
        r_flt = send({
            "request_id": 4,
            "dataset_generation": 1,
            "command": "run_filter_lab",
            "params": {
                "dataset_id": "beef",
                "recording_index": 0,
                "channel_name": "MQ135",
                "filter_name": "savgol",
                "size": 11,
                "polyorder": 2,
            },
        })
        assert r_flt["ok"] is True
        assert len(r_flt["filtered"]) == 2220
        assert r_flt["diagnostics"]["is_lti"] is True
        assert len(r_flt["recommendations"]) >= 5

        # Switch to staircase (generation 2)
        r_sel2 = send({
            "request_id": 5,
            "command": "select_dataset",
            "params": {"dataset_id": "staircase", "dataset_generation": 2},
        })
        assert r_sel2["ok"] is True
        assert r_sel2["dataset_generation"] == 2

        # Stale request carrying generation 1 MUST be rejected
        r_stale = send({
            "request_id": 6,
            "dataset_generation": 1,
            "command": "run_filter_lab",
            "params": {"dataset_id": "beef", "filter_name": "savgol"},
        })
        assert r_stale["ok"] is False
        assert r_stale["stale"] is True
        assert r_stale["error_code"] == "STALE_GENERATION"

        # Capability guard over worker: explosives ML blocked
        r_exp_blk = send({
            "request_id": 7,
            "dataset_generation": 2,
            "command": "run_ml_eval",
            "params": {"dataset_id": "explosives", "task": "classification"},
        })
        assert r_exp_blk["ok"] is False
        assert r_exp_blk["error_code"] == "CAPABILITY_BLOCKED"

        # Export via worker
        r_exp = send({
            "request_id": 8,
            "dataset_generation": 2,
            "command": "export_results",
            "params": {
                "dataset_id": "staircase",
                "recording_index": 0,
                "channel_name": "MOS_01",
                "filter_name": "savgol",
                "size": 5,
                "output_dir": str(tmp_path / "worker_export"),
                "prefix": "stair_exp",
            },
        })
        assert r_exp["ok"] is True
        assert r_exp["export"]["all_verified"] is True
        assert (tmp_path / "worker_export" / "stair_exp.png").exists()

        # Validation center over worker
        r_val = send({"request_id": 9, "command": "run_validation_center"})
        assert r_val["ok"] is True
        assert r_val["validation"]["all_passed"] is True

        # Shutdown
        r_quit = send({"request_id": 10, "command": "shutdown"})
        assert r_quit["ok"] is True
        assert r_quit["shutting_down"] is True

        rc = proc.wait(timeout=10)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
