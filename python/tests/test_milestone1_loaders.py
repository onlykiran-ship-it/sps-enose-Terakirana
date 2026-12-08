"""Milestone 1 verification tests: config, capability guards, 8 dataset loaders, and inventory audit."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from enose_lab.capabilities import CapabilityBlockedError, DATASET_ORDER, get_capability, guard_capability
from enose_lab.config import load_config
from enose_lab.inventory import dataset_inventory
from enose_lab.loaders import load_dataset
from enose_lab.loaders.common import is_junk_path


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_config_loads_all_8_datasets(cfg):
    assert cfg.datasheets_root.exists()
    for ds_id in DATASET_ORDER:
        assert ds_id in cfg.dataset_dirs
        assert cfg.dataset_dirs[ds_id].exists(), f"Missing dataset folder for {ds_id}: {cfg.dataset_dirs[ds_id]}"


def test_junk_path_filtering():
    assert is_junk_path(Path("__MACOSX/Data/._S000_1.csv"))
    assert is_junk_path(Path("Data/._S000_1.csv"))
    assert is_junk_path(Path(".DS_Store"))
    assert not is_junk_path(Path("Data_Pork_Adulteration/S000_1.csv"))


def test_load_beef_all_12_sheets(cfg):
    recs = load_dataset("beef", cfg=cfg)
    assert len(recs) == 12
    r0 = recs[0]
    assert r0.n_samples == 2220
    assert len(r0.gas_channels) == 11
    assert r0.axis.axis_type == "time"
    assert r0.axis.nominal_dt == pytest.approx(60.0)
    assert r0.axis.nominal_fs == pytest.approx(1.0 / 60.0)
    assert r0.axis.is_regular is True
    assert "TVC" in r0.targets
    assert len(r0.targets["TVC"]) == 2220
    assert not r0.gas_data.flags.writeable  # Raw data protected from in-place mutation


def test_load_pork_and_conflict_note(cfg):
    recs = load_dataset("pork", cfg=cfg)
    assert len(recs) == 420
    codes = {r.label_code for r in recs}
    assert codes == {"S000", "S010", "S025", "S050", "S075", "S090", "S100"}
    r0 = recs[0]
    assert r0.n_samples == 60
    assert len(r0.gas_channels) == 8
    assert len(r0.env_channels) == 2
    assert r0.axis.nominal_dt == pytest.approx(2.0)
    assert r0.axis.nominal_fs == pytest.approx(0.5)
    assert r0.provenance["label_conflict_note"] is not None


def test_load_nh3_h2_sample_index_and_guard(cfg):
    recs = load_dataset("nh3_h2", cfg=cfg)
    assert len(recs) == 35
    r0 = recs[0]
    assert r0.n_samples == 1501
    assert len(r0.gas_channels) == 10
    assert r0.axis.axis_type == "sample_index"
    assert "Gas A" in r0.targets and "Gas B" in r0.targets
    with pytest.raises(CapabilityBlockedError):
        guard_capability("nh3_h2", "hz_filter")


def test_load_explosives_restricted_academic_mode(cfg):
    recs = load_dataset("explosives", cfg=cfg)
    assert len(recs) == 420
    r0 = recs[0]
    assert r0.n_samples == 300
    assert len(r0.gas_channels) == 6
    assert len(r0.env_channels) == 1
    assert r0.label == "GENERIC_WAVEFORM_ONLY"
    assert r0.targets == {}
    assert r0.provenance["restricted_mode"] is True
    for blocked in ("classification", "regression", "target_detection"):
        with pytest.raises(CapabilityBlockedError):
            guard_capability("explosives", blocked)
    # Generic waveform DSP must remain permitted
    assert get_capability("explosives").supports_fft is True
    assert get_capability("explosives").supports_time_hz_filters is True


def test_load_polymer_8_arrays_no_labels(cfg):
    recs = load_dataset("polymer", cfg=cfg)
    assert len(recs) == 8
    r0 = recs[0]
    assert r0.n_samples == 3800
    assert len(r0.gas_channels) == 7
    assert r0.label is None
    assert r0.axis.nominal_dt == pytest.approx(30.0)
    with pytest.raises(CapabilityBlockedError):
        guard_capability("polymer", "classification")
    with pytest.raises(CapabilityBlockedError):
        guard_capability("polymer", "regression")


def test_load_staircase_heater_voltage_axis(cfg):
    recs = load_dataset("staircase", cfg=cfg)
    assert len(recs) == 99
    r0 = recs[0]
    assert r0.n_samples == 15
    assert len(r0.gas_channels) == 30
    assert r0.axis.axis_type == "heater_voltage"
    assert r0.axis.unit == "V"
    assert np.isclose(r0.axis.values[0], 2.6)
    assert np.isclose(r0.axis.values[-1], 5.4)
    assert r0.axis.nominal_dt == pytest.approx(0.2)
    assert get_capability("staircase").frequency_unit == "cycles/V"
    with pytest.raises(CapabilityBlockedError):
        guard_capability("staircase", "hz_filter")
    with pytest.raises(CapabilityBlockedError):
        guard_capability("staircase", "stft")


def test_load_calibration_419_and_minus5000_audit(cfg):
    recs = load_dataset("calibration", cfg=cfg)
    assert len(recs) == 419
    r0 = recs[0]
    assert len(r0.gas_channels) == 39
    assert len(r0.env_channels) == 7
    assert r0.axis.nominal_fs == pytest.approx(1.0)
    assert any(p.name == "baseline" for p in r0.phases)
    err_recs = [r for r in recs if r.audit.n_error_code_total > 0]
    assert len(err_recs) == 8  # Verified exact -5000 files
    assert any(r.audit.warning_channels or r.audit.excluded_channels for r in err_recs)
    assert any(r.audit.quasi_constant_channels for r in recs)


def test_load_fruit_async_and_guards(cfg):
    recs = load_dataset("fruit", cfg=cfg)
    assert len(recs) == 276
    assert any(r.audit.dt_regular is False for r in recs)
    for blocked in ("fft", "psd", "stft", "hz_filter", "raw_timeline_interpolation"):
        with pytest.raises(CapabilityBlockedError):
            guard_capability("fruit", blocked)


def test_full_dataset_inventory(cfg, tmp_path):
    out_json = tmp_path / "inventory.json"
    report = dataset_inventory(cfg=cfg, save_json_path=out_json)
    assert report["n_datasets"] == 8
    assert report["total_recordings"] == 12 + 420 + 35 + 420 + 8 + 99 + 419 + 276
    assert out_json.exists()
