"""workflows/surfactant_dye_cmc_vials.py: one vial per condition, wells drawn at every draw
time, every well re-read. Planning is checked without hardware; the whole run goes through
the scheduler's own simulation runner."""
import json
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest

from workflows import surfactant_dye_cmc_vials as w

ROOT = w.Path(w.__file__).resolve().parents[1]


def config(**changes):
    c = {k: getattr(w, k) for k in w._CONFIG_KEYS}
    c["INPUT_VIAL_STATUS_FILE"] = str(ROOT / w.INPUT_VIAL_STATUS_FILE)
    c.update(changes)
    return c


def test_default_plan_fills_the_plate_once():
    plan = w.build_plan(config())
    wells = plan["wells"]
    assert len(wells) == 96 and wells.well_index.nunique() == 96
    assert wells.groupby("draw").size().tolist() == [24, 24, 24, 24]
    assert (wells.groupby(["draw", "vial"]).size() == w.REPLICATE_WELLS).all()


def test_each_vial_holds_its_level_in_the_vial_volume():
    vials = w.build_plan(config())["vials"]
    assert (vials.water_ul + vials.surfactant_ul).tolist() == pytest.approx([w.VIAL_VOLUME_UL] * len(vials))
    assert (vials.dye_ul == w.DYE_VOLUME_UL).all()
    stock_mM = 50.0  # SDS-001
    from_stock = vials[vials.surfactant_source == "SDS_stock"]
    assert from_stock.surfactant_ul.tolist() == pytest.approx(
        (from_stock.surfactant_mM * w.VIAL_VOLUME_UL / stock_mM).tolist())


def test_dye_substock_gives_dye_um_from_the_fixed_dye_volume():
    plan = w.build_plan(config())
    dye = plan["recipes"][plan["recipes"].component == "dye"]
    assert dye.conc.tolist() == pytest.approx([w.DYE_UM * w.VIAL_VOLUME_UL / w.DYE_VOLUME_UL])


@pytest.mark.parametrize("changes, message", [
    ({"CONDITION_VIALS": ["cmc_vial_1"]}, "one vial per level"),
    ({"DRAW_TIMES_MIN": [0, 60, 30]}, "DRAW_TIMES_MIN"),
    ({"DRAW_TIMES_MIN": [0, 60, 120, 240, 480]}, "the plate has 96"),
    ({"DRY_CLAMP": "heater"}, "DRY_CLAMP"),
    ({"WELL_VOLUME_UL": 400.0}, "for this plate"),
    ({"VIAL_VOLUME_UL": 1500.0}, "more than VIAL_VOLUME_UL"),
    ({"DYES": [{"dye": "pyrene", "stock_vial": "a"}, {"dye": "nile-red", "stock_vial": "b"}]}, "exactly one dye"),
])
def test_bad_configs_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        w.validate_config(config(**changes))


def test_ages_mark_fresh_and_on_plate_wells():
    t = w.datetime(2026, 12, 11, 12, 0)
    read = pd.DataFrame(dict(vial=["a", "a"], draw=[1, 2], read_at=["2026-12-11T13:00:00"] * 2))
    made = {"a": t}
    filled = {(1, "a"): t, (2, "a"): w.datetime(2026, 12, 11, 12, 59)}
    out = w.add_ages(read, made, filled, draw=2)
    assert out.kind.tolist() == ["on plate", "fresh"]
    assert out.sample_age_h.tolist() == pytest.approx([1.0, 1.0])
    assert out.time_on_plate_h.tolist() == pytest.approx([1.0, 1 / 60])


def test_leave_vial_open_opens_waits_and_recaps_in_order():
    from North_Safe import North_Robot
    robot = SimpleNamespace(simulate=True, logger=mock.Mock(), _clamp_pose=mock.Mock(),
                            move_vial_to_location=mock.Mock(), uncap_clamp_vial=mock.Mock(),
                            recap_clamp_vial=mock.Mock(), return_vial_home=mock.Mock())
    calls = mock.Mock()
    for name in ("move_vial_to_location", "uncap_clamp_vial", "recap_clamp_vial", "return_vial_home"):
        calls.attach_mock(getattr(robot, name), name)
    North_Robot.leave_vial_open(robot, "v", 30, clamp="clamp_2")
    assert [c[0] for c in calls.mock_calls] == ["move_vial_to_location", "uncap_clamp_vial",
                                                 "recap_clamp_vial", "return_vial_home"]
    robot.uncap_clamp_vial.assert_called_once_with(clamp="clamp_2")
    with pytest.raises(ValueError):
        North_Robot.leave_vial_open(robot, "v", -1)


def _simulate(tmp_path, monkeypatch, **changes):
    from experiment_tracking import experiment_run_logger
    from scheduler import simulation_runner, simulation_state as state
    monkeypatch.setattr(experiment_run_logger, "_MODULE_DIR", str(tmp_path))  # keep test runs out of the tracker
    vial_file = ROOT / w.INPUT_VIAL_STATUS_FILE
    root = state.create_session([str(vial_file)])
    import yaml  # the session's own copy of the deck: one empty plate in the source stack
    track = yaml.safe_load((root / "track_status.yaml").read_text())
    track["objects"]["plate-simvials001"] = {"kind": "plate", "type": w.WELLPLATE_TYPE}
    track["positions"]["source_stack"] = ["plate-simvials001"]
    (root / "track_status.yaml").write_text(yaml.safe_dump(track, sort_keys=False))
    job = root / "jobs" / "000"
    job.mkdir(parents=True)
    (job / "input.json").write_text(json.dumps({"workflow": "surfactant_dye_cmc_vials", "config_file": None,
                                                "config": config(SIMULATE=True, **changes),
                                                "allow_vial_conflicts": True}), encoding="utf-8")
    return simulation_runner.run_job(root, "000")


def test_whole_run_simulates_and_clamp_2_is_refused_until_taught(tmp_path, monkeypatch):
    # clamp_2 has no recap pose yet (clamp_2_cap): refused before anything moves. Run first,
    # since simulations in one test process share vial state.
    refused = _simulate(tmp_path, monkeypatch, DRY_CLAMP="clamp_2")
    assert not refused["completed"]
    assert "cap_position_in_Locator" in refused["exception"]
    result = _simulate(tmp_path, monkeypatch, DRY_CLAMP="clamp")
    assert result["completed"], result["exception"]
    assert result["handoff_ok"], [r["message"] for r in result["records"] if r["level"] == "ERROR"]
    assert result["plates_used"] == 1
