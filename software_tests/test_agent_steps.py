"""workflows/agent_steps.py: the lab agent's step list. Bad steps are refused before anything moves,
and good ones run through the scheduler's own simulation runner (no hardware)."""
import json

import pytest

from workflows import agent_steps

VIALS = {"blue", "red", "water", "mix"}
MOVE = {"op": "move_vial_to_location", "args": {"vial_name": "blue", "location": "clamp", "location_index": 0}}


def test_good_steps_pass_the_check():
    steps = [MOVE, {"op": "return_vial_home", "args": {"vial_name": "blue"}},
             {"op": "create_substock", "args": {"dest_vial_name": "mix", "components": [
                 {"source_vial": "blue", "volume_mL": 1.0}, {"source_vial": "red", "volume_mL": 1.0}]}}]
    assert [op for op, _ in agent_steps.check_steps(steps, VIALS)] == [
        "move_vial_to_location", "return_vial_home", "create_substock"]


@pytest.mark.parametrize("steps, message", [
    ([], "empty"),
    ([{"op": "goto_location_if_not_there", "args": {}}], "unknown op"),
    ([{"op": "return_vial_home", "args": {"vial_name": "blue", "speed": 100}}], "unknown argument"),
    ([{"op": "move_vial_to_location", "args": {"vial_name": "blue"}}], "missing"),
    ([{"op": "return_vial_home", "args": {"vial_name": "green"}}], "no vial named 'green'"),
    ([{"op": "create_substock", "args": {"dest_vial_name": "mix", "components": [
        {"source_vial": "green", "volume_mL": 1}]}}], "no vial named 'green'"),
    ([MOVE] * (agent_steps.MAX_STEPS + 1), "At most"),
])
def test_bad_steps_are_refused_before_anything_moves(steps, message):
    with pytest.raises(ValueError, match=message):
        agent_steps.check_steps(steps, VIALS)


def test_steps_run_in_the_scheduler_simulation(tmp_path, monkeypatch):
    from experiment_tracking import experiment_run_logger
    from scheduler import simulation_runner, simulation_state as state
    monkeypatch.setattr(experiment_run_logger, "_MODULE_DIR", str(tmp_path))  # keep test runs out of the tracker
    header = ("vial_index,vial_name,location,location_index,vial_volume,capped,cap_type,vial_type,"
              "home_location,home_location_index,notes,container_id,stock_id\n")
    vial_file = tmp_path / "vials.csv"
    vial_file.write_text(header + "".join(
        f"{i},{n},main_8mL_rack,{i},{v},True,closed,8_mL,main_8mL_rack,{i},,,\n"
        for i, (n, v) in enumerate([("blue", 6.0), ("red", 6.0), ("water", 6.0), ("mix", 0.0)])), encoding="utf-8")

    def simulate(steps):
        root = state.create_session([str(vial_file)])
        job = root / "jobs" / "000"
        job.mkdir(parents=True)
        (job / "input.json").write_text(json.dumps({"workflow": "agent_steps", "config_file": None, "config": {
            "SIMULATE": True, "INPUT_VIAL_STATUS_FILE": str(vial_file), "STEPS": steps},
            "allow_vial_conflicts": False}), encoding="utf-8")
        return simulation_runner.run_job(root, "000")

    moved = simulate([MOVE, {"op": "return_vial_home", "args": {"vial_name": "blue"}}])
    assert moved["completed"] and moved["handoff_ok"]
    mixed = simulate([{"op": "create_substock", "args": {"dest_vial_name": "mix", "vortex_time": 5, "components": [
        {"source_vial": "blue", "volume_mL": 1.0}, {"source_vial": "red", "volume_mL": 1.0},
        {"source_vial": "water", "volume_mL": 1.0}]}}])
    assert mixed["completed"] and mixed["handoff_ok"]
    refused = simulate([{"op": "return_vial_home", "args": {"vial_name": "green"}}])
    assert not refused["completed"]
