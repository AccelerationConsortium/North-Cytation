"""Run a short list of unit operations and flows, given as data (the lab agent's "agent operator").

One generic workflow, reviewed once. The lab agent (RataTasker) turns a plain request such as
"move the vial to the clamp" or "make a purple mixture from blue, red and water" into STEPS, a
list of {"op": name, "args": {...}}, and runs it through the scheduler like any other workflow:
simulated first, then live through scheduler.live_runner with its usual checks.

Only the unit operations and flows listed in OPS can be used (docs/platform/automation_catalog.md),
with only the arguments listed for each. Every step is checked before anything moves: known op,
known arguments, required arguments present, and every named vial in the vial file. The robot's
own checks (movable vial, room in vial, tip rules, limits) still apply inside each call.
The run ends with the arm home.
"""
import sys
sys.path.append("../utoronto_demo")  # Always first, before any local imports

from pathlib import Path

from master_usdl_coordinator import Lash_E

_WORKFLOW_NAME = Path(__file__).stem

SIMULATE = True
INPUT_VIAL_STATUS_FILE = "status/test_vial_movement_vials.csv"
STEPS = []  # [{"op": "move_vial_to_location", "args": {"vial_name": "blue", "location": "clamp", "location_index": 0}}]

_CONFIG_KEYS = ["SIMULATE", "INPUT_VIAL_STATUS_FILE", "STEPS"]

_CONFIG_DOCS = {
    "SIMULATE": {"description": "Run without hardware; the scheduler sets this per job.",
                 "unit": None, "affects": []},
    "INPUT_VIAL_STATUS_FILE": {"description": "Vial layout CSV (repository-relative) for this run.",
                               "unit": None, "affects": ["vials", "liquids"], "shares": "vial_layout"},
    "STEPS": {"description": "Steps to run in order: [{op, args}], ops from OPS only.",
              "unit": None, "affects": ["duration", "vials", "liquids", "tips"], "ask": True},
}

_PRODUCT_VIALS = []

# op -> (required args, optional args, arg names that are vial names)
# Unit operations and flows from docs/platform/automation_catalog.md that leave the robot tidy
# (no tip held, vials home or at a named location). uncap/recap are left out on purpose: the
# combined operations open and close vials themselves.
OPS = {
    "move_vial_to_location": (("vial_name", "location", "location_index"), ("move_speed",), ("vial_name",)),
    "return_vial_home": (("vial_name",), ("move_speed",), ("vial_name",)),
    "vortex_vial": (("vial_name", "vortex_time"), ("vortex_speed",), ("vial_name",)),
    "dispense_from_vial_into_vial": (("source_vial_name", "dest_vial_name", "volume"), ("liquid",),
                                     ("source_vial_name", "dest_vial_name")),
    "create_substock": (("dest_vial_name", "components"), ("vortex_time", "vortex_sources"), ("dest_vial_name",)),
    "mix_vial": (("vial_name", "volume"), ("repeats", "liquid"), ("vial_name",)),
    "refill_vial": (("vial_name", "target_volume_mL"), ("reservoir", "source_vial", "liquid"), ("vial_name",)),
    "move_home": ((), (), ()),
}
MAX_STEPS = 20


def check_steps(steps, vial_names):
    """Refuse bad steps before anything moves. Returns the steps as (op, args) pairs."""
    if not isinstance(steps, list) or not steps:
        raise ValueError("STEPS is empty: give at least one step.")
    if len(steps) > MAX_STEPS:
        raise ValueError(f"At most {MAX_STEPS} steps per run.")
    checked = []
    for number, step in enumerate(steps, 1):
        if not isinstance(step, dict) or "op" not in step:
            raise ValueError(f"Step {number}: each step is {{'op': name, 'args': {{...}}}}.")
        op, args = step["op"], step.get("args") or {}
        if op not in OPS:
            raise ValueError(f"Step {number}: unknown op {op!r}. Allowed: {', '.join(OPS)}.")
        if not isinstance(args, dict):
            raise ValueError(f"Step {number} ({op}): args must be a dict.")
        required, optional, vial_args = OPS[op]
        unknown = set(args) - set(required) - set(optional)
        if unknown:
            raise ValueError(f"Step {number} ({op}): unknown argument(s) {sorted(unknown)}. "
                             f"Allowed: {', '.join(required + optional) or 'none'}.")
        missing = [a for a in required if a not in args]
        if missing:
            raise ValueError(f"Step {number} ({op}): missing {missing}.")
        named = [args[a] for a in vial_args]
        if op == "create_substock":
            components = args["components"]
            if not isinstance(components, list) or not components:
                raise ValueError(f"Step {number} (create_substock): components must be a non-empty list.")
            named += [c.get("source_vial") for c in components if isinstance(c, dict) and c.get("source_vial")]
        if op == "refill_vial" and args.get("source_vial"):
            named.append(args["source_vial"])
        for vial in named:
            if vial not in vial_names:
                raise ValueError(f"Step {number} ({op}): no vial named {vial!r} in the vial file.")
        checked.append((op, dict(args)))
    return checked


def execute(config=None, show_gui=True):
    """Run STEPS in order, then park the arm."""
    lash_e = Lash_E(
        initialize_biotek=False,
        workflow_globals=globals(), workflow_name=_WORKFLOW_NAME,
        config=config, show_gui=show_gui,
    )
    if not lash_e._workflow_should_continue:
        return None
    logger = lash_e.logger
    c = lash_e.workflow_config
    robot = lash_e.nr_robot

    try:
        if c["SIMULATE"] != lash_e.simulate:
            raise ValueError("Workflow and controller simulation modes do not match.")
        steps = check_steps(c["STEPS"], set(robot.VIAL_DF.get("vial_name", [])))
        done = []
        for number, (op, args) in enumerate(steps, 1):
            logger.info(f"Agent step {number}/{len(steps)}: {op} {args}")
            getattr(robot, op)(**args)
            done.append(op)
        robot.move_home()
        logger.info(f"Agent steps done: {', '.join(done)}")
        return {"steps_done": len(done)}

    except (Exception, KeyboardInterrupt) as e:
        logger.exception(f"Agent steps failed: {e}")
        from workflows.helpers.interrupt_cleanup import cleanup_after_keyboard_interrupt
        cleanup_after_keyboard_interrupt(lash_e)
        raise


if __name__ == "__main__":
    execute()
