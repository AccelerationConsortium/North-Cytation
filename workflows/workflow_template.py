"""
Template for creating new workflows in the North Robotics automation system.
Copy this file, replace the vial/protocol placeholders, and add experiment steps.
The script filename determines its workflow_configs/<name>.yaml configuration.
Lash_E creates the config if missing and owns the normal startup GUI review.
Human/operator: execute() uses the settings confirmed in that GUI.
Automation: execute(config=complete_config, show_gui=False) uses exactly that
configuration, without opening the GUI or reading/writing workflow YAML.
Supplying config does not mean simulation: its SIMULATE value selects the mode.
execute(show_gui=False) uses saved YAML without operator review.
Build experiments from the flows in docs/platform/automation_catalog.md (e.g.
create_substock, refill_vial, dispense_from_vial_into_vial,
dispense_from_vials_into_wellplate, vortex_vial, measure_wellplate). A flow
leaves the parts it uses ready again (no tip held, vials home), so steps can be
reordered or repeated; prefer them to low-level aspirate/dispense calls.
The example enables temperature control. If adding photoreactor steps, list the
reactors under safe_stop in robot_hardware.yaml so cleanup (lash_e.safe_stop)
turns them off.
Sample tracking is automatic in live runs: every vial and well records what's
in it (materials, concentrations, ± uncertainty, source stocks) at each transfer.
For it to know what's in a stock vial, give the vial a stock_id (Stocks tab and
the vial dialog in the scheduler). Pass liquid= (the liquids.yaml name) to every
dispense: it picks the calibrated parameters and gives the ± uncertainty; without
it the ± is blank. Call lash_e.save_run_info(output_dir) once the output folder
exists, so the run's config, ID and sample-tracking files (start/end contents,
well_contents.csv) are saved next to its data.
For liquid dispensing, replace validation_sources with the real source vials,
registry liquid names, and volumes from the final dispense plan. Set
VALIDATE_LIQUIDS=True to run embedded gravimetric checks before the experiment,
or VALIDATION_ONLY=True to run just those checks.
Simulation runs every automation step, but may return no instrument data.
Tasks without vial operations may set INPUT_VIAL_STATUS_FILE=None explicitly;
this disables vial tracking, not shared robot/track state or config review.
Live runs send best-effort Slack updates that add information (start parameters,
progress, results, operator interrupts); the scheduler live runner already sends
barebones started/finished/failed messages, so do not duplicate those.
Simulation never sends Slack.
Run outputs belong in output/<workflow_name>/<timestamp>_<mode>_wells-<PARAM2>.
Create the run folder in both modes using confirmed configuration, not globals.
Planning: document every _CONFIG_KEYS entry in _CONFIG_DOCS (description,
unit, which resources it changes and how). Always declare _CONFIG_KEYS: without
it, every public UPPERCASE global - including names imported from other
workflows - becomes a required config key. The lab Slack agent reads this block
without importing the workflow to ask requesters the right questions and to
explain simulation-based estimates; software_tests/test_config_docs.py enforces it.
Keep docs in this file, not in workflow_configs/*.yaml: saved YAML is rewritten
without comments. Before any deliberate wait (timepoints, reaction or settling
times), log workflows.helpers._planning_markers markers so duration estimates include
the wait; simulation skips real waits.
"""
import sys
sys.path.append("../utoronto_demo")  # Always first, before any local imports

from datetime import datetime
from pathlib import Path

from master_usdl_coordinator import Lash_E

_WORKFLOW_NAME = Path(__file__).stem

# Workflow config constants, auto-detected by ConfigManager and persisted to
# workflow_configs/<script_name>.yaml (module-level UPPERCASE constants +
# workflow_globals=globals() at Lash_E init). Keep these as module globals, not
# a dict or function-local variables - ConfigManager only picks up the former.
#
# SIMULATE must never gate the automation calls below (no "if SIMULATE: skip").
# Lash_E/North_Robot/North_Track already simulate hardware internally and log
# "SIMULATION MODE: Would pause for error: ..." instead of raising, so running
# the full workflow body with SIMULATE=True is how bugs get caught. Only use
# SIMULATE to skip file/folder creation or substitute synthetic instrument data.
SIMULATE = True  # [REPLACE] Set to False only when running on real hardware
VALIDATE_LIQUIDS = False  # Run embedded gravimetric dispense validation before the experiment
VALIDATION_ONLY = False   # Run validation and return without executing the experiment
INPUT_VIAL_STATUS_FILE = "status/your_vials.csv"  # [REPLACE] Create your own CSV
MEASUREMENT_PROTOCOL_FILE = r"C:\Protocols\Your_Protocol.prt"  # [REPLACE] Your Cytation protocol
PARAM1 = 0.5  # [REPLACE] Example: volume in mL
PARAM2 = 6    # [REPLACE] Example: number of replicates/wells
TARGET_TEMPERATURE = 25.0  # Celsius
REACTION_TIME = 30         # seconds
VORTEX_TIME = 5            # seconds

_CONFIG_KEYS = [
    "SIMULATE", "VALIDATE_LIQUIDS", "VALIDATION_ONLY",
    "INPUT_VIAL_STATUS_FILE", "MEASUREMENT_PROTOCOL_FILE",
    "PARAM1", "PARAM2", "TARGET_TEMPERATURE", "REACTION_TIME", "VORTEX_TIME",
]

# One entry per _CONFIG_KEYS key, as plain literals (read with ast, never imported).
#   description: what the setting means to a person requesting an experiment
#   unit:        e.g. "mL", "uL", "min", "s", "C", or None
#   choices:     optional list of allowed values
#   affects:     resources the value changes: any of "duration", "tips",
#                "plates", "vials", "liquids"; [] when it changes none
#   effect:      optional one-line rule, e.g. "plates = ceil(wells / capacity)"
#   shares:      optional; items with equal values can share this resource in
#                one robot session: "vial_layout", "input_file", "dye", "plate_type"
#   ask:         True if a requester must choose it (no sensible default)
# [REPLACE] Rewrite these entries for your experiment's settings.
_CONFIG_DOCS = {
    "SIMULATE": {"description": "Run without hardware; the scheduler sets this per job.",
                 "unit": None, "affects": []},
    "VALIDATE_LIQUIDS": {"description": "Run gravimetric dispense checks before the experiment.",
                         "unit": None, "affects": ["duration", "tips", "liquids"],
                         "effect": "adds one validation series per liquid/volume before dispensing"},
    "VALIDATION_ONLY": {"description": "Run only the gravimetric checks, then stop.",
                        "unit": None, "affects": ["duration", "tips", "plates", "liquids"],
                        "effect": "skips the experiment body"},
    "INPUT_VIAL_STATUS_FILE": {"description": "Vial layout CSV (repository-relative) for this run.",
                               "unit": None, "affects": ["vials", "liquids"], "shares": "vial_layout"},
    "MEASUREMENT_PROTOCOL_FILE": {"description": "Cytation protocol (.prt) used for the readout.",
                                  "unit": None, "affects": ["duration"]},
    "PARAM1": {"description": "Total volume to distribute.", "unit": "mL",
               "affects": ["liquids", "tips"], "ask": True},
    "PARAM2": {"description": "Number of wells to fill.", "unit": None,
               "affects": ["duration", "tips", "liquids"], "ask": True,
               "effect": "one dispense per well; one plate per 96 wells"},
    "TARGET_TEMPERATURE": {"description": "Heater set point.", "unit": "C", "affects": ["duration"]},
    "REACTION_TIME": {"description": "Wait after starting the reaction.", "unit": "s",
                      "affects": ["duration"], "effect": "adds REACTION_TIME once"},
    "VORTEX_TIME": {"description": "Vortex duration per vial.", "unit": "s", "affects": ["duration"]},
}

# Vial-name patterns (fnmatch) for solutions this workflow MAKES, e.g. substocks
# or dilutions. Planning estimates start these vials empty, so an estimate
# includes making them unless the experiment depends on an earlier run that
# makes them. Use [] if the workflow only consumes existing liquids.
_PRODUCT_VIALS = []  # [REPLACE] e.g. ["*_dilution_*"]


def validate_experiment(config, lash_e):
    """Validate confirmed inputs before any experiment steps.

    Replace the example well-count/protocol constraints with this experiment's
    requirements. ConfigManager owns loading and required-key validation;
    this function does not load, merge or change configuration.

    This is the place to raise: check here everything a later step relies on
    (vials and volumes, plate, protocol files, plans), so nothing fails mid-run.
    Only require what the experiment uses: optional resources (a refill vial, a
    second stock) are optional settings (None / []), never dummy vials.

    """
    if not isinstance(config["SIMULATE"], bool):
        raise ValueError("SIMULATE must be a boolean.")
    vial_file = config["INPUT_VIAL_STATUS_FILE"]
    if vial_file is not None and not Path(vial_file).is_file():
        raise FileNotFoundError(vial_file)
    actual_vial_file = lash_e.nr_robot.VIAL_FILE
    if (vial_file is None) != (actual_vial_file is None) or (
        vial_file is not None and Path(vial_file).resolve() != Path(actual_vial_file).resolve()
    ):
        raise ValueError("Vial file changed during review. Restart with the new vial file before running.")
    if config["SIMULATE"] != lash_e.simulate:
        raise ValueError("Workflow and controller simulation modes do not match.")

    well_count = config["PARAM2"]
    if type(well_count) is not int or not 1 <= well_count <= 96:
        raise ValueError("PARAM2 must be an integer between 1 and 96 for this 96-well example.")
    protocol_file = config["MEASUREMENT_PROTOCOL_FILE"]
    if not lash_e.simulate and not Path(protocol_file).is_file():
        raise FileNotFoundError(protocol_file)


def _send_workflow_slack(lash_e, message):
    """Send live-run updates without letting Slack failures fail the experiment."""
    if lash_e.simulate:
        return
    try:
        import slack_agent
        if not slack_agent.safe_send_slack_message(message):
            lash_e.logger.warning("Slack notification was not delivered (non-fatal)")
    except Exception as error:
        lash_e.logger.warning(f"Slack notification failed (non-fatal): {error}")


def execute(config=None, show_gui=True):
    """[REPLACE] Describe the experiment performed using confirmed parameters.

    execute(): normal operator GUI; confirmed GUI/YAML values win.
    execute(config=complete_config, show_gui=False): automated run; supplied
    values win, with no GUI or YAML override. Include every _CONFIG_KEYS key.
    ConfigManager handles selection through Lash_E; do not preload, merge or
    snapshot config here. Use lash_e.workflow_config after startup returns.
    Neither mode changes the scientific workflow body or skips automation steps.
    """
    lash_e = Lash_E(
        initialize_t8=True, initialize_p2=False,
        workflow_globals=globals(), workflow_name=_WORKFLOW_NAME,
        config=config, show_gui=show_gui,
    )
    if not lash_e._workflow_should_continue:
        return None
    logger = lash_e.logger
    c = lash_e.workflow_config

    try:
        lash_e.nr_robot.home_robot_components()
        validate_experiment(c, lash_e)
        # --- RUN STARTS: no raise below (warn and continue; North_Safe handles physical errors) ---
        # From here a raise ends a live experiment. Do the helpful thing where you can
        # (refill, re-plan) and otherwise logger.warning(...) and carry on. Don't re-check
        # volumes North_Safe checks itself, and never treat a target (e.g. "refill below
        # 4 mL") as a limit. software_tests/test_workflow_no_mid_run_raise.py enforces this.
        if c["VALIDATE_LIQUIDS"] or c["VALIDATION_ONLY"]:
            from pipetting_data.embedded_liquid_validations import run_liquid_validations

            # [REPLACE] Build this list from the actual dispense plan. Each item
            # is (source vial, exact liquid registry name, planned volumes in uL).
            # Include every liquid and volume used for vial and well transfers;
            # the helper resolves tips and runs gravimetric checks for each.
            validation_sources = [
                ("source_vial_a", "water", [c["PARAM1"] * 1000 / c["PARAM2"]]),
            ]
            validation_results = run_liquid_validations(
                lash_e, validation_sources, Path("output") / _WORKFLOW_NAME,
            )
            if c["VALIDATION_ONLY"]:
                return {"validation_results": validation_results}
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        mode_tag = "SIMULATION" if lash_e.simulate else "LIVE"
        run_name = f"{timestamp}_{mode_tag}_wells-{c['PARAM2']}"
        output_dir = Path(__file__).resolve().parents[1] / "output" / _WORKFLOW_NAME / run_name
        output_dir.mkdir(parents=True, exist_ok=False)
        # Config, run ID and (live runs) the sample-tracking files are saved with the data.
        lash_e.save_run_info(output_dir)
        logger.info(f"Run output directory: {output_dir}")
        # Save experiment artifacts here, e.g. data.to_csv(output_dir / "measurements.csv").
        logger.info(f"Starting {_WORKFLOW_NAME} workflow")
        logger.info(f"Parameters: param1={c['PARAM1']}, param2={c['PARAM2']}, simulate={lash_e.simulate}")
        _send_workflow_slack(
            lash_e,
            f"{_WORKFLOW_NAME} started | wells={c['PARAM2']} | temperature={c['TARGET_TEMPERATURE']}C",
        )
        # === STEP 1: SETUP ===
        logger.info("Step 1: System setup")

        # Set temperature if needed
        lash_e.temp_controller.set_temp(c["TARGET_TEMPERATURE"])

        # Get a new wellplate
        lash_e.grab_new_wellplate()

        # === STEP 2: SAMPLE PREPARATION ===
        logger.info("Step 2: Sample preparation")

        # [REPLACE] Add your sample preparation steps here, using flows. Examples:
        # Make a substock or dilution: reservoir additions first, then pipetted ones; then vortex.
        # lash_e.nr_robot.create_substock('target_vial', [
        #     {'reservoir': 1, 'volume_mL': 4.0, 'liquid': 'water'},          # pump 1 = water reservoir
        #     {'source_vial': 'source_vial_a', 'volume_mL': c["PARAM1"], 'liquid': 'water'},
        # ], vortex_time=c["VORTEX_TIME"])
        # Top a vial up to a target volume (skips it if less than min_addition_mL is needed):
        # lash_e.nr_robot.refill_vial('source_vial_a', target_volume_mL=6.0, reservoir=1, liquid='water',
        #                             min_addition_mL=0.5)
        # lash_e.nr_robot.vortex_vial('target_vial', c["VORTEX_TIME"])

        # === STEP 3: LIQUID HANDLING ===
        logger.info("Step 3: Liquid handling operations")

        # [REPLACE] Add your liquid handling steps here. Example (flow):
        # lash_e.nr_robot.dispense_from_vial_into_vial(
        #     source_vial_name='source_vial_a',
        #     dest_vial_name='target_vial',
        #     volume=c["PARAM1"],
        #     liquid='water',  # liquids.yaml name: calibrated parameters and the ± uncertainty
        # )

        # === STEP 4: REACTIONS (if applicable) ===
        logger.info("Step 4: Reaction processing")

        # [REPLACE] Add reaction steps if needed
        # Examples:
        # REACTOR_NUM = 0  # only reactor 0 is installed (safe_stop in robot_hardware.yaml)
        # lash_e.nr_robot.move_vial_to_location('target_vial', 'photoreactor_array', 0)
        # lash_e.photoreactor.turn_on_reactor_led(reactor_num=REACTOR_NUM, intensity=100)
        # lash_e.photoreactor.stir_reactor(reactor_num=REACTOR_NUM, rpm=600)
        # from workflows.helpers._planning_markers import mark_wait
        # mark_wait(logger, "reaction", c["REACTION_TIME"])  # log before any deliberate wait
        # if not lash_e.simulate:
        #     time.sleep(c["REACTION_TIME"])
        # lash_e.photoreactor.turn_off_reactor_led(reactor_num=REACTOR_NUM)
        # lash_e.photoreactor.turn_off_stirring(reactor_num=REACTOR_NUM)

        # === STEP 5: WELLPLATE PREPARATION ===
        logger.info("Step 5: Wellplate preparation")

        # [REPLACE] Add your wellplate dispensing logic here
        well_indices = list(range(c["PARAM2"]))  # Use PARAM2 as number of wells
        # dispense_volume = c["PARAM1"] / c["PARAM2"]   # Example calculation

        # Example (flow): one column per source vial, one row per well index, volumes in mL.
        # It stages vials for the small tip, conditions tips where the liquid needs it,
        # groups wells by tip, and ends with no tip held and the vials home.
        # The plan is checked before anything moves: no missing or negative volumes, and each
        # well's total must fit the plate (max_volume_per_well in wellplates.yaml).
        # import pandas as pd
        # plan = pd.DataFrame({"target_vial": [dispense_volume] * c["PARAM2"],
        #                      "water": [0.05] * c["PARAM2"]}, index=well_indices)
        # lash_e.nr_robot.dispense_from_vials_into_wellplate(
        #     plan, liquid={"target_vial": "SDS", "water": "water"})  # one liquids.yaml name per vial
        # Each well's contents and ± are recorded as it is filled (see the module docstring).

        # === STEP 6: MEASUREMENTS ===
        logger.info("Step 6: Measurements")

        # Always call measure_wellplate - Lash_E already returns None instead of
        # a real reading in simulate mode, so this does not need to be skipped.
        data = lash_e.measure_wellplate(c["MEASUREMENT_PROTOCOL_FILE"], well_indices)
        if data is None and lash_e.simulate:
            # [REPLACE] Substitute synthetic data here if downstream analysis
            # needs exercising in simulate mode (see simulate_fluorescence_readout()
            # in workflows/fluorescence_calibration_workflow.py for an example).
            logger.info("Simulate mode: no real measurement data returned")
        elif data is None:
            logger.warning("No measurement data returned; continuing without it")
        else:
            logger.info(f"Measurement data collected for {len(well_indices)} wells")

        # === STEP 7: CLEANUP ===
        logger.info("Step 7: Cleanup")

        # Flows already return their vials home. Only vials you moved yourself (e.g. with
        # move_vial_to_location) need returning; the scheduler's end-of-workflow tidy also
        # returns any vial left away from home and warns about it.
        # lash_e.nr_robot.return_vial_home('target_vial')

        # Turn off equipment
        lash_e.temp_controller.turn_off_heating()
        lash_e.temp_controller.turn_off_stirring()

        # Discard wellplate
        lash_e.discard_used_wellplate()

        logger.info("Workflow completed successfully")
        # Add a completion Slack message only if it reports results beyond "finished".
        return data

    except (Exception, KeyboardInterrupt) as e:
        logger.exception(f"Workflow failed with error: {e}")
        # One cleanup for errors and interrupts: instruments off, track parked (unless it holds
        # a plate), robot cleared, vials home, and a report of anything left for an operator.
        from workflows.helpers.interrupt_cleanup import cleanup_after_keyboard_interrupt
        cleanup_after_keyboard_interrupt(lash_e)
        # The scheduler live runner reports failures; it does not report interrupts.
        if isinstance(e, KeyboardInterrupt):
            _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} interrupted by operator; cleanup attempted, review experiment log")
        raise


if __name__ == "__main__":
    execute()
