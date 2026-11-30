# surfactant_dye_cmc: follow-ups (not started)

Noted 2026-11-30, after the three-dye and measurements.yaml changes. None of these
change what the robot does; they are clean-ups to do when there is time.

## 1. Shared helper for robot housekeeping

About 200 lines of `workflows/surfactant_dye_cmc.py` are not about CMC or dyes:

- topping up a vial before it runs low (water from the reservoir, stocks from refill vials);
- splitting a dispense into groups that one vial fill can cover (`fill_chunks`), topping up
  between groups (e.g. ~24 mL of water from a 7.5 mL vial: ~5 rounds);
- turning plate-reader output into columns and spectra rows.

Move these into `workflows/helpers/` (next to `well_plan.py`) so this file is about the
experiment, and other workflows can use the same code instead of their own copies.

## 2. One way to describe dyes

Configs can describe dyes two ways: `DYE` / `DYE_STOCK_VIAL` / `DYE_STOCK_UM` for one dye, or a
`DYES` list. Always use `DYES` (a one-entry list for one dye) and drop the three single-dye
settings. The coumarin-6 configs get updated once; same plate, same reads.

## 3. Other workflows onto robot_state/measurements.yaml

Only surfactant_dye_cmc reads its protocols from `robot_state/measurements.yaml`. Move the
others (surfactant_grid_ailsa, fluorescence_calibration_workflow, surfactant_grid_adaptive_concentrations,
surfactant_target_samples) over one at a time; the dye table in surfactant_grid_ailsa.py and the
copy in fluorescence_calibration_workflow.py then go.

## Decided against

- Dropping substock reuse across runs (kept).
