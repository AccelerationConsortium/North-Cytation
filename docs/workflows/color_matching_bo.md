# color_matching_bo: color matching with food dyes by Bayesian optimization

Finds the mix of food dyes (default red, yellow, blue) and water that reproduces each of several
target colors, using one 96-well plate per campaign. Spec agreed with Owen, 2026-12-01.

Files: `workflows/color_matching_bo.py` (workflow), `recommenders/color_matching_bo_recommender.py`
(optimizer), `workflow_configs/color_matching_bo.yaml` (settings), `workflow_configs/color_matching_bo_vials.csv`
(vials), `software_tests/test_color_matching_bo.py` (tests).

## What it does

1. **Setup check.** Targets + blanks + initial wells fit the plate (96); the fixed recipes (targets,
   when the robot makes them, and the initial wells) fit the well and use whole dispense steps.
2. **Targets and blanks.** The robot makes the targets from `TARGET_COMPOSITIONS` (or a person loads
   them by hand into `TARGET_WELLS`), plus 1-2 water blanks.
3. **Initial wells.** `INITIAL_WELLS` recipes spread evenly over all possible mixes, shared by all targets.
4. **Read.** Plate to the Cytation (the protocol shakes, then reads absorbance at each dye's peak),
   then back. Only new wells are read. The mean of the blanks is subtracted.
5. **Recommend.** One model (composition -> absorbance at each wavelength) is trained on every
   well. The unfinished target with the worst best match so far is chosen (ties take turns), and
   the model proposes `BATCH_SIZE` new recipes for it.
6. Dispense, read, repeat until every target is done or the plate is full.
7. **Finish.** Optional re-read of the targets (drift check only), results files, plot, Slack summary.

Every well holds `WELL_VOLUME_UL`; each dye volume is a multiple of `DISPENSE_STEP_UL` (0, 5, 10 ... uL)
and water makes up the rest. The match score is the Euclidean distance between a well's and a
target's blank-subtracted absorbances. A target is **matched** when its best distance is below
`MATCH_THRESHOLD_AU`; it is **given up** after `MAX_SEARCH_WELLS` wells aimed at it. The target
recipes are never shown to the optimizer.

Optimizer: one Gaussian process per wavelength (linear + smooth kernel; Beer-Lambert is nearly
linear). For the chosen target it ranks every grid recipe by `distance - EXPLORATION_BETA x uncertainty`
and picks the batch one at a time, treating earlier picks as measured at their predicted value.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `DYES` | red 504 nm, yellow 427 nm, blue 630 nm | name, vial, peak wavelength, liquid per dye (any number) |
| `WAVELENGTHS_NM` | null (= dye peaks) | wavelengths compared |
| `N_TARGETS`, `TARGET_WELLS` | 4: A1, B1, C1, D1 | target wells |
| `MAKE_TARGETS`, `TARGET_COMPOSITIONS` | true; 4 made-up recipes | robot makes the targets from these (uL per dye) |
| `BLANK_WELLS` | E1, F1 | water blanks (1-2) |
| `WELL_VOLUME_UL`, `DISPENSE_STEP_UL` | 250, 5 | well volume, dye step |
| `INITIAL_WELLS`, `BATCH_SIZE` | 8, 4 | first spread-out wells; wells per round |
| `MATCH_THRESHOLD_AU`, `MAX_SEARCH_WELLS` | 0.05, 22 | stop rules per target |
| `REREAD_TARGETS` | at_end | never / each_round / at_end (drift check) |
| `EXPLORATION_BETA` | 1.0 | how much the optimizer explores |
| `MEASUREMENT_PROTOCOL_FILE` | `C:\Protocols\Color_Matching_Peaks_96.prt` | shake + absorbance at the wavelengths (to be made) |
| `WATER_VIAL`, `WATER_RESERVOIR`, `WATER_VIAL_FILL_ML`, `VIAL_DEAD_ML` | water, 1, 7.0, 2.0 | water refills; volume never drawn |
| `SIM_ABS_PER_UL`, `SIM_NOISE_AU` | made up | simulation only: fake absorbance per uL of dye, noise |

## Outputs (`output/color_matching_bo/<time>_<mode>_targets-<N>/`)

- `wells.csv`: one row per well: well, type (target/blank/sample), uL of each dye and water, raw and
  blank-subtracted absorbance per wavelength, target aimed at, round, distance to that target, and
  distance to every target (`dist_T1` ...).
- `targets_summary.csv`: per target: best well, recipe, distance, matched / not matched, wells aimed.
- `best_distance.png`: best distance per target vs sample wells measured, with the threshold.
- `target_rereads.csv`: target re-reads and their drift; `distance_history.csv`; `raw_*.csv` (live reads);
  run config and sample-tracking files.
- Slack (live runs only): parameters at the start, one line per round, and a summary with the plot.

## Simulation

The reader returns no data in simulation, so absorbances are made up from each well's recipe
(`SIM_ABS_PER_UL`, plus noise). A live run with no reader data stops with an error.

## Before a real run

- Make the Cytation protocol (shake, then absorbance at the dye peaks) and set `MEASUREMENT_PROTOCOL_FILE`.
- Scan each dye stock once to confirm the peak wavelengths (427 / 504 / 630 nm are guesses).
- Check that 250 uL of a pure dye stock stays in the reader's range; dilute the stocks if not.
- Register the dye stocks (Stocks tab) and set their `stock_id` in the vial file; check vial positions and volumes.
- Replace the made-up `TARGET_COMPOSITIONS` (or set `MAKE_TARGETS: false` and load the targets by hand).
