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
   them by hand into `TARGET_WELLS`), plus 1-2 water blanks. `TARGET_COMPOSITIONS: random` draws new,
   different recipes every run: each target's total dye is a random multiple of the dispense step in
   `RANDOM_TARGET_TOTAL_UL`, split among the dyes at random. The recipes are logged and saved.
3. **Initial wells.** `INITIAL_WELLS` recipes spread evenly over all possible mixes, shared by all targets.
4. **Read.** Plate to the Cytation (the protocol shakes, then reads absorbance at each dye's peak),
   then back. Only new wells are read. The mean of the blanks is subtracted.
5. **Recommend.** One model (composition -> absorbance at each wavelength) is trained on every
   well. The unfinished target with the worst best match so far is chosen (ties take turns), and
   the model proposes `BATCH_SIZE` new recipes for it.
6. Dispense, read, repeat until every target is done or the plate is full.
7. **Finish.** Optional re-read of the targets (drift check only). Then one Cytation imaging read
   (`IMAGE_PROTOCOL_FILE`, color bright field, ~1 min) of the targets, blanks and each target's
   `IMAGE_TOP_N` closest wells by absorbance, all at the same time. The **camera picks** each target's
   final well among those candidates (see below). Results files, plot, image figure, Slack summary.

**Camera pick.** Each image is divided by its recorded exposure (shutter x gain), then by the
smoothed mean of the blank wells' images from the same read (removes the bright-center lighting and
the camera's color balance). Camera absorbance per channel = -log10(median transmittance); the
median ignores small debris and fibers. The picked well has the smallest distance to the target in
camera absorbance (R, G, B). Measuring targets and candidates together avoids the drift between a
target read at the start and a match read later. Without images (imaging off, simulation, or images
not found or not correctable) the absorbance best is the pick, and `pick_method` says why. "Matched"
still means the search reached `MATCH_THRESHOLD_AU` by absorbance.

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
| `MAKE_TARGETS`, `TARGET_COMPOSITIONS` | true; random | robot makes the targets from these (uL per dye), or `random` |
| `RANDOM_TARGET_TOTAL_UL`, `RANDOM_TARGET_SEED` | [40, 80]; null | random targets: total dye range; seed (null = new every run) |
| `BLANK_WELLS` | E1, F1 | water blanks (1-2) |
| `WELL_VOLUME_UL`, `DISPENSE_STEP_UL` | 250, 5 | well volume, dye step |
| `INITIAL_WELLS`, `BATCH_SIZE` | 8, 4 | first spread-out wells; wells per round |
| `MATCH_THRESHOLD_AU`, `MAX_SEARCH_WELLS` | 0.05, 22 | stop rules per target |
| `REREAD_TARGETS` | at_end | never / each_round / at_end (drift check) |
| `EXPLORATION_BETA` | 1.0 | how much the optimizer explores |
| `IMAGE_PROTOCOL_FILE`, `IMAGE_TOP_N` | `C:\Protocols\Color_Matching_Image_96.prt`; 3 | final imaging protocol (null = off); candidates imaged per target |
| `MEASUREMENT_PROTOCOL_FILE` | `C:\Protocols\Color_Matching_Peaks_96.prt` | shake + absorbance at the wavelengths (to be made) |
| `WATER_VIAL`, `WATER_RESERVOIR`, `WATER_VIAL_FILL_ML`, `VIAL_DEAD_ML` | water, 1, 7.0, 2.0 | water refills; volume never drawn |
| `SIM_ABS_PER_UL`, `SIM_NOISE_AU` | made up | simulation only: fake absorbance per uL of dye, noise |

## Outputs (`output/color_matching_bo/<time>_<mode>_targets-<N>/`)

- `wells.csv`: one row per well: well, type (target/blank/sample), uL of each dye and water, raw and
  blank-subtracted absorbance per wavelength, target aimed at, round, distance to that target, and
  distance to every target (`dist_T1` ...); for imaged wells, camera absorbance (`cam_abs_R/G/B`) and
  camera distance to every target (`cam_dist_T1` ...).
- `targets_summary.csv`: per target: target recipe, picked well and recipe, its absorbance and camera
  distances, `pick_method`, the absorbance best well, matched / not matched, wells aimed.
- `image_figure.png`: corrected images, one row per target: target, picked well, and the absorbance
  best when it differs.
- `images/`: corrected PNG per imaged well, `camera_reads.csv` (camera absorbance, shutter, gain and
  LED per channel), `source_folder.txt` (where Gen5 saved the raw TIFFs, ~24 MB per well; not copied).
- `best_distance.png`: best distance per target vs sample wells measured, with the threshold.
- `target_rereads.csv`: target re-reads and their drift; `distance_history.csv`; `raw_*.csv` (live reads);
  run config and sample-tracking files.
- Slack (live runs only): parameters at the start, one line per round, and a summary with the plot
  and the image figure.

## Simulation

The reader returns no data in simulation, so absorbances are made up from each well's recipe
(`SIM_ABS_PER_UL`, plus noise). A live run with no reader data stops with an error. The imaging step
still moves the plate in simulation but makes no images; the absorbance best is the pick.

## Before a real run

- Make the Cytation protocol (shake, then absorbance at the dye peaks) and set `MEASUREMENT_PROTOCOL_FILE`.
- Scan each dye stock once to confirm the peak wavelengths (427 / 504 / 630 nm are guesses).
- Check that 250 uL of a pure dye stock stays in the reader's range; dilute the stocks if not.
- Register the dye stocks (Stocks tab) and set their `stock_id` in the vial file; check vial positions and volumes.
- Targets are random by default; list recipes in `TARGET_COMPOSITIONS` to fix them (or set
  `MAKE_TARGETS: false` and load the targets by hand).
