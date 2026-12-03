# Adaptive CMC recommender (2026-12-01, built)

The background, literature and simulation behind every number here are in
`Master Surfactants\Papers\_REVIEW_polymer_CMC_assay.md` (scripts in `Master Surfactants\CMC\adaptive_sim\`).

## Shape
`recommenders/cmc_window.py`. No robot code, units-agnostic. Data in → suggestions out.

- `round1_levels(top, n=12, decades=5)`
  - log-spaced from `top` down `10**decades`, no guess
  - with an optional guess: guess/100 to guess×30
- `recommend(data, conc, signal, direction, top, levels=12)` returns:
  - `levels`: suggested concentrations (0 is added by the workflow)
  - `decision`: `found` / `near_top` / `none`
  - `fit`: midpoint, onset, width, and their uncertainties
  - `warnings`: list of strings
  - `plot`: saved round-1 fit

## Rules (each one decided and tested; see the review file)
| # | Rule | Default |
|---|---|---|
| 1 | Window | ±(round-1 step + 3.5 × fitted width), at least 2× each side, top end ×3 further (dye offsets). Packed (focus 2) if half-width < 0.5 decade, else spread (focus 1). Clipped to `top`. |
| 2 | Data used | The first round-1 read only (first pass). |
| 3 | "Found" | change ≥ 5 × scatter around the fit, in `direction`, and ≥ 2 wells on each side of the midpoint. |
| 4 | Near top | Not found, but the top well has moved by > 5 × the scatter of the other wells in `direction` → levels evenly over top/10 … top. Warn "CMC near top of range, use a more concentrated stock" whenever the 95% point of the fit lies above `top`. |
| 5 | Nothing found | Levels log-spaced over the full round-1 range. Warn "no transition found in round 1". |
| 6 | Poor fit | Flag when the scatter around the fit is > 3.5 x the pooled replicate scatter (good 11-30 SDS fits reach 2.7x; a two-step curve ~25x). Written to fit_checks.csv after the run. |

Fit: 4-parameter sigmoid in log concentration (same as the simulation). Report the midpoint as the main CMC, with onset and width alongside.

## Workflow (`surfactant_dye_cmc.py`)
- Round 1 = batch 1: one dye (config setting, default pyrene), 12 wells, single replicates, schedule `[0]`.
- Round 2 = batch 2: a block whose levels come from the recommender. Every dye, 13 levels (including 0) × 2 replicates, plus 2 dye-free blanks per dye. Normal read schedule.
- `extra_block_targets(c, batch, results)` calls `recommend()` and returns target rows.
- `round2_recommendation.yaml` and the plot are saved in the run folder.
- Direction per dye comes from `measurements.yaml` (pyrene ratio down; coumarin-6 and Nile red up).

## Tests
- The recommender alone: SDS-like, broad, near top, flat. These replace the scratch simulation and call the real code.
- Check the near-top rule's false-trigger rate on flat data (not yet checked).
- Workflow in simulate mode: plans round 2 from simulated round-1 data, and the old configs plan the same plate as before.

## Later
- Wait for more round-1 reads when the first shows no clear transition; read round 1 again during round 2.
- More fit models (two steps, no plateau) once real polymer data shows them.

## Built (2026-12-01)
- Config: `workflow_configs/surfactant_dye_cmc_adaptive.yaml`; scheduler list `scheduler/config_lists/surfactant_dye_cmc_adaptive.yaml`; vials: the real deck file `status/surfactant_dye_cmc_3dye_vials.csv` (shared with the 3-dye config, so recorded substocks are reused).
- New block keys: `surfactant_from_top`, `surfactant_from_round`, `dyes`. `SURFACTANT_CMC_MM` may be null when no block uses it.
- Run folder: `round2_recommendation.yaml`, `round2_from_round1.png`, `fit_checks.csv`.
- READS: intensity and fluorescence spectra (as the 3-dye config). Round 2 is decided from intensity only.
- Planner fix (`well_plan.refill_level`): a dilute substock (e.g. 23x, where a 200 uL parent top-up brings 4.6 mL) is topped up from lower down, and drawn down well by well first (`draw_down_chunks`). Before, round 2 could stop with "overfills an 8 mL vial". This only changes cases that used to fail.
- Checked with the 11-30 noise (Master Surfactants/CMC/adaptive_sim/real_recommender.py), using the real recommender:
  - Flat pyrene round 1 never triggered "found" or "near top" falsely (0.1% found, 0% near top in 1000 plates). Coumarin-6: 1.5% near top.
  - CMC within 25%: 100% / 98% / 92% / 79% for 1.4x / 10x / 30x / 100x wide transitions.
  - SDS with a 10–20 mM stock: 100%, via near top.
- Simulated end-to-end run (scheduler simulation session) completed: round 1 found, round 2 planned and read, analysis and fit checks written.
- Substocks (automatic in adaptive runs, `adaptive_cover`): round 1 makes surfactant substocks that reach ANY level of its range with 40-195 uL (`well_plan._cover_range`, spaced ~4.9x apart): 7 for SDS, and round 2 never needs a new one (checked over 160 CMC/width cases). Fixed runs plan as before (fewest substocks for their known levels).
- Round 2 is clipped to round 1's range at the bottom too (as at the top). Cost in the simulation: CMC within 25% 79% -> 77% at 100x-wide transitions only.
- Uses the real deck file (shared with the 3-dye config), so the 3-dye run's recorded substocks are reused (within 72 h). On the 2026-12-01 deck: 6 reused, 8 new; 8 empty vials added to the deck file (slots 21-23, 27-31). ethanol_refill must hold ~14 mL for the new dye substocks (the start-up check stops the run otherwise).
- Every substock (not only dilute ones) is drawn down to its refill level before a top-up, with chunks sized from the vial's actual volume (`draw_down_chunks`). Before, a part-full (reused) substock could be topped up early and overfill.
