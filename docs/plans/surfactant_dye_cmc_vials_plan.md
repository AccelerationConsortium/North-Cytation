# Dye CMC in vials: plan

Draft, 2026-12-10. A new workflow, `workflows/surfactant_dye_cmc_vials.py`, next to
`surfactant_dye_cmc.py` (which stays as it is). It reuses that file's functions for
reads, refills, substock reuse and CMC fitting.

## The experiment

Each condition is made once, in its own vial. Replicates are wells drawn from that
vial. Wells are drawn again at later times, and every well already on the plate is
re-read each time.

At each time point this gives two kinds of well:

- **fresh**: just drawn from the capped vial. The sample has aged, but not evaporated.
- **on plate**: drawn earlier and left open on the plate. The sample has aged and evaporated.

The difference between them is the evaporation effect.

## First run (defaults)

| | |
|---|---|
| Conditions | 12 vials, one dye, 12 SDS levels (0 plus 11 around the CMC) |
| Replicates | 2 wells per vial per time point |
| Time points | 0, 1, 2, 4 h (a new draw at each) |
| Wells | 12 x 2 x 4 = 96 (the full plate) |
| Reads | t = 0: 24 wells; 1 h: 48; 2 h: 72; 4 h: 96 |
| Vial volume | 3 mL (8 draws of 200 uL = 1.6 mL, plus reserve) |
| Dye | 10 uL of dye stock per vial (300 uM stock gives 1 uM in 3 mL); little ethanol to dry |
| Well positions | random over the whole plate, so edge wells are not tied to one time point |
| Well volume | 200 uL, one dose; the robot picks the large tip itself (the small tip can't hold 200 uL plus its air gap) |
| Shaking | whole plate before every read (same plate, so all wells get it) |
| Blanks | none: the 0 mM SDS vial is the baseline for the fit |

Vials: 12 condition vials plus the stocks, water, ethanol and substocks used today.
The 8 mL rack has 48 slots; about 34 are free.

## Steps

1. **Plan the vials.** The well planner (`helpers/well_plan.py`) works out SDS
   sources and substocks with the vial as the "well": TOTAL_VOLUME_UL = 3000, and
   transfer limits for vials instead of wells.
2. **Dye into each vial** (dye stock, pipetted with a small tip).
3. **Let the ethanol evaporate, one vial at a time in clamp_2** (decided 2026-12-10):
   uncap in clamp_2, wait DYE_DRY_MINUTES holding the cap, recap, return home, next
   vial. No scale at clamp_2, so DYE_DRY_MINUTES is a config value, measured once
   beforehand. Before the first run: teach `clamp_2_cap` and test uncap/recap at
   clamp_2 on hardware (`secondary_clamp_plan.md`).
4. **SDS and water into each vial**, then vortex. Water comes from the reservoir,
   as for substocks. `create_substock` is called twice per vial (dye, then SDS +
   water), because it always adds reservoir water first.
5. **At each time point:** vortex each vial, draw 2 wells from it, then read
   every well on the plate. Record each well's actual fill time and each read's
   time, so ages are exact, not just the nominal time point.
6. **Analysis:** fit a CMC per time point for the fresh wells, and per time point
   for each earlier draw left on the plate. Output: CMC (and signal) against time,
   fresh against on plate.

## Open questions

- **Drying time.** Rough estimate (diffusion out of an 8 mL vial, still air): about
  0.3 uL/min, so 10 uL takes about 30 min and 12 vials about 6 h. Measure one vial
  (e.g. weigh before and after in the main clamp) to set DYE_DRY_MINUTES.
- Wait between vortexing the vial and t = 0, for the dye to redissolve from the glass?
  Default: none.
- Adaptive: not in the first run. A second round would mean a new set of vials.
