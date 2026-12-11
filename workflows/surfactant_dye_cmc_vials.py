"""
Dye CMC in vials: each condition is made once, in its own vial; replicates are wells
drawn from that vial, again at every draw time, and every well already on the plate is
re-read each time.

Plan: docs/plans/surfactant_dye_cmc_vials_plan.md

At each read there are two kinds of well:
  fresh     - just drawn from the capped vial (the sample has aged, not evaporated)
  on plate  - drawn at an earlier time and left open on the plate (aged and evaporated)
The CMC fitted to each shows what evaporation changes.

Steps:
1. Plan (no hardware): one target per vial (SURFACTANT_MM x one dye at DYE_UM, over
   VIAL_VOLUME_UL). workflows/helpers/well_plan.py picks the dye and surfactant sources and
   any substocks, with the vial as the "well". Wells: REPLICATE_WELLS per vial per draw
   time, at random positions over the whole plate.
2. Make the substocks (create_substock, as in surfactant_dye_cmc).
3. Each vial: DYE_VOLUME_UL of dye solution, then leave_vial_open in DRY_CLAMP for
   DYE_DRY_MINUTES (the arm holds the cap, so one vial at a time), recap.
4. Each vial: reservoir water and surfactant (create_substock, which vortexes it at the
   end and helps the dried dye back into solution). The time this finishes is the vial's
   made_at; t = 0 is when the last vial is made.
5. New plate. At each DRAW_TIMES_MIN: per vial, vortex, then fill its wells for this draw
   (the fill time is recorded per vial); then shake and read every well on the plate.
6. Discard the plate; fit a CMC per (draw time, read) and plot CMC against sample age.

Reuses surfactant_dye_cmc for planning rules, refills, reads and fits.
"""
import sys
sys.path.append("../utoronto_demo")  # Always first, before any local imports

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from workflows import surfactant_dye_cmc as base
from workflows.helpers import measurements
from workflows.helpers.well_plan import plan_wells

_WORKFLOW_NAME = Path(__file__).stem

# ----------------------------------------------------------------------------
# Usually changed
# ----------------------------------------------------------------------------
SIMULATE = True
INPUT_VIAL_STATUS_FILE = "status/surfactant_dye_cmc_vials_layout.csv"
SURFACTANT = "SDS"                  # liquids.yaml name
SURFACTANT_STOCK_VIAL = "SDS_stock"
SURFACTANT_REFILL_VIAL = "SDS_refill"
SURFACTANT_CMC_MM = 8.6             # a guess; only used to start the fit (null: from the data)
# One vial per level (final concentration in the vial, mM), in the same order as CONDITION_VIALS.
SURFACTANT_MM = [0.0, 2.0, 4.0, 6.0, 7.0, 7.5, 8.0, 8.5, 9.0, 10.0, 12.0, 16.0]
CONDITION_VIALS = [f"cmc_vial_{i}" for i in range(1, 13)]
DYES = [{"dye": "coumarin-6", "stock_vial": "coumarin6_stock"}]   # one dye
DYE_UM = 1.0                        # final dye concentration in every vial
DYE_DRY_MINUTES = 30.0              # how long each vial stands open for its ethanol to evaporate
DRY_CLAMP = "clamp_2"               # clamp_2 needs its recap pose taught first (clamp_2_cap)
DRAW_TIMES_MIN = [0, 60, 120, 240]  # minutes after the last vial is made
REPLICATE_WELLS = 2                 # wells per vial at each draw time
READS = ["intensity", "absorbance"] # at every read (robot_state/measurements.yaml)

# ----------------------------------------------------------------------------
# Rarely changed
# ----------------------------------------------------------------------------
WELLPLATE_TYPE = "96 WELL PLATE"
VIAL_VOLUME_UL = 3000.0             # in each condition vial (water + surfactant; the dye solvent evaporates)
DYE_VOLUME_UL = 10.0                # dye solution per vial (the planner makes a dye substock if the stock is too strong)
WELL_VOLUME_UL = 200.0              # per well, one draw (above the small tip's range: the large tip is used)
DYE_SOLVENT = "ethanol"
DYE_SOLVENT_VIAL = "ethanol"
SOLVENT_REFILL_VIAL = "ethanol_refill"
WATER_VIAL = "water"
SHAKE_SECONDS = 300                 # before every read (the whole plate; 0 = no shake)
VORTEX_SECONDS = 10                 # each vial before it is drawn from
RANDOMIZATION_SEED = 42
VIAL_MIN_TRANSFER_UL = 100.0        # smallest surfactant transfer into a vial (smaller levels get a substock)
VIAL_MAX_TRANSFER_UL = 1500.0       # largest (keeps each draw well inside a 6 mL substock)
VIAL_RESERVE_ML = 0.5               # left in each condition vial after its last draw

_CONFIG_KEYS = [
    "SIMULATE", "INPUT_VIAL_STATUS_FILE",
    "SURFACTANT", "SURFACTANT_STOCK_VIAL", "SURFACTANT_REFILL_VIAL", "SURFACTANT_CMC_MM",
    "SURFACTANT_MM", "CONDITION_VIALS", "DYES", "DYE_UM", "DYE_DRY_MINUTES", "DRY_CLAMP",
    "DRAW_TIMES_MIN", "REPLICATE_WELLS", "READS",
    "WELLPLATE_TYPE", "VIAL_VOLUME_UL", "DYE_VOLUME_UL", "WELL_VOLUME_UL",
    "DYE_SOLVENT", "DYE_SOLVENT_VIAL", "SOLVENT_REFILL_VIAL", "WATER_VIAL",
    "SHAKE_SECONDS", "VORTEX_SECONDS", "RANDOMIZATION_SEED",
    "VIAL_MIN_TRANSFER_UL", "VIAL_MAX_TRANSFER_UL", "VIAL_RESERVE_ML",
]

_CONFIG_DOCS = {
    "SIMULATE": {"description": "Run without hardware; the scheduler sets this per job.",
                 "unit": None, "affects": []},
    "INPUT_VIAL_STATUS_FILE": {"description": "Vial layout CSV (repository-relative) for this run.",
                               "unit": None, "affects": ["vials", "liquids"], "shares": "vial_layout"},
    "SURFACTANT": {"description": "Surfactant liquid name (liquids.yaml) and substock name prefix.",
                   "unit": None, "affects": ["liquids"], "ask": True},
    "SURFACTANT_STOCK_VIAL": {"description": "Vial holding the surfactant stock (concentration from status/stocks.csv).",
                              "unit": None, "affects": ["vials"]},
    "SURFACTANT_REFILL_VIAL": {"description": "Vial(s) of the same stock that top up SURFACTANT_STOCK_VIAL, used in order.",
                               "unit": None, "affects": ["vials", "liquids"]},
    "SURFACTANT_CMC_MM": {"description": "Expected CMC, only used to start the fit (null: start from the sigmoid midpoint).",
                          "unit": "mM", "affects": [], "ask": True},
    "SURFACTANT_MM": {"description": "Surfactant level of each condition vial (final, mM), in CONDITION_VIALS order.",
                      "unit": "mM", "affects": ["liquids", "vials", "tips", "duration"], "ask": True,
                      "effect": "wells = levels x REPLICATE_WELLS x draw times"},
    "CONDITION_VIALS": {"description": "One empty capped 8 mL vial per SURFACTANT_MM level, in the same order.",
                        "unit": None, "affects": ["vials"]},
    "DYES": {"description": "The dye, one entry: {dye, stock_vial}; dye name as in robot_state/measurements.yaml. "
                            "Stock concentration from status/stocks.csv.",
             "unit": None, "affects": ["vials", "liquids"], "shares": "dye"},
    "DYE_UM": {"description": "Final dye concentration in every vial.", "unit": "uM", "affects": ["liquids"]},
    "DYE_DRY_MINUTES": {"description": "Time each vial stands open in DRY_CLAMP for the dye solvent to evaporate; "
                                       "the vials dry one after another.",
                        "unit": "min", "affects": ["duration"], "ask": True,
                        "effect": "adds this x number of vials before the first draw"},
    "DRY_CLAMP": {"description": "Clamp the vials dry in: clamp_2 (needs its recap pose, clamp_2_cap, taught) or clamp.",
                  "unit": None, "choices": ["clamp_2", "clamp"], "affects": []},
    "DRAW_TIMES_MIN": {"description": "When wells are drawn from the vials (minutes after the last vial is made); "
                                      "every well on the plate is read after each draw.",
                       "unit": "min", "affects": ["duration", "tips"], "ask": True},
    "REPLICATE_WELLS": {"description": "Wells drawn from each vial at each draw time.", "unit": None,
                        "affects": ["tips", "liquids"]},
    "READS": {"description": "Reads at every read time (robot_state/measurements.yaml): intensity, absorbance, "
                             "spectra, or a protocol entry's name.",
              "unit": None, "affects": ["duration"]},
    "WELLPLATE_TYPE": {"description": "Plate type (robot_state/wellplates.yaml).", "unit": None,
                       "choices": ["96 WELL PLATE", "48 WELL PLATE", "24 WELL PLATE"],
                       "affects": ["plates"], "shares": "plate_type"},
    "VIAL_VOLUME_UL": {"description": "Water + surfactant in each condition vial (the dye solvent evaporates first).",
                       "unit": "uL", "affects": ["liquids"]},
    "DYE_VOLUME_UL": {"description": "Dye solution added to each vial; a dye substock is made if the stock is too strong.",
                      "unit": "uL", "affects": ["liquids", "vials", "duration"]},
    "WELL_VOLUME_UL": {"description": "Volume of each well (one draw from its vial).", "unit": "uL",
                       "affects": ["liquids", "tips"]},
    "DYE_SOLVENT": {"description": "Dye solvent liquid name (liquids.yaml).", "unit": None, "affects": ["liquids"]},
    "DYE_SOLVENT_VIAL": {"description": "Pure dye-solvent vial (dye substock diluent).", "unit": None,
                         "affects": ["vials"]},
    "SOLVENT_REFILL_VIAL": {"description": "Large vial(s) of pure dye solvent, used in order.", "unit": None,
                            "affects": ["vials"]},
    "WATER_VIAL": {"description": "Water vial the planner counts on (vials and substocks get reservoir water).",
                   "unit": None, "affects": ["vials"]},
    "SHAKE_SECONDS": {"description": "Shake the whole plate before every read (0 = no shake).", "unit": "s",
                      "affects": ["duration"]},
    "VORTEX_SECONDS": {"description": "Vortex time for each vial before it is drawn from, and for each vial and substock made.",
                       "unit": "s", "affects": ["duration"]},
    "RANDOMIZATION_SEED": {"description": "Seed for the random well positions.", "unit": None, "affects": []},
    "VIAL_MIN_TRANSFER_UL": {"description": "Smallest surfactant transfer into a vial; lower levels get a substock.",
                             "unit": "uL", "affects": ["vials", "liquids"]},
    "VIAL_MAX_TRANSFER_UL": {"description": "Largest surfactant transfer into a vial.", "unit": "uL",
                             "affects": ["vials", "liquids"]},
    "VIAL_RESERVE_ML": {"description": "Left in each condition vial after its last draw.", "unit": "mL",
                        "affects": ["liquids"]},
}

# Substocks this workflow makes: <SURFACTANT>_sub_<n>, dye_sub_<n>.
_PRODUCT_VIALS = ["*_sub_[0-9]*"]
_CLAMPS = ("clamp", "clamp_2")


# ============================================================================
# PLAN (no hardware)
# ============================================================================

def validate_config(c):
    """Refuse a config that cannot run, before anything moves."""
    if len(c["DYES"]) != 1:
        raise ValueError("DYES: give exactly one dye")
    if len(c["SURFACTANT_MM"]) != len(c["CONDITION_VIALS"]):
        raise ValueError(f"SURFACTANT_MM has {len(c['SURFACTANT_MM'])} levels but CONDITION_VIALS has "
                         f"{len(c['CONDITION_VIALS'])} vials; give one vial per level")
    if len(set(c["CONDITION_VIALS"])) != len(c["CONDITION_VIALS"]):
        raise ValueError("CONDITION_VIALS: each vial once")
    if any(float(s) < 0 for s in c["SURFACTANT_MM"]):
        raise ValueError("SURFACTANT_MM: levels must be >= 0")
    times = [float(t) for t in c["DRAW_TIMES_MIN"]]
    if not times or times[0] < 0 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("DRAW_TIMES_MIN: increasing times, the first >= 0")
    if int(c["REPLICATE_WELLS"]) != c["REPLICATE_WELLS"] or c["REPLICATE_WELLS"] < 1:
        raise ValueError("REPLICATE_WELLS: a whole number >= 1")
    if c["DRY_CLAMP"] not in _CLAMPS:
        raise ValueError(f"DRY_CLAMP: one of {', '.join(_CLAMPS)}")
    if c["DYE_DRY_MINUTES"] is None or c["DYE_DRY_MINUTES"] < 0:
        raise ValueError("DYE_DRY_MINUTES: >= 0")
    if c["DYE_UM"] <= 0:
        raise ValueError("DYE_UM: > 0 (every vial has dye)")
    if not 0 < c["DYE_VOLUME_UL"] < c["VIAL_VOLUME_UL"]:
        raise ValueError("DYE_VOLUME_UL: more than 0 and less than VIAL_VOLUME_UL")
    layout = base.plate_layout(c["WELLPLATE_TYPE"])
    wells = len(c["CONDITION_VIALS"]) * int(c["REPLICATE_WELLS"]) * len(times)
    if wells > layout["wells"]:
        raise ValueError(f"{wells} wells needed (vials x REPLICATE_WELLS x draw times), the plate has {layout['wells']}")
    if not 0 < c["WELL_VOLUME_UL"] <= layout["max_ul"]:
        raise ValueError(f"WELL_VOLUME_UL: more than 0 and at most {layout['max_ul']:g} uL for this plate")
    drawn_ml = int(c["REPLICATE_WELLS"]) * len(times) * c["WELL_VOLUME_UL"] / 1000
    if drawn_ml + c["VIAL_RESERVE_ML"] > c["VIAL_VOLUME_UL"] / 1000 + 1e-9:
        raise ValueError(f"Each vial gives {drawn_ml:.2f} mL of wells + {c['VIAL_RESERVE_ML']:g} mL reserve, "
                         f"more than VIAL_VOLUME_UL ({c['VIAL_VOLUME_UL']:g} uL)")
    if c["VIAL_VOLUME_UL"] / 1000 > base._VIAL_CAPACITY_ML:
        raise ValueError(f"VIAL_VOLUME_UL: at most {base._VIAL_CAPACITY_ML:g} mL (8 mL vials)")
    if not 0 < c["VIAL_MIN_TRANSFER_UL"] < c["VIAL_MAX_TRANSFER_UL"]:
        raise ValueError("VIAL_MIN_TRANSFER_UL must be above 0 and below VIAL_MAX_TRANSFER_UL")
    if c["SHAKE_SECONDS"] is not None and c["SHAKE_SECONDS"] < 0:
        raise ValueError("SHAKE_SECONDS: >= 0")


def vial_rules(c):
    """well_plan rules with the condition vial as the "well" (the dye solvent evaporates,
    so water + surfactant fill VIAL_VOLUME_UL)."""
    rules = base.planning_rules(dict(c, TOTAL_VOLUME_UL=c["VIAL_VOLUME_UL"], DYE_SOLVENT_EVAPORATES=True))
    rules.update(total_ul=float(c["VIAL_VOLUME_UL"]), dye_ul=float(c["DYE_VOLUME_UL"]),
                 dye_solvent_evaporates=True, well_min_ul=float(c["VIAL_MIN_TRANSFER_UL"]),
                 well_max_ul=float(c["VIAL_MAX_TRANSFER_UL"]), preferred_min_ul={})
    return rules


def vial_targets(c):
    """One row per condition vial."""
    dye = c["DYES"][0]["dye"]
    return pd.DataFrame([dict(vial=v, block="cmc", matrix="water", surfactant_mM=float(s),
                              dye_uM=float(c["DYE_UM"]), dye=dye)
                         for v, s in zip(c["CONDITION_VIALS"], c["SURFACTANT_MM"])])


def assign_draw_wells(c, rng):
    """Every well of the run: (vial, draw number, replicate) at a random free position."""
    layout = base.plate_layout(c["WELLPLATE_TYPE"])
    rows = [dict(vial=v, draw=k, draw_min=float(t), replicate=r + 1)
            for k, t in enumerate(c["DRAW_TIMES_MIN"], start=1)
            for v in c["CONDITION_VIALS"] for r in range(int(c["REPLICATE_WELLS"]))]
    positions = rng.permutation(layout["wells"])[:len(rows)]
    wells = pd.DataFrame(rows)
    wells["well_index"] = [int(i) for i in positions]
    wells["well_position"] = wells.well_index.map(lambda i: base.well_position(i, layout["columns"]))
    return wells


def build_plan(config):
    """Plan the vials, substocks and wells without hardware.
    Returns dict(vials, recipes, sources, wells) (sources: {1: planner sources}, as base.check_vials reads)."""
    c = base.resolve_stocks(config)
    validate_config(c)
    vials, sources, recipes = plan_wells(vial_targets(c), vial_rules(c))
    wells = assign_draw_wells(c, np.random.default_rng(c["RANDOMIZATION_SEED"]))
    keep = ["vial", "block", "matrix", "dye", "surfactant_mM", "dye_uM"]
    wells = wells.merge(vials[keep], on="vial", how="left", validate="many_to_one")
    return dict(vials=vials, recipes=recipes, sources={1: sources}, wells=wells)


def check_condition_vials(c, inventory):
    """Condition vials exist, start empty, and are capped 8 mL vials (so they can be moved and opened)."""
    missing = [v for v in c["CONDITION_VIALS"] if v not in inventory.index]
    if missing:
        raise ValueError(f"Add these vials to {c['INPUT_VIAL_STATUS_FILE']}: {', '.join(missing)}")
    for v in c["CONDITION_VIALS"]:
        row = inventory.loc[v]
        if row["vial_volume"] > 0.05:
            raise ValueError(f"Condition vial {v} must start empty (has {row['vial_volume']:.2f} mL)")
        if not (bool(row["capped"]) and row["vial_type"] == "8_mL"):
            raise ValueError(f"Condition vial {v} must be a capped 8 mL vial")


# ============================================================================
# ROBOT STEPS
# ============================================================================

def _liquid(c, surfactant_mM):
    return c["SURFACTANT"] if surfactant_mM > 0 else "water"


def add_dye_and_dry(lash_e, c, vials, table):
    """Each vial: its dye solution, then open in DRY_CLAMP for DYE_DRY_MINUTES, recapped."""
    from workflows.helpers._planning_markers import mark_wait
    for v in vials.itertuples():
        base.ensure_volume(lash_e, c, v.dye_source, v.dye_ul / 1000, table)
        lash_e.nr_robot.dispense_from_vial_into_vial(v.dye_source, v.vial, v.dye_ul / 1000, liquid=c["DYE_SOLVENT"])
        mark_wait(lash_e.logger, f"dry_{v.vial}", c["DYE_DRY_MINUTES"] * 60)
        lash_e.nr_robot.leave_vial_open(v.vial, c["DYE_DRY_MINUTES"], clamp=c["DRY_CLAMP"])


def add_aqueous(lash_e, c, vials, table):
    """Each vial: reservoir water, then surfactant, then vortex (create_substock). Returns {vial: made_at}."""
    made = {}
    for v in vials.itertuples():
        components = [{"reservoir": base._fixed(c, "WATER_RESERVOIR"), "volume_mL": v.water_ul / 1000,
                       "liquid": "water"}]
        if v.surfactant_ul > 0:
            base.ensure_volume(lash_e, c, v.surfactant_source, v.surfactant_ul / 1000, table)
            components.append({"source_vial": v.surfactant_source, "volume_mL": v.surfactant_ul / 1000,
                               "liquid": c["SURFACTANT"]})
        lash_e.logger.info(f"Making {v.vial}: {v.surfactant_mM:g} mM {c['SURFACTANT']}")
        lash_e.nr_robot.create_substock(v.vial, components, vortex_time=c["VORTEX_SECONDS"])
        made[v.vial] = datetime.now()
    return made


def draw_wells(lash_e, c, wells):
    """Per vial: vortex, then fill its wells for this draw. Returns {vial: filled_at}."""
    filled = {}
    for vial, group in wells.groupby("vial", sort=False):
        lash_e.nr_robot.vortex_vial(vial, c["VORTEX_SECONDS"])
        volumes = pd.DataFrame({vial: [c["WELL_VOLUME_UL"] / 1000] * len(group)}, index=group.well_index.tolist())
        lash_e.nr_robot.dispense_from_vials_into_wellplate(
            volumes, liquid={vial: _liquid(c, group.surfactant_mM.iloc[0])}, well_plate_type=c["WELLPLATE_TYPE"])
        filled[vial] = datetime.now()
    return filled


def measurement_config(c):
    """Config for base.measure_batch: one read per call, shaken first."""
    m = dict(c, BATCH_SCHEDULES_MIN=[[0]] * len(c["DRAW_TIMES_MIN"]))
    if m.get("SURFACTANT_CMC_MM") is None:  # only used by simulated reads
        m["SURFACTANT_CMC_MM"] = float(np.median([s for s in c["SURFACTANT_MM"] if s > 0]))
    return m


def add_ages(read, made, filled, draw):
    """Columns for one read: which read, kind (fresh = drawn just before this read), and ages in h."""
    read = read.copy()
    read_at = pd.to_datetime(read["read_at"])
    read["read"] = draw
    read["kind"] = np.where(read["draw"] == draw, "fresh", "on plate")
    read["vial_made_at"] = read.vial.map(lambda v: made[v].isoformat(timespec="seconds"))
    read["filled_at"] = [filled[(int(d), v)].isoformat(timespec="seconds") for d, v in zip(read["draw"], read.vial)]
    read["sample_age_h"] = (read_at - pd.to_datetime(read["vial_made_at"])).dt.total_seconds() / 3600
    read["time_on_plate_h"] = (read_at - pd.to_datetime(read["filled_at"])).dt.total_seconds() / 3600
    return read


# ============================================================================
# ANALYSIS
# ============================================================================

def fit_reads(results, column, cmc_guess):
    """One CMC fit per (draw, read): binding model and sigmoid midpoint, as in surfactant_dye_cmc."""
    from analysis.surfactant_dye_cmc_analysis import fit_cmc, fit_sigmoid
    rows = []
    for (draw, read), g in results.groupby(["draw", "read"]):
        g = g[np.isfinite(g[column])]
        if g.surfactant_mM.nunique() < 4:
            continue
        sigmoid = fit_sigmoid(g.surfactant_mM, g[column])
        start = cmc_guess if cmc_guess else sigmoid["sigmoid_cmc_mM"]
        fit = fit_cmc(g.surfactant_mM, g[column], start)
        rows.append(dict(draw=int(draw), read=int(read), kind="fresh" if draw == read else "on plate",
                         draw_min=float(g.draw_min.iloc[0]), sample_age_h=float(g.sample_age_h.mean()),
                         time_on_plate_h=float(g.time_on_plate_h.mean()), wells=len(g), **fit, **sigmoid))
    return pd.DataFrame(rows)


def plot_cmc_vs_age(fits, path):
    """CMC against sample age: fresh wells as one line, each draw left on the plate as its own line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fresh = fits[fits.kind == "fresh"].sort_values("sample_age_h")
    ax.plot(fresh.sample_age_h, fresh.sigmoid_cmc_mM, "o-", color="black", label="fresh (from the closed vial)")
    for draw, g in fits[fits.draw.isin(fits[fits.kind == "on plate"].draw)].groupby("draw"):
        g = g.sort_values("sample_age_h")
        ax.plot(g.sample_age_h, g.sigmoid_cmc_mM, "s--", mfc="white",
                label=f"drawn at {g.draw_min.iloc[0]:g} min, left on the plate")
    ax.set(xlabel="Sample age (h since the vial was made)", ylabel="CMC, sigmoid midpoint (mM)",
           title="Fresh wells against wells left open on the plate")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze(c, output_dir, logger):
    """cmc_fits.csv and cmc_vs_age.png from results.csv; a failure is a warning (the data are saved)."""
    try:
        results = pd.read_csv(output_dir / "results.csv")
        column = measurements.metric_column(c["DYES"][0]["dye"])
        fits = fit_reads(results, column, c.get("SURFACTANT_CMC_MM"))
        fits.to_csv(output_dir / "cmc_fits.csv", index=False)
        if not fits.empty:
            plot_cmc_vs_age(fits, output_dir / "cmc_vs_age.png")
    except Exception as e:
        logger.warning(f"Analysis failed ({type(e).__name__}: {e}); the data are saved in {output_dir}")


# ============================================================================
# RUN
# ============================================================================

def execute(config=None, show_gui=True):
    """Plan, make the vials, then draw and read on DRAW_TIMES_MIN."""
    from master_usdl_coordinator import Lash_E
    from workflows.helpers._planning_markers import mark_clock_start, mark_wait_until
    lash_e = Lash_E(workflow_globals=globals(), workflow_name=_WORKFLOW_NAME,
                    config=config, show_gui=show_gui)
    if not lash_e._workflow_should_continue:
        return None
    logger, c = lash_e.logger, lash_e.workflow_config
    try:
        c = base.resolve_stocks(c)
        lash_e.nr_robot.home_robot_components()
        if c["SIMULATE"] != lash_e.simulate:
            raise ValueError("Workflow and controller simulation modes do not match.")
        plan = build_plan(c)
        vials, recipes, wells = plan["vials"], plan["recipes"], plan["wells"]
        inventory = lash_e.nr_robot.VIAL_DF.set_index("vial_name")
        check_condition_vials(c, inventory)
        base.check_vials(c, plan, inventory)
        # Refuse a clamp we could not recap in before anything moves (clamp_2 needs clamp_2_cap taught).
        lash_e.nr_robot._clamp_pose(c["DRY_CLAMP"], "cap_position_in_Locator")
        reads = base.read_protocols(c)
        if not lash_e.simulate:
            for path in {r[1] for group in reads.values() for r in group}:
                if not Path(path).is_file():
                    raise FileNotFoundError(path)
        try:
            lash_e.nr_track.inventory.plate_at("source_stack", c["WELLPLATE_TYPE"])
        except ValueError:
            raise ValueError(f"Load a {c['WELLPLATE_TYPE']} in the source stack before starting") from None

        mode = "SIMULATION" if lash_e.simulate else "LIVE"
        output_dir = (Path(__file__).resolve().parents[1] / "output" / _WORKFLOW_NAME /
                      f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{mode}_vials-{len(vials)}_wells-{len(wells)}")
        output_dir.mkdir(parents=True, exist_ok=False)
        lash_e.save_run_info(output_dir)
        d = base.dye_entries(c)[0]
        pd.DataFrame([dict(material=c["SURFACTANT"], vial=c["SURFACTANT_STOCK_VIAL"],
                           concentration=c["SURFACTANT_STOCK_MM"], units="mM"),
                      dict(material=d["dye"], vial=d["stock_vial"], concentration=d["stock_uM"], units="uM")]
                     ).to_csv(output_dir / "stocks_used.csv", index=False)
        vials.to_csv(output_dir / "planned_vials.csv", index=False)
        wells.to_csv(output_dir / "planned_wells.csv", index=False)
        recipes.to_csv(output_dir / "planned_substocks.csv", index=False)
        table = base.refill_table(c, recipes)
        base.refill_table_frame(table).to_csv(output_dir / "refill_table.csv", index=False)
        base._send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} started | {c['SURFACTANT']} + {d['dye']} | "
                                          f"{len(vials)} vials, {len(wells)} wells | {len(recipes)} substocks")

        base.make_substocks(lash_e, c, recipes, table)
        add_dye_and_dry(lash_e, c, vials, table)
        made = add_aqueous(lash_e, c, vials, table)
        pd.DataFrame([dict(vial=v, made_at=t.isoformat(timespec="seconds")) for v, t in made.items()]
                     ).to_csv(output_dir / "vial_times.csv", index=False)

        lash_e.grab_new_wellplate()
        mc = measurement_config(c)
        read_rng = np.random.default_rng(0)
        t0 = time.monotonic()
        mark_clock_start(logger, "draws")
        filled, results = {}, []
        for draw, minutes in enumerate(c["DRAW_TIMES_MIN"], start=1):
            mark_wait_until(logger, "draws", minutes * 60)
            wait = t0 + minutes * 60 - time.monotonic()
            if wait > 0 and not lash_e.simulate:
                logger.info(f"Waiting {wait / 60:.1f} min for draw {draw} (t = {minutes:g} min)")
                time.sleep(wait)
            new = wells[wells.draw == draw]
            for vial, at in draw_wells(lash_e, c, new).items():
                filled[(draw, vial)] = at
            on_plate = wells[wells.draw <= draw]
            read = base.measure_batch(lash_e, mc, on_plate, draw, reads, read_rng, output_dir, earlier=results)
            results.append(add_ages(read, made, filled, draw))
            pd.concat(results, ignore_index=True).to_csv(output_dir / "results.csv", index=False)
            logger.info(f"Draw {draw} (t = {minutes:g} min): {len(new)} new wells, {len(on_plate)} read")
        lash_e.discard_used_wellplate()
        analyze(c, output_dir, logger)
        logger.info(f"Workflow complete; results in {output_dir}")
        base._send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} complete; results in {output_dir.name}")
        return output_dir
    except (Exception, KeyboardInterrupt) as e:
        logger.exception(f"Workflow failed with error: {e}")
        from workflows.helpers.interrupt_cleanup import cleanup_after_keyboard_interrupt
        cleanup_after_keyboard_interrupt(lash_e)
        if isinstance(e, KeyboardInterrupt):
            base._send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} interrupted by operator; cleanup attempted, review experiment log")
        raise


if __name__ == "__main__":
    execute()
