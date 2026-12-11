"""
Single-surfactant plate with one dye (DYE) or several dyes (DYES), one well plate.

Several dyes: every block is made once per dye, wells are placed together (at random
with RANDOMIZED_ORDER), and each dye's wells are read with that dye's own protocols.
Stock concentrations left null come from status/stocks.csv by the vial's stock_id
(any units; mass units use the molecular weight in robot_state/components.yaml).
A block can take its surfactant levels from the CMC guess (surfactant_around_cmc).

Plan: docs/plans/archive/dye_surfactant_grid_plan.md (sections 4. Workflow and First run).

Steps:
1. Targets: what each well should contain (surfactant mM, dye uM, matrix), built
   from the BLOCKS config. Each block is a grid (every surfactant level x every
   dye level, some pairs skipped) in water or in pure dye solvent; a CMC series is
   a grid with one dye level, a stock check a solvent grid with surfactant 0.
   extra_block_targets() plans blocks from earlier results: a surfactant_from_round
   block (adaptive CMC search) takes its levels from recommenders/cmc_window.py, fed
   with the first read of an earlier block (docs/plans/adaptive_cmc_recommender.md).
2. Plan: workflows/helpers/well_plan.py picks a source and volume for every
   component of every well and the fewest substocks needed. Water wells all get
   DYE_VOLUME_UL of dye solution, so the solvent fraction is the same everywhere.
3. Make the batch's new substocks (create_substock: reservoir water first, then
   the pipetted parent; vortex). Before the first batch, each dye stock and each
   reused dye substock is vortexed once (they may have settled since they were made).
4. Dispense the batch (one dispense_from_vials_into_wellplate call per component,
   in DISPENSE_ORDER), then read it on its schedule (fluorescence + absorbance).

Batches: each block has a batch number. Batches run in order on the SAME plate;
substocks made for one batch are reused by later ones. A later batch can be
planned from earlier results through extra_block_targets().

Refills: before each draw, a vial that would go below its refill level is
refilled as its refill_table() row says (substocks in their recipe's ratio, water
from the reservoir, SDS stock and solvent from their refill vials). The table is
saved with the plan as refill_table.csv.

Reuse across runs: each new substock is recorded (what it holds, concentration,
recipe, when made) in <vial file>_substocks.yaml next to the vial file. A later run
reuses any non-empty substock vial the record matches (same surfactant / dye and
solvent, at most SUBSTOCK_MAX_AGE_HOURS old) before making new ones, and refuses to
start while a substock vial is non-empty but unrecorded, too old or holds
something else. Simulations write the record only inside a scheduler session.

build_plan(config, reused) runs steps 1-2 for every configured batch without hardware.

Pipetting validation is not part of this workflow: run validate_all_calibrations
(LIQUIDS water, SDS, ethanol) before and after it.
"""
import sys
sys.path.append("../utoronto_demo")  # Always first, before any local imports

import math
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from workflows.helpers import measurements
from workflows.helpers.well_plan import after_batch, plan_wells, refill_level, stock_sources, top_up

_WORKFLOW_NAME = Path(__file__).stem

SIMULATE = True
INPUT_VIAL_STATUS_FILE = "status/surfactant_dye_cmc_vials.csv"
WELLPLATE_TYPE = "96 WELL PLATE"
PLATE_KIND = "fluorescence"        # fluorescence = black PS, clear bottom; clear = clear PS. Recorded only

# Liquids and stocks. Stock concentrations come from status/stocks.csv, by the stock_id of
# each stock vial in INPUT_VIAL_STATUS_FILE (a config may still give SURFACTANT_STOCK_MM, or
# stock_uM for a dye, to override).
SURFACTANT = "SDS"                  # liquids.yaml name; also the substock name prefix
SURFACTANT_STOCK_VIAL = "SDS_stock"
SURFACTANT_REFILL_VIAL = "SDS_refill"  # same stock; tops up SURFACTANT_STOCK_VIAL (one vial, a list used in order, or null for none)
SURFACTANT_CMC_MM = 8.6
# Dyes, all in DYE_SOLVENT: one entry per dye ({dye, stock_vial}); dyes are named as in
# robot_state/measurements.yaml. Several dyes share one plate.
DYES = [{"dye": "coumarin-6", "stock_vial": "coumarin6_stock"}]
DYE_SOLVENT = "ethanol"             # liquids.yaml name
DYE_SOLVENT_VIAL = "ethanol"
SOLVENT_REFILL_VIAL = "ethanol_refill"  # pure solvent in a large vial; tops up DYE_SOLVENT_VIAL
STOCK_REFILL_TO_ML = 7.5            # SDS stock and solvent vials are topped up to this...
STOCK_REFILL_BELOW_ML = 4.0         # ...when a draw would take them below this
WATER_VIAL = "water"
WATER_RESERVOIR = 1
WATER_VIAL_FILL_ML = 7.5

# Volumes
TOTAL_VOLUME_UL = 200.0             # includes the dye
DYE_VOLUME_UL = 25.0                # fixed dye-solution volume in every water well (substocks at 8x final)
DYE_SOLVENT_EVAPORATES = True       # volatile dye solvent (ethanol): water + SDS fill TOTAL_VOLUME_UL; False for DMSO
# Fixed well-transfer limits (not config settings; change them here). They set how strong
# the substocks are, so each variable dose lands between them.
WELL_MIN_UL = 5.0                   # smallest variable-volume transfer into a well
WELL_MAX_UL = 195.0                 # largest (small tip 200 uL less its 5 uL margin)
SURFACTANT_PREFERRED_MIN_UL = 75.0  # surfactant wells aim for at least this (more substocks if higher)
SUBSTOCK_MIN_TRANSFER_UL = 200.0    # smallest parent transfer when making a substock
SURFACTANT_SUBSTOCK_ML = 6.0        # each SDS substock is made (and topped up) to this...
SURFACTANT_SUBSTOCK_REFILL_ML = 4.0 # ...and topped up in its recipe's ratio below this
DYE_SUBSTOCK_ML = 5.0
DYE_SUBSTOCK_REFILL_ML = 2.0
STOCK_RESERVE_ML = 1.0              # left in the dye stock and the refill vials
# Substocks left from earlier runs are reused when this record says what they hold
# and they are younger than this (ethanol substocks concentrate as they evaporate).
SUBSTOCK_MAX_AGE_HOURS = 72.0

# What goes on the plate. Each block is a grid: every surfactant level x every dye
# level, `replicates` independently prepared wells each, final well concentrations.
#   matrix: "water" (water + surfactant + DYE_VOLUME_UL of dye solution) or
#           "solvent" (dye in pure DYE_SOLVENT; surfactant must be 0)
#   surfactant_mM, or surfactant_x_cmc (multiples of SURFACTANT_CMC_MM): one of the two
#   skip (optional): [surfactant, dye] pairs to leave out, in the block's own units
#   batch: batches are dispensed and read in order, each on its own schedule
BLOCKS = [
    # Block 3 of the spec: dye in ethanol (stock concentration, linearity); read once.
    {"name": "stock_check", "batch": 1, "matrix": "solvent", "replicates": 2,
     "surfactant_mM": [0.0], "dye_uM": [0.0, 1.0, 4.0, 12.0, 32.0]},
    # Block 1: CMC series at 1 uM dye.
    {"name": "cmc", "batch": 2, "matrix": "water", "replicates": 3,
     "surfactant_mM": [0.0, 5.0, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 11.0, 12.0, 14.0, 16.0, 32.0],
     "dye_uM": [1.0]},
    # Block 2: dye x SDS matrix at SDS levels from the CMC series. 1 uM: all in the CMC
    # block. 0 uM: one blank, at 0 mM SDS.
    {"name": "dye_matrix", "batch": 2, "matrix": "water", "replicates": 2,
     "surfactant_mM": [0.0, 7.5, 8.0, 8.5, 9.0, 10.0, 12.0], "dye_uM": [0.0, 1.0, 4.0, 12.0, 32.0],
     "skip": [[s, 1.0] for s in [0.0, 7.5, 8.0, 8.5, 9.0, 10.0, 12.0]]
             + [[s, 0.0] for s in [7.5, 8.0, 8.5, 9.0, 10.0, 12.0]]},
]

# Reads: one schedule (minutes after that batch is dispensed) per batch, in batch order.
# Batch 2 follows Study 3 of the CMC/EE studies draft (0, 1, 2, 4, 8, 16 h), plus 12 h.
BATCH_SCHEDULES_MIN = [[0], [0, 60, 120, 240, 480, 720, 960]]
# What to read at every read time: kinds looked up per dye in robot_state/measurements.yaml
# (intensity, absorbance, fluorescence_spectrum, absorbance_spectrum), plate reads such as
# turbidity, or a protocol entry's name to pin one version (as here, the 10 nm / 5 nm scans).
READS = ["intensity", "absorbance", "coumarin6_fl_spectrum_10nm", "coumarin6_abs_spectrum_5nm"]
# Shake the plate in the Cytation before the first read of each batch (set from code: double
# orbital, 3 mm, fast; adds a ~25 s discarded whole-plate read). 0 or None = no shake.
SHAKE_SECONDS = 300

DISPENSE_ORDER = ["dye", "water", "surfactant", "solvent"]
# Waits between components, per batch: [{"batch": 2, "after": "dye", "minutes": 30}]
# (e.g. dye-in-ethanol first, let the ethanol evaporate, then the aqueous parts:
# also put "dye" first in DISPENSE_ORDER). Empty = no pauses.
DISPENSE_PAUSES = [{"batch": 2, "after": "dye", "minutes": 60}]
RANDOMIZED_ORDER = True
RANDOMIZATION_SEED = 42
VORTEX_SECONDS = 10

_CONFIG_KEYS = [
    "SIMULATE", "INPUT_VIAL_STATUS_FILE", "WELLPLATE_TYPE",
    "SURFACTANT", "SURFACTANT_STOCK_VIAL", "SURFACTANT_REFILL_VIAL", "SURFACTANT_CMC_MM",
    "DYES", "DYE_SOLVENT", "DYE_SOLVENT_VIAL", "SOLVENT_REFILL_VIAL",
    "WATER_VIAL",
    "TOTAL_VOLUME_UL", "DYE_VOLUME_UL", "DYE_SOLVENT_EVAPORATES",
    "BLOCKS", "BATCH_SCHEDULES_MIN", "READS", "SHAKE_SECONDS",
    "DISPENSE_ORDER", "DISPENSE_PAUSES",
]

_CONFIG_DOCS = {
    "SIMULATE": {"description": "Run without hardware; the scheduler sets this per job.",
                 "unit": None, "affects": []},
    "INPUT_VIAL_STATUS_FILE": {"description": "Vial layout CSV (repository-relative) for this run.",
                               "unit": None, "affects": ["vials", "liquids"], "shares": "vial_layout"},
    "WELLPLATE_TYPE": {"description": "Plate type (robot_state/wellplates.yaml); well count and volume limit come from there.",
                       "unit": None, "choices": ["96 WELL PLATE", "48 WELL PLATE", "24 WELL PLATE"],
                       "affects": ["plates"], "shares": "plate_type"},
    "SURFACTANT": {"description": "Surfactant liquid name (liquids.yaml) and substock name prefix.",
                   "unit": None, "affects": ["liquids"], "ask": True},
    "SURFACTANT_STOCK_VIAL": {"description": "Vial holding the surfactant stock.", "unit": None,
                              "affects": ["vials"]},
    "SURFACTANT_REFILL_VIAL": {"description": "Vial(s) of the same surfactant stock that top up SURFACTANT_STOCK_VIAL: one name or a list, used in order (e.g. two closed 8 mL vials); null or [] when there is none (the stock is then used down to STOCK_RESERVE_ML).",
                               "unit": None, "affects": ["vials", "liquids"]},
    "SURFACTANT_CMC_MM": {"description": "Expected CMC (a guess is fine); surfactant_x_cmc and "
                                         "surfactant_around_cmc levels are set from it. Null when no "
                                         "block uses it (adaptive runs without a guess).",
                          "unit": "mM", "affects": ["liquids"], "ask": True},
    "DYES": {"description": "The dyes, one entry each: {dye, stock_vial}; dye names as in "
                            "robot_state/measurements.yaml (pyrene, coumarin-6, nile-red). Stock concentrations "
                            "come from status/stocks.csv. Every block is made once per dye on the same plate; "
                            "each dye's wells are read with its own protocols (READS). All in DYE_SOLVENT. "
                            "Substocks: dye_sub_<n> for one dye, <dye>_sub_<n> (e.g. coumarin6_sub_1) for several.",
             "unit": None, "affects": ["vials", "liquids", "duration"], "shares": "dye",
             "effect": "wells = wells per dye x number of dyes; one plate trip per dye at every read"},
    "DYE_SOLVENT": {"description": "Dye solvent liquid name (liquids.yaml).", "unit": None,
                    "affects": ["liquids"]},
    "DYE_SOLVENT_VIAL": {"description": "Pure dye-solvent vial: dye substock diluent, dye blank, stock-check make-up.",
                         "unit": None, "affects": ["vials", "liquids"]},
    "SOLVENT_REFILL_VIAL": {"description": "Large vial(s) of pure dye solvent, used in order: dye-substock diluent; "
                                           "also tops up DYE_SOLVENT_VIAL. One name or a list.",
                            "unit": None, "affects": ["vials", "liquids"]},
    "WATER_VIAL": {"description": "Water vial used for well make-up; refilled from WATER_RESERVOIR.",
                   "unit": None, "affects": ["vials"]},
    "TOTAL_VOLUME_UL": {"description": "Final volume per well; includes the dye solution unless DYE_SOLVENT_EVAPORATES.",
                        "unit": "uL", "affects": ["liquids"]},
    "DYE_SOLVENT_EVAPORATES": {"description": "Dye solvent evaporates before reading: water + surfactant fill TOTAL_VOLUME_UL "
                                              "and the dye solution goes on top; concentrations are over TOTAL_VOLUME_UL. "
                                              "Volumes only; independent of DISPENSE_ORDER and DISPENSE_PAUSES.",
                               "unit": None, "affects": ["liquids", "duration"]},
    "DYE_VOLUME_UL": {"description": "Dye-solution volume in every water well (sets the solvent fraction).",
                      "unit": "uL", "affects": ["liquids", "vials"],
                      "effect": "one dye substock per dye level, at dye x TOTAL/DYE_VOLUME"},
    "BLOCKS": {"description": "Plate contents: list of blocks, each a grid of surfactant x dye levels "
                              "(name, batch, matrix water/solvent, replicates, one of surfactant_mM, "
                              "surfactant_x_cmc, surfactant_around_cmc, surfactant_from_top or "
                              "surfactant_from_round, dye_uM, optional skip pairs, optional dyes list). "
                              "Final well concentrations. surfactant_around_cmc = {levels, low_x (0.5), "
                              "high_x (3), focus (2), zero (true)}: levels from low_x to high_x times "
                              "SURFACTANT_CMC_MM, packed near the CMC (higher focus = tighter), plus 0 if zero. "
                              "surfactant_from_top = {levels, decades (5), zero (false), guess (false)}: "
                              "log-spaced from the highest reachable concentration down 10^decades (levels 1 = "
                              "the top only). surfactant_from_round = {block, levels, zero (true)}: levels "
                              "recommended from that earlier block's first read (adaptive CMC search, "
                              "recommenders/cmc_window.py). dyes: make the block only with these dyes.",
               "unit": None, "affects": ["liquids", "vials", "tips", "duration"],
               "effect": "wells per block = (surfactant levels x dye levels - skipped) x replicates"},
    "BATCH_SCHEDULES_MIN": {"description": "Read times per batch (minutes after it is dispensed), one list per batch.",
                            "unit": "min", "affects": ["duration"],
                            "effect": "each batch waits until its last read before the next batch"},
    "READS": {"description": "Reads at every read time (robot_state/measurements.yaml): kinds looked up per "
                             "dye (intensity, absorbance, fluorescence_spectrum, absorbance_spectrum), plate reads "
                             "(turbidity), or a protocol entry's name to pin one version. A dye without that "
                             "kind skips it. Spectra are saved to spectra.csv.",
              "unit": None, "affects": ["duration"]},
    "DISPENSE_ORDER": {"description": "Order of components: water, solvent, surfactant, dye.", "unit": None,
                       "affects": []},
    "DISPENSE_PAUSES": {"description": "Waits between components: list of {batch, after (water/solvent/surfactant/dye), minutes}. "
                                       "The wait starts after the last well gets that component.",
                        "unit": "min", "affects": ["duration"],
                        "effect": "each pause adds its minutes to the batch, before the first read"},
    "SHAKE_SECONDS": {"description": "Shake before the first read of each batch (double orbital, 3 mm, fast); "
                                     "0 for no shake. Adds a ~25 s discarded whole-plate read.",
                      "unit": "s", "affects": ["duration"],
                      "effect": "once per batch, in the batch's first plate trip"},
}

# Substocks this workflow makes: <SURFACTANT>_sub_<n>, dye_sub_<n>.
_PRODUCT_VIALS = ["*_sub_[0-9]*"]

_WELLPLATES_FILE = Path(__file__).resolve().parents[1] / "robot_state" / "wellplates.yaml"
# Wells per row for each standard plate size (same layout as biotek_new.well_index_to_label).
_COLUMNS_BY_WELLS = {96: 12, 48: 8, 24: 6}
_SURFACTANT_LEVEL_KEYS = ("surfactant_mM", "surfactant_x_cmc", "surfactant_around_cmc",
                          "surfactant_from_top", "surfactant_from_round")
_BLOCK_KEYS = {"name", "batch", "matrix", "replicates", *_SURFACTANT_LEVEL_KEYS, "dye_uM", "skip", "dyes"}
_AROUND_CMC_DEFAULTS = dict(low_x=0.5, high_x=3.0, focus=2.0, zero=True)
# surfactant_from_top: log-spaced from the top reachable concentration down `decades`
# (guess: centre on SURFACTANT_CMC_MM instead, see cmc_window.round1_levels).
_FROM_TOP_DEFAULTS = dict(decades=5.0, zero=False, guess=False)
# surfactant_from_round: levels from cmc_window.recommend on `block`'s first read.
_FROM_ROUND_DEFAULTS = dict(zero=True)
_OTHER_DYE = "other_dye"  # planner component for other dyes' sources while one dye is planned
# Fixed settings (not in the config; set at the top of this file). A config that still has
# one keeps its own value.
_FIXED = ("SURFACTANT_PREFERRED_MIN_UL", "STOCK_REFILL_TO_ML", "STOCK_REFILL_BELOW_ML", "WATER_VIAL_FILL_ML", "WATER_RESERVOIR", "SUBSTOCK_MIN_TRANSFER_UL", "SURFACTANT_SUBSTOCK_ML", "SURFACTANT_SUBSTOCK_REFILL_ML", "DYE_SUBSTOCK_ML", "DYE_SUBSTOCK_REFILL_ML", "STOCK_RESERVE_ML", "SUBSTOCK_MAX_AGE_HOURS", "VORTEX_SECONDS", "RANDOMIZED_ORDER", "RANDOMIZATION_SEED", "PLATE_KIND")


# The scheduler keeps these when a config gives them (workflow_config_manager). SHAKE_SECONDS
# (added 2026-12-02) is also a normal setting; saved configs without it get the default.
_OPTIONAL_CONFIG_KEYS = _FIXED + ("SHAKE_SECONDS",)


def shake_seconds(c):
    """Seconds to shake before each batch's first read, or None for no shake."""
    seconds = c.get("SHAKE_SECONDS", SHAKE_SECONDS)
    return None if seconds is None or seconds == 0 else seconds  # checked by validate_config


def _fixed(c, key):
    return c[key] if key in c else globals()[key]
_ROOT = Path(__file__).resolve().parents[1]
# The small tip warns below ~2 mL in a vial, so the water vial is refilled above this.
_WATER_VIAL_RESERVE_ML = 2.0
_VIAL_CAPACITY_ML = 8.0  # substock vials (8 mL)
_COMPONENTS = ("water", "solvent", "surfactant", "dye")


# ============================================================================
# PLANNING (no hardware)
# ============================================================================

def _wellplates():
    import yaml
    with open(_WELLPLATES_FILE) as f:
        return yaml.safe_load(f)


def validate_plate_type(plate_type):
    """Pre-run: the plate type is in robot_state/wellplates.yaml and has a row layout."""
    plates = _wellplates()
    if plate_type not in plates:
        raise ValueError(f"Unknown WELLPLATE_TYPE {plate_type!r}; see {_WELLPLATES_FILE.name}")
    wells = int(plates[plate_type]["num_wells"])
    if wells not in _COLUMNS_BY_WELLS:
        raise ValueError(f"No row layout for a {wells}-well plate")


def plate_layout(plate_type):
    """dict(wells, columns, max_ul) for a plate type (checked by validate_plate_type)."""
    plates = _wellplates()
    wells = int(plates[plate_type]["num_wells"])
    return dict(wells=wells, columns=_COLUMNS_BY_WELLS[wells],
                max_ul=float(plates[plate_type]["max_volume_per_well"]) * 1000)


def well_position(index, columns):
    return f"{chr(65 + index // columns)}{index % columns + 1}"


def _slug(dye):
    """Vial-name form of a dye name: coumarin-6 -> coumarin6."""
    return "".join(ch for ch in str(dye) if ch.isalnum() or ch == "_")


def dye_entries(c):
    """One dict per DYES entry: dye, stock_vial, stock_uM, prefix (substock names:
    dye_sub for a single dye, as before; <dye>_sub when there are several)."""
    dyes = c["DYES"]
    single = len(dyes) == 1
    return [dict(dye=d.get("dye"), stock_vial=d.get("stock_vial"), stock_uM=d.get("stock_uM"),
                 prefix="dye_sub" if single else f"{_slug(d.get('dye'))}_sub")
            for d in dyes]


def _dye_entry(c, dye):
    return next(d for d in dye_entries(c) if d["dye"] == dye)


def resolve_stocks(c):
    """Copy of the config with stock concentrations from status/stocks.csv (by each stock
    vial's stock_id in INPUT_VIAL_STATUS_FILE), unless the config gives them."""
    from workflows.helpers.stock_units import stock_concentration
    c = dict(c)
    vial_file = Path(c["INPUT_VIAL_STATUS_FILE"])
    vial_file = vial_file if vial_file.is_absolute() else _ROOT / vial_file
    if c.get("SURFACTANT_STOCK_MM") is None:
        c["SURFACTANT_STOCK_MM"] = stock_concentration(vial_file, c["SURFACTANT_STOCK_VIAL"], "mM")
    if isinstance(c.get("DYES"), list):
        c["DYES"] = [dict(d) if isinstance(d, dict) else d for d in c["DYES"]]
        for d in c["DYES"]:
            if isinstance(d, dict) and d.get("stock_uM") is None and d.get("stock_vial"):
                d["stock_uM"] = stock_concentration(vial_file, d["stock_vial"], "uM")
    return c


def cmc_levels(cmc, levels, low_x=0.5, high_x=3.0, focus=2.0, zero=True):
    """`levels` surfactant concentrations from low_x*cmc to high_x*cmc, closest together
    near the CMC: log(level/cmc) runs as sinh(focus*t) for t evenly spaced in [-1, 1]
    (focus -> 0 gives even log spacing). Plus 0 first if zero."""
    t = np.linspace(-1.0, 1.0, levels) if levels > 1 else np.zeros(1)
    s = np.sinh(focus * t) / np.sinh(focus) if focus > 0 else t
    span = np.where(s < 0, np.log(1.0 / low_x), np.log(high_x))
    values = [float(v) for v in cmc * np.exp(s * span)]
    return ([0.0] if zero else []) + values


def top_surfactant_mM(c):
    """Highest surfactant concentration a well can reach: the largest surfactant transfer
    (WELL_MAX_UL, within the aqueous volume) of the stock, over TOTAL_VOLUME_UL."""
    aqueous = c["TOTAL_VOLUME_UL"] - (0.0 if c["DYE_SOLVENT_EVAPORATES"] else c["DYE_VOLUME_UL"])
    return float(c["SURFACTANT_STOCK_MM"]) * min(WELL_MAX_UL, aqueous) / c["TOTAL_VOLUME_UL"]


def block_surfactant_mM(c, b):
    """A block's surfactant levels in mM (None for surfactant_from_round: set from results)."""
    if "surfactant_mM" in b:
        return [float(v) for v in b["surfactant_mM"]]
    if "surfactant_x_cmc" in b:
        return [float(v) * c["SURFACTANT_CMC_MM"] for v in b["surfactant_x_cmc"]]
    if "surfactant_from_top" in b:
        from recommenders.cmc_window import round1_levels
        spec = {**_FROM_TOP_DEFAULTS, **b["surfactant_from_top"]}
        top = top_surfactant_mM(c)
        if spec["levels"] == 1:
            levels = [top]
        else:
            levels = round1_levels(top, spec["levels"], spec["decades"],
                                   guess=c["SURFACTANT_CMC_MM"] if spec["guess"] else None)
        return ([0.0] if spec["zero"] else []) + levels
    if "surfactant_from_round" in b:
        return None
    return cmc_levels(c["SURFACTANT_CMC_MM"], **{**_AROUND_CMC_DEFAULTS, **b["surfactant_around_cmc"]})


def block_dyes(c, b):
    """The dyes a block is made with: its `dyes` list, else every dye in DYES."""
    return list(b["dyes"]) if "dyes" in b else [d["dye"] for d in dye_entries(c)]


def planning_rules(c, dye=None):
    """Config -> rules for well_plan.plan_wells, for one dye (default: the first)."""
    d = dye_entries(c)[0] if dye is None else _dye_entry(c, dye)
    return dict(
        total_ul=c["TOTAL_VOLUME_UL"], dye_ul=c["DYE_VOLUME_UL"],
        dye_solvent_evaporates=c["DYE_SOLVENT_EVAPORATES"],
        well_min_ul=WELL_MIN_UL, well_max_ul=WELL_MAX_UL,
        preferred_min_ul={"surfactant": _fixed(c, "SURFACTANT_PREFERRED_MIN_UL")},
        substock_min_transfer_ul=_fixed(c, "SUBSTOCK_MIN_TRANSFER_UL"),
        stocks={"surfactant": {"vial": c["SURFACTANT_STOCK_VIAL"], "conc": c["SURFACTANT_STOCK_MM"]},
                "dye": {"vial": d["stock_vial"], "conc": d["stock_uM"]}},
        water_vial=c["WATER_VIAL"], solvent_vial=c["DYE_SOLVENT_VIAL"],
        # bulk solvent for dye substocks (large tip); with several refill vials the plan names
        # the first, and the run draws from the next one when it runs low (_solvent_vial_for)
        solvent_diluent_vial=_vial_list(c["SOLVENT_REFILL_VIAL"])[0],
        # _OTHER_DYE: other dyes' sources while one dye is planned (see plan_batch); same sizes as dye.
        substock_ml={"surfactant": _fixed(c, "SURFACTANT_SUBSTOCK_ML"), "dye": _fixed(c, "DYE_SUBSTOCK_ML"),
                     _OTHER_DYE: _fixed(c, "DYE_SUBSTOCK_ML")},
        substock_refill_ml={"surfactant": _fixed(c, "SURFACTANT_SUBSTOCK_REFILL_ML"),
                            "dye": _fixed(c, "DYE_SUBSTOCK_REFILL_ML"), _OTHER_DYE: _fixed(c, "DYE_SUBSTOCK_REFILL_ML")},
        vial_capacity_ml=_VIAL_CAPACITY_ML,
        substock_prefix={"surfactant": f"{c['SURFACTANT']}_sub", "dye": d["prefix"]},
    )


def validate_blocks(c):
    """Check BLOCKS; error messages name the block."""
    blocks = c["BLOCKS"]
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("BLOCKS must be a non-empty list")
    names = [b.get("name") if isinstance(b, dict) else None for b in blocks]
    if None in names or len(set(names)) != len(names):
        raise ValueError("Every block needs a unique name")
    batches = len(c["BATCH_SCHEDULES_MIN"])
    for b in blocks:
        where = f"Block {b['name']!r}"
        unknown = set(b) - _BLOCK_KEYS
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        if sum(k in b for k in _SURFACTANT_LEVEL_KEYS) != 1:
            raise ValueError(f"{where}: give exactly one of {', '.join(_SURFACTANT_LEVEL_KEYS)}")
        if b.get("matrix") not in ("water", "solvent"):
            raise ValueError(f"{where}: matrix must be water or solvent")
        if type(b.get("batch")) is not int or not 1 <= b["batch"] <= batches:
            raise ValueError(f"{where}: batch must be a batch with a schedule (1..{batches})")
        if type(b.get("replicates")) is not int or b["replicates"] < 1:
            raise ValueError(f"{where}: replicates must be an integer >= 1")
        if "surfactant_around_cmc" in b:
            spec = b["surfactant_around_cmc"]
            if not isinstance(spec, dict) or set(spec) - {"levels", *_AROUND_CMC_DEFAULTS}:
                raise ValueError(f"{where}: surfactant_around_cmc takes levels, "
                                 f"{', '.join(_AROUND_CMC_DEFAULTS)}")
            spec = {**_AROUND_CMC_DEFAULTS, **spec}
            if type(spec.get("levels")) is not int or spec["levels"] < 1:
                raise ValueError(f"{where}: surfactant_around_cmc levels must be an integer >= 1")
            if not (0 < spec["low_x"] <= 1 <= spec["high_x"]) or spec["low_x"] == spec["high_x"] \
                    or spec["focus"] < 0 or not isinstance(spec["zero"], bool):
                raise ValueError(f"{where}: surfactant_around_cmc needs 0 < low_x <= 1 <= high_x "
                                 "(not both 1), focus >= 0 and zero true/false")
            if "skip" in b:
                raise ValueError(f"{where}: skip cannot be used with surfactant_around_cmc")
        if "dyes" in b:
            known = [d["dye"] for d in dye_entries(c)]
            if not isinstance(b["dyes"], list) or not b["dyes"] or len(set(b["dyes"])) != len(b["dyes"]) \
                    or any(d not in known for d in b["dyes"]):
                raise ValueError(f"{where}: dyes must be a list of different dyes from DYES ({', '.join(known)})")
        if "surfactant_from_top" in b:
            spec = b["surfactant_from_top"]
            if not isinstance(spec, dict) or "levels" not in spec or set(spec) - {"levels", *_FROM_TOP_DEFAULTS}:
                raise ValueError(f"{where}: surfactant_from_top takes levels, {', '.join(_FROM_TOP_DEFAULTS)}")
            spec = {**_FROM_TOP_DEFAULTS, **spec}
            if type(spec["levels"]) is not int or spec["levels"] < 1 \
                    or not isinstance(spec["decades"], (int, float)) or spec["decades"] <= 0 \
                    or not isinstance(spec["zero"], bool) or not isinstance(spec["guess"], bool):
                raise ValueError(f"{where}: surfactant_from_top needs integer levels >= 1, decades > 0, "
                                 "zero and guess true/false")
            if spec["guess"] and not _positive(c.get("SURFACTANT_CMC_MM")):
                raise ValueError(f"{where}: guess: true needs SURFACTANT_CMC_MM")
            if "skip" in b:
                raise ValueError(f"{where}: skip cannot be used with surfactant_from_top")
        if "surfactant_from_round" in b:
            validate_from_round(c, b, where)
            levels = b.get("dye_uM")
            if not isinstance(levels, list) or not levels or \
                    any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in levels):
                raise ValueError(f"{where}: dye_uM levels must be a non-empty list of numbers >= 0")
            continue
        surfactant = (block_surfactant_mM(c, b) if ("surfactant_around_cmc" in b or "surfactant_from_top" in b)
                      else b.get("surfactant_mM", b.get("surfactant_x_cmc")))
        for key, levels in (("surfactant", surfactant), ("dye_uM", b.get("dye_uM"))):
            if not isinstance(levels, list) or not levels:
                raise ValueError(f"{where}: {key} levels must be a non-empty list")
            if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in levels):
                raise ValueError(f"{where}: {key} levels must be numbers >= 0")
            if len(set(levels)) != len(levels):
                raise ValueError(f"{where}: repeated {key} level (use replicates instead)")
        if b["matrix"] == "solvent" and any(v > 0 for v in surfactant):
            raise ValueError(f"{where}: solvent wells cannot contain surfactant")
        grid = {(float(s), float(d)) for s in surfactant for d in b["dye_uM"]}
        for pair in b.get("skip", []):
            if not isinstance(pair, list) or len(pair) != 2 or tuple(map(float, pair)) not in grid:
                raise ValueError(f"{where}: skip entry {pair} is not a [surfactant, dye] pair of the block")


def _positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def validate_from_round(c, b, where):
    """A surfactant_from_round block: {block, levels[, zero]}; the source block is an earlier
    batch's water block with one dye (at one dye level) whose CMC direction is known."""
    spec = b["surfactant_from_round"]
    if not isinstance(spec, dict) or not {"block", "levels"} <= set(spec) \
            or set(spec) - {"block", "levels", *_FROM_ROUND_DEFAULTS}:
        raise ValueError(f"{where}: surfactant_from_round takes block, levels, {', '.join(_FROM_ROUND_DEFAULTS)}")
    spec = {**_FROM_ROUND_DEFAULTS, **spec}
    if type(spec["levels"]) is not int or spec["levels"] < 2 or not isinstance(spec["zero"], bool):
        raise ValueError(f"{where}: surfactant_from_round needs integer levels >= 2 and zero true/false")
    if b["matrix"] != "water" or "skip" in b:
        raise ValueError(f"{where}: surfactant_from_round blocks are water blocks without skip")
    source = next((s for s in c["BLOCKS"] if s.get("name") == spec["block"]), None)
    if source is None:
        raise ValueError(f"{where}: surfactant_from_round block {spec['block']!r} is not a block")
    if "surfactant_from_round" in source or source.get("matrix") != "water" \
            or not isinstance(source.get("batch"), int) or source["batch"] >= b["batch"]:
        raise ValueError(f"{where}: {spec['block']!r} must be a water block with set levels in an earlier batch")
    dyes = block_dyes(c, source)
    if len(dyes) != 1 or len([v for v in source.get("dye_uM", []) if v > 0]) != 1:
        raise ValueError(f"{where}: {spec['block']!r} must use one dye (dyes: [..]) at one dye level")
    measurements.cmc_direction(dyes[0])  # errors if the dye has none


def validate_refill_vials(c):
    value = c["SURFACTANT_REFILL_VIAL"]  # optional: null or [] = no refill vial
    names = [] if value is None else [value] if isinstance(value, str) else value
    if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names) \
            or len(set(names)) != len(names):
        raise ValueError("SURFACTANT_REFILL_VIAL must be a vial name, a list of different vial names, or null")
    # Dye substocks draw solvent straight from the SOLVENT_REFILL_VIAL vials, in order.
    value = c["SOLVENT_REFILL_VIAL"]
    names = [value] if isinstance(value, str) else value
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names) \
            or len(set(names)) != len(names):
        raise ValueError("SOLVENT_REFILL_VIAL must be a vial name or a list of different vial names")


def validate_pauses(c):
    pauses = c["DISPENSE_PAUSES"]
    if not isinstance(pauses, list):
        raise ValueError("DISPENSE_PAUSES must be a list")
    batches, seen = len(c["BATCH_SCHEDULES_MIN"]), set()
    for p in pauses:
        if not isinstance(p, dict) or set(p) != {"batch", "after", "minutes"}:
            raise ValueError(f"DISPENSE_PAUSES entries are {{batch, after, minutes}}: {p}")
        if type(p["batch"]) is not int or not 1 <= p["batch"] <= batches:
            raise ValueError(f"DISPENSE_PAUSES batch must be a batch with a schedule (1..{batches}): {p}")
        if p["after"] not in _COMPONENTS:
            raise ValueError(f"DISPENSE_PAUSES after must be one of {', '.join(_COMPONENTS)}: {p}")
        if not isinstance(p["minutes"], (int, float)) or not math.isfinite(p["minutes"]) or p["minutes"] <= 0:
            raise ValueError(f"DISPENSE_PAUSES minutes must be positive: {p}")
        if (p["batch"], p["after"]) in seen:
            raise ValueError(f"Two DISPENSE_PAUSES for batch {p['batch']} after {p['after']}")
        seen.add((p["batch"], p["after"]))


def validate_dyes(c):
    """Each dye: known in measurements.yaml, its own stock vial and a positive stock
    concentration; READS resolve to protocols that exist for this plate size."""
    if not isinstance(c.get("DYES"), list) or not c["DYES"] or not all(isinstance(d, dict) for d in c["DYES"]):
        raise ValueError("DYES must be a non-empty list of {dye, stock_vial}")
    allowed = {"dye", "stock_vial", "stock_uM"}
    for d in c["DYES"]:
        if set(d) - allowed:
            raise ValueError(f"DYES entry {d.get('dye')!r}: unknown keys {sorted(set(d) - allowed)}")
    reads = c["READS"]
    if not isinstance(reads, list) or not reads or not all(isinstance(r, str) and r for r in reads) \
            or len(set(reads)) != len(reads):
        raise ValueError("READS must be a non-empty list of different read kinds or protocol names")
    entries = dye_entries(c)
    for key in ("dye", "stock_vial", "prefix"):
        values = [d[key] for d in entries]
        if len(set(values)) != len(values):
            raise ValueError(f"Each dye needs its own {key} (got {values})")
    for d in entries:
        where = f"Dye {d['dye']!r}"
        if d["dye"] not in measurements.dyes():
            raise ValueError(f"{where}: unknown dye; known: {', '.join(measurements.dyes())}")
        if not isinstance(d["stock_vial"], str) or not d["stock_vial"]:
            raise ValueError(f"{where}: needs a stock_vial")
        conc = d["stock_uM"]
        if isinstance(conc, bool) or not isinstance(conc, (int, float)) or not math.isfinite(conc) or conc <= 0:
            raise ValueError(f"{where}: stock concentration must be positive (got {conc!r})")
    validate_reads(c)


def validate_reads(c):
    """Pre-run: every read resolves and exists for this plate size, one read per kind per dye."""
    for dye, reads in read_protocols(c).items():
        labels = [r[0] for r in reads]
        if dye != PLATE_READS and len(set(labels)) != len(labels):
            raise ValueError(f"Dye {dye!r}: two reads of the same kind ({labels}); READS takes one per kind")
    for read in c["READS"]:
        if read not in measurements.table()["protocols"] and not any(
                measurements.dye(d["dye"])["reads"].get(read) for d in dye_entries(c)):
            raise ValueError(f"READS {read!r}: no dye in this run has that kind of read, and it is not a protocol "
                             f"in {measurements.FILE.name}")


def validate_config(c):
    validate_plate_type(c["WELLPLATE_TYPE"])
    layout = plate_layout(c["WELLPLATE_TYPE"])
    # With an evaporating dye solvent, the dye goes on top of the total until it evaporates.
    most = c["TOTAL_VOLUME_UL"] + (c["DYE_VOLUME_UL"] if c["DYE_SOLVENT_EVAPORATES"] else 0.0)
    if most > layout["max_ul"]:
        raise ValueError(f"Wells would hold up to {most:g} uL (TOTAL_VOLUME_UL"
                         f"{' + DYE_VOLUME_UL' if c['DYE_SOLVENT_EVAPORATES'] else ''}), above the "
                         f"{layout['max_ul']:g} uL limit of a {c['WELLPLATE_TYPE']}")
    validate_dyes(c)
    # The CMC guess is needed only by levels set from it (an adaptive run can leave it null).
    if any("surfactant_x_cmc" in b or "surfactant_around_cmc" in b for b in c["BLOCKS"]) \
            and not _positive(c.get("SURFACTANT_CMC_MM")):
        raise ValueError("SURFACTANT_CMC_MM must be positive (blocks use surfactant_x_cmc or surfactant_around_cmc)")
    if c.get("SURFACTANT_CMC_MM") is not None and not _positive(c["SURFACTANT_CMC_MM"]):
        raise ValueError("SURFACTANT_CMC_MM must be positive or null")
    for key in ("SURFACTANT_STOCK_MM", "TOTAL_VOLUME_UL", "SURFACTANT_PREFERRED_MIN_UL",
                "DYE_VOLUME_UL", "SUBSTOCK_MIN_TRANSFER_UL",
                "SURFACTANT_SUBSTOCK_ML", "DYE_SUBSTOCK_ML", "WATER_VIAL_FILL_ML",
                "SURFACTANT_SUBSTOCK_REFILL_ML", "DYE_SUBSTOCK_REFILL_ML",
                "STOCK_REFILL_TO_ML", "STOCK_REFILL_BELOW_ML", "SUBSTOCK_MAX_AGE_HOURS"):
        if not isinstance(_fixed(c, key), (int, float)) or not math.isfinite(_fixed(c, key)) or _fixed(c, key) <= 0:
            raise ValueError(f"{key} must be positive")
    if c["DYE_VOLUME_UL"] >= c["TOTAL_VOLUME_UL"]:
        raise ValueError("Need DYE_VOLUME_UL < TOTAL_VOLUME_UL")
    for fill, below in (("SURFACTANT_SUBSTOCK_ML", "SURFACTANT_SUBSTOCK_REFILL_ML"),
                        ("DYE_SUBSTOCK_ML", "DYE_SUBSTOCK_REFILL_ML"),
                        ("STOCK_REFILL_TO_ML", "STOCK_REFILL_BELOW_ML")):
        if not _fixed(c, below) < _fixed(c, fill) <= _VIAL_CAPACITY_ML:
            raise ValueError(f"Need {below} < {fill} <= {_VIAL_CAPACITY_ML:g} mL")
    for schedule in c["BATCH_SCHEDULES_MIN"]:
        if not schedule or schedule[0] != 0 or list(schedule) != sorted(set(schedule)):
            raise ValueError("Each BATCH_SCHEDULES_MIN list must start at 0 and increase")
    validate_blocks(c)
    validate_pauses(c)
    seconds = shake_seconds(c)
    if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                                or not 0 < seconds <= 3600):
        raise ValueError("SHAKE_SECONDS must be 0 (no shake) or up to 3600 seconds")
    validate_refill_vials(c)
    if _fixed(c, "PLATE_KIND") not in ("fluorescence", "clear"):
        raise ValueError("PLATE_KIND must be fluorescence (black, clear bottom) or clear")
    if sorted(c["DISPENSE_ORDER"]) != sorted(_COMPONENTS):
        raise ValueError(f"DISPENSE_ORDER must list {', '.join(_COMPONENTS)} once each")


def configured_targets(c):
    """Target rows for every configured block (batch, block, replicate, matrix, concentrations)."""
    rows = []
    for entry in dye_entries(c):  # every block once per dye (or per dye in its `dyes`)
        for b in c["BLOCKS"]:
            if "surfactant_from_round" in b or entry["dye"] not in block_dyes(c, b):
                continue  # from_round levels come from results (extra_block_targets)
            if "surfactant_around_cmc" in b or "surfactant_from_top" in b:
                surfactant, scale = block_surfactant_mM(c, b), 1.0
            elif "surfactant_mM" in b:
                surfactant, scale = b["surfactant_mM"], 1.0
            else:
                surfactant, scale = b["surfactant_x_cmc"], c["SURFACTANT_CMC_MM"]
            skip = {tuple(map(float, pair)) for pair in b.get("skip", [])}
            for s in surfactant:
                for d in b["dye_uM"]:
                    if (float(s), float(d)) in skip:
                        continue
                    for replicate in range(1, b["replicates"] + 1):
                        rows.append(dict(batch=b["batch"], block=b["name"], replicate=replicate,
                                         matrix=b["matrix"], dye=entry["dye"],
                                         surfactant_mM=float(s) * scale, dye_uM=float(d)))
    return pd.DataFrame(rows)


def round_recommendations(c, results=None):
    """{block name: cmc_window.recommend() result} for every surfactant_from_round block.

    Uses the source block's first read in `results`. Before that block has been read
    (results None, or no rows for it: e.g. planning the whole run up front), the
    provisional answer is the "nothing found" spread over the source block's range, so
    vial checks and substock planning see a plate of the right size.
    """
    from recommenders.cmc_window import recommend
    out = {}
    for b in c["BLOCKS"]:
        if "surfactant_from_round" not in b:
            continue
        spec = {**_FROM_ROUND_DEFAULTS, **b["surfactant_from_round"]}
        source = next(s for s in c["BLOCKS"] if s["name"] == spec["block"])
        dye = block_dyes(c, source)[0]
        levels = [v for v in block_surfactant_mM(c, source) if v > 0]
        top = top_surfactant_mM(c)
        rows = None
        if results is not None and not results.empty:
            mine = results[(results.block == spec["block"]) & (results.dye == dye) & (results.dye_uM > 0)]
            if not mine.empty:
                rows = mine[mine.timepoint_min == mine.timepoint_min.min()]
        column = measurements.metric_column(dye)
        warnings = []
        if rows is not None and (column not in rows or rows[column].notna().sum() < 5):
            warnings = [f"{spec['block']!r} results have too few {column} values to fit; "
                        "using the pre-run (provisional) levels"]
            rows = None
        if rows is None:
            x = np.linspace(math.log10(min(levels)), math.log10(top), spec["levels"])
            out[b["name"]] = dict(levels=[float(v) for v in 10 ** x], decision="provisional", fit=None,
                                  warnings=warnings, source=spec["block"], dye=dye, read_min=None)
            continue
        rec = recommend(rows.surfactant_mM.to_numpy(), rows[column].to_numpy(),
                        measurements.cmc_direction(dye), top, spec["levels"])
        out[b["name"]] = dict(rec, source=spec["block"], dye=dye, read_min=float(rows.timepoint_min.iloc[0]))
    return out


def adaptive_cover(c, batch):
    """(low, high) surfactant range to cover with substocks in this batch, or None.

    Automatic for adaptive runs: in the batch of a block that a surfactant_from_round block
    learns from, substocks are made so any level from that block's lowest level up to the
    top can be made (round 2 can land anywhere, and then needs no new surfactant substocks).
    Fixed runs (no surfactant_from_round block) plan exactly as before."""
    lows = []
    for b in c["BLOCKS"]:
        if "surfactant_from_round" not in b:
            continue
        source = next(s for s in c["BLOCKS"] if s["name"] == b["surfactant_from_round"]["block"])
        if source["batch"] == batch:
            lows += [v for v in block_surfactant_mM(c, source) if v > 0]
    return (min(lows), top_surfactant_mM(c)) if lows else None


def extra_block_targets(c, batch, results):
    """Target rows (like configured_targets()) for this batch's surfactant_from_round blocks,
    with levels from round_recommendations()."""
    blocks = [b for b in c["BLOCKS"] if "surfactant_from_round" in b and b["batch"] == batch]
    if not blocks:
        return pd.DataFrame()
    recs = round_recommendations(c, results)
    rows = []
    for b in blocks:
        spec = {**_FROM_ROUND_DEFAULTS, **b["surfactant_from_round"]}
        levels = ([0.0] if spec["zero"] else []) + recs[b["name"]]["levels"]
        for dye in block_dyes(c, b):
            for s in levels:
                for d in b["dye_uM"]:
                    for replicate in range(1, b["replicates"] + 1):
                        rows.append(dict(batch=b["batch"], block=b["name"], replicate=replicate,
                                         matrix=b["matrix"], dye=dye, surfactant_mM=float(s), dye_uM=float(d)))
    return pd.DataFrame(rows)


def save_recommendations(c, results, output_dir, batch):
    """round2_recommendation.yaml (+ round-1 fit plot) for this batch's from_round blocks."""
    import yaml
    recs = {name: r for name, r in round_recommendations(c, results).items()
            if next(b for b in c["BLOCKS"] if b["name"] == name)["batch"] == batch}
    if not recs:
        return {}
    clean = lambda v: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, np.integer)
                       else v)
    saved = {name: {k: ({kk: clean(vv) for kk, vv in v.items()} if isinstance(v, dict) else
                        [clean(x) for x in v] if isinstance(v, list) else clean(v))
                    for k, v in r.items()} for name, r in recs.items()}
    (output_dir / "round2_recommendation.yaml").write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
    for name, r in recs.items():
        try:
            _plot_round1(c, results, r, output_dir / f"{name}_from_{r['source']}.png")
        except Exception:
            pass  # the plot is a convenience; the yaml is the record
    return recs


def _plot_round1(c, results, rec, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from recommenders.cmc_window import _sigmoid
    column = measurements.metric_column(rec["dye"])
    rows = results[(results.block == rec["source"]) & (results.dye == rec["dye"])
                   & (results.timepoint_min == rec["read_min"]) & (results.surfactant_mM > 0)]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogx(rows.surfactant_mM, rows[column], "o", label=f"{rec['source']} ({rec['dye']})")
    if rec.get("fit"):
        f = rec["fit"]
        x = np.linspace(np.log10(rows.surfactant_mM.min()), np.log10(rows.surfactant_mM.max()), 200)
        ax.semilogx(10 ** x, _sigmoid(x, f["lo"], f["hi"], f["x0"], f["w"]), "-", label="fit")
    for v in rec["levels"]:
        ax.axvline(v, color="0.7", lw=0.6)
    ax.set_xlabel(f"{c['SURFACTANT']} (mM)")
    ax.set_ylabel(column)
    ax.set_title(f"Round 2: {rec['decision']} (grey lines = round-2 levels)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def assign_wells(targets, used, rng, layout):
    """Give each target a free well: random free wells if rng, else the next free ones."""
    free = [i for i in range(layout["wells"]) if i not in used]  # enough: check_targets (pre-run)
    chosen = list(rng.permutation(free)[:len(targets)]) if rng is not None else free[:len(targets)]
    targets = targets.reset_index(drop=True).copy()
    targets["well_index"] = [int(i) for i in chosen]
    targets["well_position"] = targets.well_index.map(lambda i: well_position(i, layout["columns"]))
    return targets


def plan_batch(c, batch, sources, used_wells, rng, results=None):
    """Plan one batch: (wells, sources after it, recipes to make first)."""
    every = pd.concat([t for t in (configured_targets(c), extra_block_targets(c, batch, results))
                       if not t.empty], ignore_index=True)
    if every.dye.isna().any():  # only with one dye (check_targets, pre-run)
        every["dye"] = every.dye.fillna(dye_entries(c)[0]["dye"])
    targets = every[every.batch == batch]
    if targets.empty:
        return targets, sources, pd.DataFrame()
    targets = assign_wells(targets, used_wells, rng, plate_layout(c["WELLPLATE_TYPE"]))
    later = every[every.batch > batch]
    # One plan_wells call per dye, chained like batches: surfactant substocks and water are
    # shared; each call sees only its own dye's stock and substocks (the others are set
    # aside as _OTHER_DYE and restored after).
    sources = [dict(s) for s in (sources if sources is not None else initial_sources(c))]
    cover = adaptive_cover(c, batch)
    demand, topups, all_wells, all_recipes = {}, {}, [], []
    for entry in dye_entries(c):
        mine = targets[targets.dye == entry["dye"]]
        if mine.empty:
            continue
        for s in sources:
            if s.get("dye") is not None and s["dye"] != entry["dye"]:
                s["component"] = _OTHER_DYE
        rules = planning_rules(c, entry["dye"])
        if cover:
            rules["cover_surfactant"] = cover
        wells, sources, recipes = plan_wells(mine, rules, existing=sources,
                                             later_targets=later[later.dye == entry["dye"]])
        for s in sources:
            if s["component"] == _OTHER_DYE:
                s["component"] = "dye"
            elif s["component"] == "dye" and s["kind"] in ("stock", "substock") and s.get("dye") is None:
                s["dye"] = entry["dye"]
            demand[s["name"]] = demand.get(s["name"], 0.0) + s.get("demand_ml", 0.0)
            topups[s["name"]] = topups.get(s["name"], 0) + s.get("topups", 0)
        recipes["dye"] = [entry["dye"] if comp == "dye" else None for comp in recipes.component]
        all_wells.append(wells)
        all_recipes.append(recipes)
    for s in sources:
        s["demand_ml"] = demand.get(s["name"], 0.0)
        if s["kind"] == "substock":
            s["topups"] = topups.get(s["name"], 0)
    # Back in target order (the order wells were assigned).
    wells = pd.concat(all_wells, ignore_index=True)
    wells = wells.set_index("well_index").loc[targets.well_index].reset_index()[wells.columns]
    recipes = pd.concat(all_recipes, ignore_index=True)
    recipes["batch"] = batch
    return wells, sources, recipes


def initial_sources(c):
    """Planner sources before anything is made: water, surfactant stock, every dye's
    stock and the pure-solvent blank, each dye source tagged with its dye."""
    entries = dye_entries(c)
    sources = stock_sources(planning_rules(c, entries[0]["dye"]))
    for s in sources:
        if s["component"] == "dye" and s["kind"] == "stock":
            s["dye"] = entries[0]["dye"]
    for d in entries[1:]:
        sources.append(dict(name=d["stock_vial"], component="dye", conc=float(d["stock_uM"]), kind="stock",
                            volume_ml=None, parent=None, parent_ml=0.0, diluent_ml=0.0, new=False,
                            dye=d["dye"]))
    return sources


# ============================================================================
# SUBSTOCK REUSE (leftovers from earlier runs)
# ============================================================================

_RECORD_COLUMNS = ["vial", "component", "material", "solvent", "conc", "units", "stock_conc",
                   "parent", "parent_ml", "diluent", "diluent_ml", "volume_ml", "made_at"]
_EMPTY_SUBSTOCK_ML = 0.05  # a substock vial at or below this is empty (its record is cleared)


def substock_record_path(vial_file):
    """The substock record sits next to the vial file: <vial file>_substocks.yaml.
    YAML, not CSV, so tools that scan for vial CSV files skip it."""
    vial_file = Path(vial_file)
    return vial_file.with_name(f"{vial_file.stem}_substocks.yaml")


def load_substock_record(path):
    import yaml
    path = Path(path)
    rows = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    return pd.DataFrame(rows or [], columns=_RECORD_COLUMNS)


def save_substock_record(record, path):
    import yaml
    rows = [{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
            for row in record[_RECORD_COLUMNS].to_dict("records")]
    Path(path).write_text(yaml.safe_dump(rows, sort_keys=False), encoding="utf-8")


def _material(c, component, dye=None):
    """(material, solvent, stock concentration, units) a component's substocks hold
    (dye: which dye; default the first)."""
    if component == "surfactant":
        return c["SURFACTANT"], "water", c["SURFACTANT_STOCK_MM"], "mM"
    d = dye_entries(c)[0] if dye is None else _dye_entry(c, dye)
    return d["dye"], c["DYE_SOLVENT"], d["stock_uM"], "uM"


def _dye_of_vial(c, vial):
    """The dye whose substock prefix a vial name has, or None."""
    return next((d["dye"] for d in dye_entries(c) if vial.startswith(d["prefix"] + "_")), None)


def record_rows(c, recipes, made_at):
    """Record rows for substocks just made."""
    rows = []
    for r in recipes.itertuples():
        dye = getattr(r, "dye", None) if r.component == "dye" else None
        material, solvent, stock_conc, units = _material(c, r.component, dye if isinstance(dye, str) else None)
        rows.append(dict(vial=r.name, component=r.component, material=material, solvent=solvent,
                         conc=r.conc, units=units, stock_conc=stock_conc, parent=r.parent,
                         parent_ml=r.parent_ml, diluent=r.diluent, diluent_ml=r.diluent_ml,
                         volume_ml=r.volume_ml, made_at=made_at.isoformat(timespec="seconds")))
    return pd.DataFrame(rows, columns=_RECORD_COLUMNS)


def update_substock_record(record, rows):
    """Replace the rows of re-made vials, keep the rest."""
    kept = record[~record.vial.isin(rows.vial)] if not record.empty else record
    return pd.concat([kept, rows], ignore_index=True)[_RECORD_COLUMNS]


def drop_empty_records(record, inventory):
    """An emptied substock vial was replaced or cleaned: its record no longer applies.
    Returns (record without the rows of vials at 0 mL or missing, their names)."""
    if record.empty:
        return record, []
    volumes = inventory["vial_volume"].reindex(record.vial).fillna(0).to_numpy()
    empty = volumes <= _EMPTY_SUBSTOCK_ML
    return record[~empty].reset_index(drop=True), list(record.vial[empty])


def reusable_substocks(c, inventory, record, now):
    """Substock vials left from earlier runs: (sources for the planner, problems).

    A non-empty substock vial is reused when the record says it holds this run's
    surfactant (in water) or dye (in DYE_SOLVENT) and it is at most
    SUBSTOCK_MAX_AGE_HOURS old. Its concentration is rescaled if the stock
    concentration has changed since it was made. Any other non-empty substock
    vial is a problem (the run cannot know what is in it)."""
    import fnmatch
    surfactant_prefix = planning_rules(c)["substock_prefix"]["surfactant"]
    rows = {r.vial: r for r in record.itertuples()} if not record.empty else {}
    refill_ml = {"surfactant": _fixed(c, "SURFACTANT_SUBSTOCK_REFILL_ML"), "dye": _fixed(c, "DYE_SUBSTOCK_REFILL_ML")}
    sources, problems = [], []
    for vial in sorted(inventory.index):
        if not any(fnmatch.fnmatch(vial, p) for p in _PRODUCT_VIALS):
            continue
        volume = float(inventory.loc[vial, "vial_volume"])
        if volume <= _EMPTY_SUBSTOCK_ML:
            continue
        r = rows.get(vial)
        if r is None:
            problems.append(f"{vial} has {volume:.2f} mL but no record of what it holds")
            continue
        dye = _dye_of_vial(c, vial) if r.component == "dye" else None
        if r.component == "dye" and dye is None:
            problems.append(f"{vial} holds {r.material} in {r.solvent}, not one of this run's dyes")
            continue
        material, solvent, stock_conc, units = _material(c, r.component, dye)
        if (r.material, r.solvent, r.units) != (material, solvent, units) or (
                r.component == "surfactant" and not vial.startswith(surfactant_prefix + "_")):
            problems.append(f"{vial} holds {r.material} in {r.solvent}, not this run's {material} in {solvent}")
            continue
        age_h = (now - datetime.fromisoformat(r.made_at)).total_seconds() / 3600
        if age_h > _fixed(c, "SUBSTOCK_MAX_AGE_HOURS"):
            problems.append(f"{vial} was made {age_h:.0f} h ago (limit SUBSTOCK_MAX_AGE_HOURS = "
                            f"{_fixed(c, 'SUBSTOCK_MAX_AGE_HOURS'):g} h)")
            continue
        sources.append(dict(name=vial, component=r.component, conc=r.conc * stock_conc / r.stock_conc,
                            kind="substock", volume_ml=float(r.volume_ml), parent=r.parent,
                            parent_ml=float(r.parent_ml), diluent=r.diluent, diluent_ml=float(r.diluent_ml),
                            new=False, left_ml=max(0.0, volume - refill_ml[r.component]), reused=True,
                            **({"dye": dye} if dye else {})))
    # Top-ups need the parent; one that is not here now is replaced by the stock.
    def stock_vial(s):
        return c["SURFACTANT_STOCK_VIAL"] if s["component"] == "surfactant" else _dye_entry(c, s["dye"])["stock_vial"]
    present = {c["SURFACTANT_STOCK_VIAL"]} | {d["stock_vial"] for d in dye_entries(c)} | {s["name"] for s in sources}
    for s in sources:
        if s["parent"] not in present:
            stock_conc = _material(c, s["component"], s.get("dye"))[2]
            s["parent"] = stock_vial(s)
            s["parent_ml"] = s["volume_ml"] * s["conc"] / stock_conc
            s["diluent_ml"] = s["volume_ml"] - s["parent_ml"]
    return sources, problems


def starting_sources(c, reused):
    """Planner sources before the first batch: stocks plus reused substocks (None = stocks only)."""
    if not reused:
        return None
    return initial_sources(c) + [dict(s) for s in reused]


def reused_recipes(reused):
    """Recipes of reused substocks, so they can be topped up like new ones."""
    return pd.DataFrame([dict(name=s["name"], component=s["component"], conc=s["conc"], parent=s["parent"],
                              parent_ml=s["parent_ml"], diluent=s["diluent"], diluent_ml=s["diluent_ml"],
                              volume_ml=s["volume_ml"], batch=0) for s in reused or []],
                        columns=["name", "component", "conc", "parent", "parent_ml", "diluent",
                                 "diluent_ml", "volume_ml", "batch"])


def check_targets(c):
    """Pre-run: every target has a dye (several DYES) and all wells fit on the plate.
    Round-2 blocks are counted at their configured number of levels."""
    every = pd.concat([t for t in [configured_targets(c)] + [extra_block_targets(c, b, None)
                       for b in range(1, len(c["BATCH_SCHEDULES_MIN"]) + 1)] if not t.empty], ignore_index=True)
    if every.dye.isna().any() and len(dye_entries(c)) > 1:
        raise ValueError("With several DYES, every target row needs a dye")
    wells = plate_layout(c["WELLPLATE_TYPE"])["wells"]
    if len(every) > wells:
        raise ValueError(f"{len(every)} wells needed, the plate has {wells}")


def build_plan(config, reused=None):
    """Plan every configured batch without hardware.

    reused: leftover substocks from reusable_substocks() (None = none).
    Returns dict(wells=all wells, recipes=all substocks with the batch that makes
    them, sources=per-batch source lists with demand_ml).
    """
    c = resolve_stocks(config)
    validate_config(c)
    check_targets(c)
    rng = np.random.default_rng(_fixed(c, "RANDOMIZATION_SEED")) if _fixed(c, "RANDOMIZED_ORDER") else None
    sources, used = starting_sources(c, reused), set()
    all_wells, all_recipes, batch_sources = [], [], {}
    for batch in range(1, len(c["BATCH_SCHEDULES_MIN"]) + 1):
        wells, planned, recipes = plan_batch(c, batch, sources, used, rng)
        if wells.empty:
            continue
        used |= set(wells.well_index)
        all_wells.append(wells)
        all_recipes.append(recipes)
        batch_sources[batch] = planned
        sources = after_batch(planned)
    if not all_wells:
        raise ValueError("No wells configured")
    return dict(wells=pd.concat(all_wells, ignore_index=True),
                recipes=pd.concat([r for r in all_recipes if not r.empty] or all_recipes[:1],
                                  ignore_index=True),
                sources=batch_sources)


def total_demand(plan):
    """mL drawn from each vial over the whole plan."""
    demand = {}
    for sources in plan["sources"].values():
        for s in sources:
            demand[s["name"]] = demand.get(s["name"], 0.0) + s["demand_ml"]
    return demand


# ============================================================================
# MEASUREMENT
# ============================================================================

def read_protocols(c):
    """{dye: [(label, protocol path, kind, channels)]} from READS and robot_state/measurements.yaml,
    plus PLATE_READS: reads of every well (e.g. turbidity). kind is "endpoint" (one row per well,
    merged into results.csv; labels fluorescence / absorbance / the protocol name) or
    "spectrum" (wavelengths x wells, saved to spectra.csv; label = file stem)."""
    def entry(p):
        path = measurements.path(p, c["WELLPLATE_TYPE"])
        if p["kind"] in measurements.SPECTRUM_KINDS:
            return (Path(path).stem, path, "spectrum", None)
        label = ("fluorescence" if p["kind"] == "intensity" else "absorbance") if p["scope"] == "dye" else p["name"]
        return (label, path, "endpoint", list(p.get("channels") or []))

    out, plate = {}, []
    for d in dye_entries(c):
        reads = []
        for read in c["READS"]:
            p = measurements.resolve(read, d["dye"])
            if p is None or p["scope"] == "plate":
                continue
            reads.append(entry(p))
        out[d["dye"]] = reads
    for read in c["READS"]:
        if read in measurements.table()["protocols"] and measurements.protocol(read)["scope"] == "plate":
            plate.append(entry(measurements.protocol(read)))
    if plate:
        out[PLATE_READS] = plate
    return out


PLATE_READS = "_plate"  # read_protocols() key for reads of every well


def add_ratio(frame, dye):
    """Pyrene-style dyes (metric "ratio"): add ratio = first / second intensity channel
    (I1/I3 for pyrene, 373/384 nm) where both were read."""
    columns = measurements.ratio_columns(dye) if dye in measurements.dyes() else None
    if columns is None:
        return frame
    first, second = columns
    if first in frame and second in frame:
        frame = frame.copy()
        frame["ratio"] = frame[first] / frame[second].where(frame[second] != 0)
    return frame


def simulate_read(wells, label, c, rng, dye=None, channels=None):
    """Synthetic plate data in Cytation layout (index A1.., columns (protocol, channel)).

    Shapes only, not real values: dye binding K = 2 /mM to micellised surfactant
    (smooth over 5% of the CMC), and absorbance at 5e4 /M/cm over a 0.6 cm path.
    channels: the protocol's reader columns (default: the dye's intensity or absorbance)."""
    # No CMC guess (adaptive runs): put the simulated CMC 20x below the top reachable level.
    cmc = c["SURFACTANT_CMC_MM"] if c.get("SURFACTANT_CMC_MM") else top_surfactant_mM(c) / 20.0
    dye_uM = wells.dye_uM.to_numpy()
    scale = 0.05 * cmc
    micellar = scale * np.logaddexp(0.0, (wells.surfactant_mM.to_numpy() - cmc) / scale)
    bound = np.where(wells.matrix == "solvent", 1.0, 2.0 * micellar / (1 + 2.0 * micellar))
    noise = lambda n: 1 + 0.03 * rng.standard_normal(n)
    name = dye if dye and dye != PLATE_READS else dye_entries(c)[0]["dye"]
    if channels is None:
        kind = "intensity" if label == "fluorescence" else "absorbance"
        p = measurements.resolve(kind, name)
        channels = list(p["channels"]) if p else ["460", "750"]
    if label == "fluorescence":
        # every channel the protocol reads (pyrene: 334_373 and 334_384), e.g. 470_510.
        # Ratio dyes: the first channel gains less on binding, so the ratio falls (pyrene I1/I3).
        ratio_dye = name in measurements.dyes() and measurements.dye(name)["metric"] == "ratio"
        gain = lambda k: 1500 + 500 * k if ratio_dye else 2000 - 300 * k
        data = {channel: (50 + dye_uM * (100 + gain(k) * bound)) * noise(len(wells))
                for k, channel in enumerate(channels)}
    else:  # first channel carries the dye, the rest are baselines (e.g. 750 nm)
        data = {channel: (0.04 + dye_uM * 0.05 * 0.6 * noise(len(wells))) if k == 0 else np.full(len(wells), 0.04)
                for k, channel in enumerate(channels)}
    frame = pd.DataFrame(data, index=wells.well_position.to_numpy())
    frame.columns = pd.MultiIndex.from_tuples([(f"rep1_{label}", col) for col in frame.columns])
    return frame


def simulate_spectrum(wells, label, rng):
    """Synthetic spectrum in the reader's layout: Wavelengths column plus one column per
    well (shape only: a band at 460 nm scaled by dye)."""
    wavelengths = np.arange(400, 755, 5)
    band = np.exp(-0.5 * ((wavelengths - 460) / 25.0) ** 2)
    frame = pd.DataFrame({"Wavelengths": wavelengths})
    for w in wells.itertuples():
        frame[w.well_position] = 0.04 + w.dye_uM * 0.03 * band * (1 + 0.02 * rng.standard_normal(len(band)))
    frame.columns = pd.MultiIndex.from_tuples([(f"rep1_{label}", col) for col in frame.columns])
    return frame


def _well_label(value):
    text = str(value).strip()
    return f"{text[0].upper()}{int(text[1:])}"


def spectrum_to_long(raw, label):
    """Reader spectrum (Wavelengths + one column per well) -> rows of
    well_position, protocol, wavelength_nm, value."""
    frame = raw.dropna(how="all").copy()
    frame.columns = [col[1] if isinstance(col, tuple) else col for col in frame.columns]
    if "Wavelengths" not in frame.columns:
        return None  # not a spectrum: the caller warns and skips it
    long = frame.melt(id_vars="Wavelengths", var_name="well_position", value_name="value")
    long["well_position"] = long.well_position.map(_well_label)
    long.insert(1, "protocol", label)
    return long.rename(columns={"Wavelengths": "wavelength_nm"})[
        ["well_position", "protocol", "wavelength_nm", "value"]]


def raw_to_columns(raw, label):
    """Cytation frame -> well_position plus <label>_<channel> columns."""
    frame = raw.dropna(how="all").copy()  # rows padded in when spectra share the plate trip
    frame.columns = [f"{label}_{col[1] if isinstance(col, tuple) else col}" for col in frame.columns]
    frame.index = [_well_label(p) for p in frame.index]
    return frame.rename_axis("well_position").reset_index()


# ============================================================================
# EXECUTION
# ============================================================================

def _vial_list(value):
    """A refill setting as a list: one vial name, a list of them (used in order), or None (none)."""
    return [] if value is None else [value] if isinstance(value, str) else list(value)


def refillable(c):
    """{working vial: [refill vials, used in order]} for vials topped up from refill vials.
    A vial with no refill vials is left out: it is never refilled (used down to STOCK_RESERVE_ML)."""
    out = {c["SURFACTANT_STOCK_VIAL"]: _vial_list(c["SURFACTANT_REFILL_VIAL"]),
           c["DYE_SOLVENT_VIAL"]: _vial_list(c["SOLVENT_REFILL_VIAL"])}
    return {vial: refills for vial, refills in out.items() if refills}


def refill_table(c, recipes):
    """How each vial is refilled: {vial: dict(fill_ml, below_ml, how, recipe)}.
    how: "recipe" (top up in the recipe's ratio), "reservoir", or a list of refill vials.
    A vial not in the table is never refilled and keeps STOCK_RESERVE_ML."""
    table = {c["WATER_VIAL"]: dict(fill_ml=_fixed(c, "WATER_VIAL_FILL_ML"), below_ml=_WATER_VIAL_RESERVE_ML,
                                   how="reservoir", recipe=None)}
    for vial, refill in refillable(c).items():
        table[vial] = dict(fill_ml=_fixed(c, "STOCK_REFILL_TO_ML"), below_ml=_fixed(c, "STOCK_REFILL_BELOW_ML"),
                           how=refill, recipe=None)
    for r in recipes.itertuples():
        below = _fixed(c, "SURFACTANT_SUBSTOCK_REFILL_ML") if r.component == "surfactant" else _fixed(c, "DYE_SUBSTOCK_REFILL_ML")
        # A dilute recipe is topped up from lower down, so its top-up fits the vial (same as the
        # plan); every substock is drawn down to its level before a top-up (dispense_batch).
        level = refill_level(below, r.parent_ml / r.volume_ml, _fixed(c, "SUBSTOCK_MIN_TRANSFER_UL") / 1000,
                             _VIAL_CAPACITY_ML, WELL_MAX_UL / 1000)
        table[r.name] = dict(fill_ml=r.volume_ml, below_ml=level, how="recipe", recipe=r, dilute=level < below)
    return table


def _rule(c, table, vial):
    return table.get(vial, dict(fill_ml=None, below_ml=_fixed(c, "STOCK_RESERVE_ML"), how=None, recipe=None))


def refill_table_frame(table):
    """The refill table as rows, saved with the plan."""
    return pd.DataFrame([dict(vial=vial, fill_ml=r["fill_ml"], refill_below_ml=r["below_ml"],
                              refilled_from=(f"{r['recipe'].parent} + {r['recipe'].diluent}, recipe ratio"
                                             if r["how"] == "recipe" else
                                             ", ".join(r["how"]) if isinstance(r["how"], list) else r["how"]))
                         for vial, r in table.items()])


def check_vials(c, plan, inventory):
    """Before anything moves: vials exist, substock vials are empty, and the vials
    that are never refilled (dye stock, refill vials) hold enough for the whole run."""
    demand = total_demand(plan)
    refills = refillable(c)
    missing = sorted((set(demand) | {v for vials in refills.values() for v in vials}) - set(inventory.index))
    if missing:
        raise ValueError(f"Add these vials to {c['INPUT_VIAL_STATUS_FILE']}: {', '.join(missing)}")
    for recipe in plan["recipes"].itertuples():
        if inventory.loc[recipe.name, "vial_volume"] > 0.05:
            raise ValueError(f"Substock vial {recipe.name} must start empty "
                             f"(has {inventory.loc[recipe.name, 'vial_volume']:.2f} mL)")
    reserve = _fixed(c, "STOCK_RESERVE_ML")
    for d in dye_entries(c):
        need = demand.get(d["stock_vial"], 0.0)
        if need <= 0:
            continue
        have = inventory.loc[d["stock_vial"], "vial_volume"]
        if need + reserve > have + 1e-9:
            raise ValueError(f"{d['stock_vial']}: needs {need:.2f} mL + {reserve:g} mL reserve, has {have:.2f} mL")
    stock = c["SURFACTANT_STOCK_VIAL"]
    if stock not in refills and demand.get(stock, 0.0) > 0:  # no refill vial: the stock covers the run
        have = inventory.loc[stock, "vial_volume"]
        if demand[stock] + reserve > have + 1e-9:
            raise ValueError(f"{stock}: needs {demand[stock]:.2f} mL + {reserve:g} mL reserve, has {have:.2f} mL "
                             "(no SURFACTANT_REFILL_VIAL)")
    for vial, refills_for in refills.items():
        # The refill vials cover what the working vial can't, plus anything drawn from them directly.
        from_working = inventory.loc[vial, "vial_volume"] - _fixed(c, "STOCK_REFILL_BELOW_ML")
        need = max(0.0, demand.get(vial, 0.0) - from_working) + sum(demand.get(r, 0.0) for r in refills_for)
        have = sum(max(0.0, inventory.loc[r, "vial_volume"] - reserve) for r in refills_for)
        if need > have + 1e-9:
            raise ValueError(f"{', '.join(refills_for)}: the run needs {need:.2f} mL from them, they have "
                             f"{have:.2f} mL above their {reserve:g} mL reserve")


def _volume(lash_e, vial):
    return float(lash_e.nr_robot.get_vial_info(vial, "vial_volume"))


def _add_to_substock(lash_e, c, recipe, parent_ml, diluent_ml, table, label):
    """Add parent + diluent to a substock (make or top up), refilling the sources first."""
    ensure_volume(lash_e, c, recipe.parent, parent_ml, table)
    components = []
    if recipe.diluent == c["WATER_VIAL"]:  # water for substocks comes from the reservoir
        components.append({"reservoir": _fixed(c, "WATER_RESERVOIR"), "volume_mL": diluent_ml, "liquid": "water"})
    else:
        diluent = _solvent_vial_for(lash_e, c, recipe.diluent, diluent_ml)
        ensure_volume(lash_e, c, diluent, diluent_ml, table)
        components.append({"source_vial": diluent, "volume_mL": diluent_ml, "liquid": c["DYE_SOLVENT"]})
    liquid = c["SURFACTANT"] if recipe.component == "surfactant" else c["DYE_SOLVENT"]
    components.append({"source_vial": recipe.parent, "volume_mL": parent_ml, "liquid": liquid})
    lash_e.logger.info(f"{label} {recipe.name}: {parent_ml:.3f} mL {recipe.parent} + "
                       f"{diluent_ml:.3f} mL {recipe.diluent}")
    lash_e.nr_robot.create_substock(recipe.name, components, vortex_time=_fixed(c, "VORTEX_SECONDS"))


def _solvent_vial_for(lash_e, c, planned, need_ml):
    """The solvent vial to draw need_ml from: the planned one, or with several
    SOLVENT_REFILL_VIAL vials the first that still has need_ml above STOCK_RESERVE_ML."""
    vials = _vial_list(c["SOLVENT_REFILL_VIAL"])
    if planned not in vials or len(vials) == 1:
        return planned
    for vial in vials:
        if _volume(lash_e, vial) - need_ml >= _fixed(c, "STOCK_RESERVE_ML") - 1e-9:
            return vial
    return vials[-1]  # none has enough: ensure_volume reports it


def ensure_volume(lash_e, c, vial, need_ml, table):
    """Before drawing need_ml from vial: if the draw would take it below its refill level,
    refill it the way its refill_table row says, where possible. The refill level is only
    when to refill, not a limit: if the vial cannot be refilled (never refilled, refill vials
    empty) this warns and the draw goes ahead. North_Safe stops a draw the vial cannot give."""
    rule = _rule(c, table, vial)
    fill, below = rule["fill_ml"], rule["below_ml"]
    current = _volume(lash_e, vial)
    if current - need_ml >= below - 1e-9:
        return
    if fill is None:
        lash_e.logger.warning(f"{vial}: drawing {need_ml:.3f} mL of {current:.3f} mL takes it below "
                              f"{below:g} mL; it is not refilled")
        return
    if rule["how"] == "recipe":
        r = rule["recipe"]
        try:
            parent_ml, diluent_ml = top_up(fill, r.parent_ml / r.volume_ml, current,
                                           _fixed(c, "SUBSTOCK_MIN_TRANSFER_UL") / 1000, _VIAL_CAPACITY_ML)
        except ValueError as e:
            lash_e.logger.warning(f"{vial}: cannot top up ({e}); drawing {need_ml:.3f} mL of {current:.3f} mL")
            return
        _add_to_substock(lash_e, c, r, parent_ml, diluent_ml, table, "Topping up")
    elif rule["how"] == "reservoir":
        lash_e.nr_robot.refill_vial(vial, fill, reservoir=_fixed(c, "WATER_RESERVOIR"), liquid="water")
    else:
        # Refill vials in order: empty the first (down to its reserve) before the next.
        liquid = c["SURFACTANT"] if vial == c["SURFACTANT_STOCK_VIAL"] else c["DYE_SOLVENT"]
        for source in rule["how"]:
            current = _volume(lash_e, vial)
            add = min(fill - current, _volume(lash_e, source) - _fixed(c, "STOCK_RESERVE_ML"))
            if add >= _fixed(c, "SUBSTOCK_MIN_TRANSFER_UL") / 1000:  # a sliver left above the reserve: use the next source
                lash_e.logger.info(f"Refilling {vial} from {source}: +{add:.3f} mL")
                lash_e.nr_robot.refill_vial(vial, current + add, source_vial=source, liquid=liquid)
            if _volume(lash_e, vial) >= fill - 1e-9:
                break
    after = _volume(lash_e, vial)
    if after - need_ml < below - 1e-9:
        lash_e.logger.warning(f"{vial}: could not refill to {fill:g} mL (refill vials low); drawing "
                              f"{need_ml:.3f} mL of {after:.3f} mL, below its {below:g} mL refill level")


def dye_vials_to_vortex(c, reused):
    """Dye stocks and reused dye substocks: vortexed once before the first batch, since
    they may have settled (new substocks are vortexed when made or topped up)."""
    return ([d["stock_vial"] for d in dye_entries(c)]
            + [s["name"] for s in reused or [] if s["component"] != "surfactant"])


def vortex_dye_vials(lash_e, c, reused):
    for vial in dye_vials_to_vortex(c, reused):
        lash_e.logger.info(f"Vortexing {vial} ({_fixed(c, 'VORTEX_SECONDS')} s)")
        lash_e.nr_robot.vortex_vial(vial, _fixed(c, "VORTEX_SECONDS"))


def make_substocks(lash_e, c, recipes, table):
    for r in recipes.itertuples():
        _add_to_substock(lash_e, c, r, r.parent_ml, r.diluent_ml, table, "Making")


def component_volumes(c, wells, component):
    """{vial: Series of mL by well_index} for one component."""
    if component == "water":
        return {c["WATER_VIAL"]: wells.set_index("well_index").water_ul / 1000}
    if component == "solvent":
        return {c["DYE_SOLVENT_VIAL"]: wells.set_index("well_index").solvent_ul / 1000}
    out = {}
    for source, group in wells.dropna(subset=[f"{component}_source"]).groupby(f"{component}_source"):
        out[source] = group.set_index("well_index")[f"{component}_ul"] / 1000
    return out


def batch_pauses(c, batch):
    """{component: minutes} to wait after that component in this batch (DISPENSE_PAUSES)."""
    return {p["after"]: float(p["minutes"]) for p in c["DISPENSE_PAUSES"] if p["batch"] == batch}


def pause(lash_e, batch, component, minutes):
    """Wait `minutes` from now (logged for duration estimates; not waited in simulation)."""
    from workflows.helpers._planning_markers import mark_wait
    lash_e.logger.info(f"Batch {batch}: waiting {minutes:g} min after {component} before the next component")
    mark_wait(lash_e.logger, f"batch{batch}_after_{component}", minutes * 60)
    if not lash_e.simulate:
        time.sleep(minutes * 60)


def dispense_batch(lash_e, c, wells, table, batch):
    """Dispense each component in DISPENSE_ORDER. Each source vial's wells go in
    chunks that one fill can give; the vial is refilled before a chunk if needed.
    After a component listed in DISPENSE_PAUSES for this batch, wait before the
    next one (timed from the last well, so every well waits at least that long)."""
    liquids = {c["WATER_VIAL"]: "water", c["DYE_SOLVENT_VIAL"]: c["DYE_SOLVENT"]}
    pauses = batch_pauses(c, batch)
    for component in c["DISPENSE_ORDER"]:
        dispensed = False
        for vial, volumes in component_volumes(c, wells, component).items():
            volumes = volumes[volumes > 0]
            if volumes.empty:
                continue
            dispensed = True
            liquid = liquids.get(vial, c["SURFACTANT"] if component == "surfactant" else c["DYE_SOLVENT"])
            rule = _rule(c, table, vial)
            if rule["how"] == "recipe":
                # Substocks: chunks from the vial's volume at that moment (it may start part-full,
                # e.g. reused), topped up only near its refill level so the top-up fits the vial.
                chunks = draw_down_chunks(lash_e, c, vial, volumes, rule)
            else:
                chunks = ([volumes] if rule["fill_ml"] is None
                          else fill_chunks(volumes, rule["fill_ml"] - rule["below_ml"]))
            for chunk in chunks:
                ensure_volume(lash_e, c, vial, float(chunk.sum()), table)
                lash_e.nr_robot.dispense_from_vials_into_wellplate(
                    pd.DataFrame({vial: chunk}), liquid={vial: liquid}, well_plate_type=c["WELLPLATE_TYPE"])
        if component in pauses and dispensed:
            pause(lash_e, batch, component, pauses[component])


def draw_down_chunks(lash_e, c, vial, volumes, rule):
    """Chunks for a substock, whose top-up only fits once it is near its refill level.
    Yields one chunk at a time, sized from the vial's volume at that moment: the wells it holds
    above the level, or (when not even the next well fits) that one well, which ensure_volume
    then tops the vial up for (the vial is within one well of the level)."""
    left = list(volumes.index)
    while left:
        avail = _volume(lash_e, vial) - rule["below_ml"]
        take, total = [], 0.0
        for index in left:
            if take and total + volumes[index] > avail + 1e-9:
                break
            take.append(index)
            total += volumes[index]
            if total > avail + 1e-9:
                break   # the one well that does not fit: topped up first
        left = left[len(take):]
        yield volumes.loc[take]


def fill_chunks(volumes, max_ml):
    """Split wells into groups whose total fits in one vial fill."""
    chunks, current, total = [], [], 0.0
    for index, ml in volumes.items():
        if current and total + ml > max_ml:
            chunks.append(volumes.loc[current])
            current, total = [], 0.0
        current.append(index)
        total += ml
    if current:
        chunks.append(volumes.loc[current])
    return chunks


def measure_batch(lash_e, c, wells, batch, reads, rng, output_dir, earlier=None):
    """Read the batch on its schedule; return long results (one row per well x timepoint).

    results.csv (earlier batches + this batch so far) is rewritten after every read,
    so a run that stops partway keeps every read it made.

    reads: read_protocols(c) ({dye: reads}, one plate trip per dye with only that dye's
    wells), or one list of reads for every well."""
    from workflows.helpers._planning_markers import mark_clock_start, mark_wait_until
    from workflows.helpers._planning_markers import mark_wait
    groups = dict(reads) if isinstance(reads, dict) else {None: reads}
    plate_reads = groups.pop(PLATE_READS, [])
    results = []
    shake_first = [shake_seconds(c)]  # used by the batch's first plate trip only

    def read_parts(group_wells, group_reads, dye, minutes, read_at_holder):
        """One plate trip: (endpoint columns per well, or None); spectra are saved directly."""
        shake = shake_first.pop() if shake_first else None
        options = {"shake_seconds": shake} if shake else {}
        if shake:
            lash_e.logger.info(f"Batch {batch}: shaking {shake:g} s before the first read")
            mark_wait(lash_e.logger, f"batch{batch}_shake", shake + 25)  # shake + discarded read, for estimates
        raw = lash_e.measure_wellplate([r[1] for r in group_reads], group_wells.well_index.tolist(),
                                       plate_type=c["WELLPLATE_TYPE"], **options)
        read_at_holder.append(datetime.now().isoformat(timespec="seconds"))
        merged = group_wells[["well_position"]].copy()
        for label, path, kind, *rest in group_reads:
            channels = rest[0] if rest else None
            if raw is None:
                if not lash_e.simulate:
                    lash_e.logger.warning(f"No plate data for {label}, batch {batch}, t={minutes} min; "
                                          "continuing without it")
                    continue
                part = (simulate_spectrum(group_wells, label, rng) if kind == "spectrum"
                        else simulate_read(group_wells, label, c, rng, dye, channels))
            else:
                stem = Path(path).stem
                # measure_wellplate labels each protocol's columns rep1_<protocol file stem>
                part = raw[[col for col in raw.columns if col[0] == f"rep1_{stem}"]]
                if part.empty:
                    lash_e.logger.warning(f"No columns for {stem} in the plate data (batch {batch}, "
                                          f"t={minutes} min); continuing without it")
                    continue
            if kind == "spectrum":
                long = spectrum_to_long(part, label)
                if long is None:
                    lash_e.logger.warning(f"{label}: no Wavelengths column (is it a Spectrum protocol?); "
                                          f"batch {batch}, t={minutes} min not saved")
                    continue
                save_spectra(long, group_wells, batch, minutes, read_at_holder[-1], output_dir)
                continue
            columns = raw_to_columns(part, label)
            missing = [ch for ch in channels or [] if f"{label}_{ch}" not in columns]
            if missing:  # the .prt file reads something other than measurements.yaml says
                lash_e.logger.warning(f"{Path(path).name}: expected reader columns {missing} not in the data "
                                      f"(got {[col for col in columns if col != 'well_position']}); "
                                      "check robot_state/measurements.yaml")
            merged = merged.merge(columns, on="well_position", how="left", validate="one_to_one")
        return raw, merged
    t0 = time.monotonic()
    clock = f"batch{batch}"
    mark_clock_start(lash_e.logger, clock)
    schedule = c["BATCH_SCHEDULES_MIN"][batch - 1]
    for i, minutes in enumerate(schedule):
        mark_wait_until(lash_e.logger, clock, minutes * 60)
        wait = t0 + minutes * 60 - time.monotonic()
        if wait > 0 and not lash_e.simulate:
            time.sleep(wait)
        plate_columns = None
        if plate_reads:  # every well, one trip, before the per-dye reads
            raw, plate_columns = read_parts(wells, plate_reads, PLATE_READS, minutes, [])
            if raw is not None:
                raw.to_csv(output_dir / f"raw_batch{batch}_t{minutes}_plate.csv")
        for dye, dye_reads in groups.items():
            mine = wells if dye is None or len(groups) == 1 else wells[wells.dye == dye]
            if mine.empty:
                continue
            stamp = []
            raw, columns = read_parts(mine, dye_reads, dye, minutes, stamp)
            read_at = stamp[-1]
            merged = mine.merge(columns, on="well_position", how="left", validate="one_to_one")
            if plate_columns is not None:
                merged = merged.merge(plate_columns, on="well_position", how="left", validate="one_to_one")
            merged = add_ratio(merged, dye or dye_entries(c)[0]["dye"])
            merged["timepoint_min"] = minutes
            merged["elapsed_actual_min"] = (time.monotonic() - t0) / 60
            merged["read_at"] = read_at
            results.append(merged)
            pd.concat(list(earlier or []) + results, ignore_index=True).to_csv(output_dir / "results.csv", index=False)
            if raw is not None:
                suffix = "" if len(groups) == 1 else f"_{_slug(dye)}"
                raw.to_csv(output_dir / f"raw_batch{batch}_t{minutes}{suffix}.csv")
        lash_e.logger.info(f"Batch {batch}: read at t={minutes} min")
        if i + 1 < len(schedule):
            next_at = datetime.now() + timedelta(seconds=t0 + schedule[i + 1] * 60 - time.monotonic())
            after = f"next t={schedule[i + 1]} min at ~{next_at:%H:%M}"
        else:
            after = "batch done"
        _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME}: batch {batch} t={minutes} min read "
                                     f"({i + 1}/{len(schedule)}, {len(wells)} wells); {after}")
    return pd.concat(results, ignore_index=True)


def save_spectra(long, wells, batch, minutes, read_at, output_dir):
    """Append one spectrum read to spectra.csv (one row per well x wavelength), with the
    well's contents so it can be used on its own."""
    keys = [k for k in ("well_position", "block", "replicate", "matrix", "dye", "surfactant_mM", "dye_uM")
            if k in wells]
    rows = long.merge(wells[keys], on="well_position", how="left")
    rows.insert(0, "batch", batch)
    rows.insert(1, "timepoint_min", minutes)
    rows.insert(2, "read_at", read_at)
    path = output_dir / "spectra.csv"
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)


def _send_workflow_slack(lash_e, message):
    if lash_e.simulate:
        return
    try:
        import slack_agent
        if not slack_agent.safe_send_slack_message(message):
            lash_e.logger.warning("Slack notification was not delivered (non-fatal)")
    except Exception as error:
        lash_e.logger.warning(f"Slack notification failed (non-fatal): {error}")


def run_analysis(c, output_dir, started, simulate, logger):
    """Run analysis/surfactant_dye_cmc_analysis.py on the finished run (output_dir/analysis).
    Live runs first save the room environment (used for the evaporation estimate; the run
    logger saves it again at the very end). A failed analysis is a warning: the data are
    saved, and it can be rerun by hand."""
    from experiment_tracking.environment_metadata import export_environment
    if not simulate:
        try:
            export_environment(output_dir, started, datetime.now())
        except Exception as e:
            logger.warning(f"Could not save environment data before the analysis ({type(e).__name__}: {e})")
    entries = dye_entries(c)
    if len(entries) == 1:
        try:  # the analysis reads the dye and its stock from config.yaml
            import yaml
            path = output_dir / "config.yaml"
            saved = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
            saved.update(analysis_settings(c, entries[0]))
            path.write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not add the dye to config.yaml for the analysis ({type(e).__name__}: {e})")
        _analyze_one(c, output_dir, entries[0], logger)
        return
    # Several dyes: each gets its own folder (by_dye/<dye>) holding only its wells, analysed on its own.
    for d in entries:
        try:
            folder = split_by_dye(c, output_dir, d)
        except Exception as e:
            logger.warning(f"Could not prepare the {d['dye']} analysis ({type(e).__name__}: {e}); data are saved")
            continue
        _analyze_one(c, folder, d, logger)


def write_fit_checks(c, output_dir):
    """fit_checks.csv for surfactant_from_round blocks: per dye and read, one sigmoid's midpoint,
    onset, end and 10-90% width, a poor-fit flag, and, with no transition, why (from the 0 wells)."""
    from recommenders.cmc_window import FOUND_SNR, describe_flat, fit_check
    names = [b["name"] for b in c["BLOCKS"] if "surfactant_from_round" in b]
    path = output_dir / "results.csv"
    if not names or not path.exists():
        return None
    results, rows = pd.read_csv(path), []
    for name in names:
        for (dye, minutes), g in results[(results.block == name) & (results.dye_uM > 0)].groupby(["dye", "timepoint_min"]):
            column = measurements.metric_column(dye)
            if column not in g:
                continue
            g = g[np.isfinite(g[column])]
            check = fit_check(g.surfactant_mM.to_numpy(), g[column].to_numpy())
            row = dict(block=name, dye=dye, timepoint_min=minutes)
            if check is not None:
                row.update({k: check[k] for k in ("midpoint", "onset", "end", "width_fold", "snr", "poor_fit", "message")})
            if check is None or check["snr"] < FOUND_SNR:
                zero = g[g.surfactant_mM == 0][column].to_numpy()
                row["no_transition"] = describe_flat(g.surfactant_mM.to_numpy(), g[column].to_numpy(), zero,
                                                     measurements.cmc_direction(dye))
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "fit_checks.csv", index=False)
    return frame


def split_by_dye(c, output_dir, d):
    """output_dir/by_dye/<dye>/: results, spectra, planned wells and config for one dye,
    laid out like a single-dye run so the analysis can read it."""
    import shutil
    import yaml
    folder = output_dir / "by_dye" / _slug(d["dye"])
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("results.csv", "spectra.csv", "planned_wells.csv"):
        if (output_dir / name).exists():
            frame = pd.read_csv(output_dir / name)
            frame[frame.dye == d["dye"]].dropna(axis=1, how="all").to_csv(folder / name, index=False)
    env = output_dir / "environmental_metadata"
    if env.is_dir():
        shutil.copytree(env, folder / "environmental_metadata", dirs_exist_ok=True)
    single = {k: (v.item() if hasattr(v, "item") else v) for k, v in c.items() if k in _CONFIG_KEYS}
    single.update(analysis_settings(c, d), DYES=[{"dye": d["dye"], "stock_vial": d["stock_vial"]}])
    (folder / "config.yaml").write_text(yaml.safe_dump(single, sort_keys=False), encoding="utf-8")
    return folder


def analysis_settings(c, d):
    """Settings the analysis reads for one dye (it predates DYES): the dye, its stock and the surfactant stock."""
    return dict(DYE=d["dye"], DYE_STOCK_VIAL=d["stock_vial"], DYE_STOCK_UM=float(d["stock_uM"]),
                SURFACTANT_STOCK_MM=float(c["SURFACTANT_STOCK_MM"]))


def reads_absorbance(c, dye):
    """True if the dye's reads include its absorbance (endpoint) read."""
    return any(r[0] == "absorbance" for r in read_protocols(c).get(dye, []))


def _analyze_one(c, folder, d, logger):
    """analysis/surfactant_dye_cmc_analysis.py on one single-dye folder; a failure is a warning."""
    from analysis.surfactant_dye_cmc_analysis import analyze
    metric = measurements.metric_column(d["dye"])
    column, epsilon = measurements.absorbance(d["dye"]) if reads_absorbance(c, d["dye"]) else (None, None)
    try:
        analyze(folder, metric, column, epsilon, logger=logger)
    except Exception as e:
        logger.warning(f"{d['dye']} analysis failed ({type(e).__name__}: {e}); data are saved. Rerun: "
                       f"python analysis/surfactant_dye_cmc_analysis.py \"{folder}\" "
                       f"--fluorescence {metric} --absorbance {column} --epsilon {epsilon}")


def execute(config=None, show_gui=True):
    """Plan, make substocks, dispense and read each batch on one plate."""
    from master_usdl_coordinator import Lash_E
    lash_e = Lash_E(workflow_globals=globals(), workflow_name=_WORKFLOW_NAME,
                    config=config, show_gui=show_gui)
    if not lash_e._workflow_should_continue:
        return None
    logger, c = lash_e.logger, lash_e.workflow_config
    try:
        c = resolve_stocks(c)  # null stock concentrations -> status/stocks.csv
        lash_e.nr_robot.home_robot_components()
        if c["SIMULATE"] != lash_e.simulate:
            raise ValueError("Workflow and controller simulation modes do not match.")
        inventory = lash_e.nr_robot.VIAL_DF.set_index("vial_name")
        record_path = substock_record_path(lash_e.nr_robot.VIAL_FILE)
        record = load_substock_record(record_path)
        record, cleared = drop_empty_records(record, inventory)
        if cleared:
            save_substock_record(record, record_path)
            logger.info(f"Cleared substock records of emptied vials: {', '.join(cleared)}")
        reused, problems = reusable_substocks(c, inventory, record, datetime.now())
        if problems:
            raise ValueError("Empty these substock vials (and set them to 0 mL in "
                             f"{c['INPUT_VIAL_STATUS_FILE']}) or fix {record_path.name}: " + "; ".join(problems))
        for s in reused:
            logger.info(f"Reusing {s['name']}: {s['conc']:.4g} {_material(c, s['component'], s.get('dye'))[3]}, "
                        f"{inventory.loc[s['name'], 'vial_volume']:.2f} mL")
        for d in dye_entries(c):
            logger.info(f"{d['dye']}: stock {d['stock_vial']} at {d['stock_uM']:.4g} uM")
        logger.info(f"{c['SURFACTANT']}: stock {c['SURFACTANT_STOCK_VIAL']} at {c['SURFACTANT_STOCK_MM']:.4g} mM")
        plan = build_plan(c, reused)
        reads = read_protocols(c)
        wells = plan["wells"]
        for d in dye_entries(c):
            if reads_absorbance(c, d["dye"]):
                continue
            if not lash_e.simulate and ((wells.matrix == "solvent") & (wells.dye == d["dye"])).any():
                raise ValueError(f"{d['dye']}: solvent (stock-check) wells need an absorbance read in READS")
            logger.info(f"{d['dye']}: no absorbance read")
        if not lash_e.simulate:
            for path in {r[1] for dye_reads in reads.values() for r in dye_reads}:
                if not Path(path).is_file():
                    raise FileNotFoundError(path)
        check_vials(c, plan, inventory)
        try:
            lash_e.nr_track.inventory.plate_at("source_stack", c["WELLPLATE_TYPE"])
        except ValueError:
            raise ValueError(f"Load a {c['WELLPLATE_TYPE']} in the source stack before starting") from None

        # --- RUN STARTS: no raise below (warn and continue; North_Safe handles physical errors) ---
        mode = "SIMULATION" if lash_e.simulate else "LIVE"
        output_dir = (Path(__file__).resolve().parents[1] / "output" / _WORKFLOW_NAME /
                      f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{mode}_wells-{len(plan['wells'])}")
        output_dir.mkdir(parents=True, exist_ok=False)
        started = datetime.now()
        lash_e.save_run_info(output_dir)
        pd.DataFrame([dict(material=c["SURFACTANT"], vial=c["SURFACTANT_STOCK_VIAL"],
                           concentration=c["SURFACTANT_STOCK_MM"], units="mM")] +
                     [dict(material=d["dye"], vial=d["stock_vial"], concentration=d["stock_uM"], units="uM")
                      for d in dye_entries(c)]).to_csv(output_dir / "stocks_used.csv", index=False)
        plan["wells"].to_csv(output_dir / "planned_wells.csv", index=False)
        plan["recipes"].to_csv(output_dir / "planned_substocks.csv", index=False)
        reused_frame = reused_recipes(reused)
        reused_frame.to_csv(output_dir / "reused_substocks.csv", index=False)
        refill_table_frame(refill_table(c, pd.concat([reused_frame, plan["recipes"]], ignore_index=True))
                           ).to_csv(output_dir / "refill_table.csv", index=False)
        _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} started | {c['SURFACTANT']} + {', '.join(d['dye'] for d in dye_entries(c))} | "
                                     f"{len(plan['wells'])} wells | {len(plan['recipes'])} new substocks, "
                                     f"{len(reused)} reused")

        # Re-plan each batch as it runs, so a batch can use earlier results (extra_block_targets).
        rng = np.random.default_rng(_fixed(c, "RANDOMIZATION_SEED")) if _fixed(c, "RANDOMIZED_ORDER") else None
        read_rng = np.random.default_rng(0)
        sources, used, results = starting_sources(c, reused), set(), []
        made = [reused_frame] if not reused_frame.empty else []
        from scheduler.simulation_state import can_save
        save_record = can_save(lash_e.nr_robot, lash_e.nr_robot.VIAL_FILE)
        vortex_dye_vials(lash_e, c, reused)
        lash_e.grab_new_wellplate()
        for batch in range(1, len(c["BATCH_SCHEDULES_MIN"]) + 1):
            so_far = pd.concat(results, ignore_index=True) if results else None
            try:
                wells, planned, recipes = plan_batch(c, batch, sources, used, rng, so_far)
            except Exception as e:  # e.g. a round-2 fit that cannot be planned: keep the run going
                logger.warning(f"Batch {batch}: could not plan from earlier results ({type(e).__name__}: {e}); "
                               "using the pre-run (provisional) levels")
                wells, planned, recipes = plan_batch(c, batch, sources, used, rng)
            if wells.empty:
                continue
            logger.info(f"Batch {batch}: {len(wells)} wells, {len(recipes)} new substocks")
            try:
                recs = save_recommendations(c, so_far, output_dir, batch)
            except Exception as e:
                logger.warning(f"Batch {batch}: could not save the round-2 recommendation ({type(e).__name__}: {e})")
                recs = {}
            for name, rec in recs.items():
                levels = ", ".join(f"{v:.3g}" for v in rec["levels"])
                logger.info(f"Block {name}: {rec['decision']} from {rec['source']} ({rec['dye']}); "
                            f"levels {levels} mM")
                for w in rec["warnings"]:
                    logger.warning(f"Block {name}: {w}")
                if rec["decision"] != "provisional":
                    _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} round 2 ({name}): {rec['decision']}"
                                                 + (f"; {rec['warnings'][0]}" if rec["warnings"] else ""))
            if not recipes.empty:
                made.append(recipes)
            all_recipes = (pd.concat(made, ignore_index=True) if made  # every substock so far, for top-ups
                           else recipes)
            table = refill_table(c, all_recipes)
            make_substocks(lash_e, c, recipes, table)
            if not recipes.empty:
                # Record what each new substock holds, so later runs can reuse it.
                record = update_substock_record(record, record_rows(c, recipes, datetime.now()))
                if save_record:
                    save_substock_record(record, record_path)
            dispense_batch(lash_e, c, wells, table, batch)
            results.append(measure_batch(lash_e, c, wells, batch, reads, read_rng, output_dir, earlier=results))
            used |= set(wells.well_index)
            sources = after_batch(planned)
        lash_e.discard_used_wellplate()
        run_analysis(c, output_dir, started, lash_e.simulate, logger)
        try:
            checks = write_fit_checks(c, output_dir)
            for _, r in (checks if checks is not None else pd.DataFrame()).iterrows():
                if r.get("poor_fit") is True or isinstance(r.get("no_transition"), str):
                    logger.warning(f"{r['block']} {r['dye']} t={r['timepoint_min']:g} min: "
                                   f"{r.get('no_transition') if isinstance(r.get('no_transition'), str) else r['message']}")
        except Exception as e:
            logger.warning(f"Could not write fit_checks.csv ({type(e).__name__}: {e})")
        logger.info(f"Workflow complete; results in {output_dir}")
        _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} complete; results in {output_dir.name}")
        return output_dir
    except (Exception, KeyboardInterrupt) as e:
        logger.exception(f"Workflow failed with error: {e}")
        from workflows.helpers.interrupt_cleanup import cleanup_after_keyboard_interrupt
        cleanup_after_keyboard_interrupt(lash_e)
        if isinstance(e, KeyboardInterrupt):
            _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} interrupted by operator; cleanup attempted, review experiment log")
        raise


if __name__ == "__main__":
    execute()
