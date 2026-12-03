"""
Color matching by Bayesian optimization (one 96-well plate per campaign).

Question: what proportions of food dyes + water reproduce each of N target colors?
Spec: agreed in Slack with Owen, 2026-12-01 (built from a much simpler copy of the
surfactant_multidimensional_workflow loop). Plain description: docs/workflows/color_matching_bo.md.

Plate: N_TARGETS target wells (TARGET_WELLS), 1-2 water blanks (BLANK_WELLS), and dye + water
mixes in every other well, filled in well order. Every well holds WELL_VOLUME_UL; each dye
volume is a multiple of DISPENSE_STEP_UL and water makes up the rest.

Steps:
1. Setup check: fixed wells fit the plate (targets + blanks + INITIAL_WELLS <= 96), fixed
   compositions (targets when MAKE_TARGETS, the initial batch) fit the well and sit on the
   dispense grid. Later wells stay in range by the optimizer's grid (sum of dyes <= well).
2. Make the targets (MAKE_TARGETS: from TARGET_COMPOSITIONS; otherwise a person loads them by
   hand into TARGET_WELLS) and the blanks.
3. Initial batch: INITIAL_WELLS space-filling grid compositions, shared by all targets.
4. Read (plate -> Cytation -> back; MEASUREMENT_PROTOCOL_FILE shakes, then reads absorbance at
   WAVELENGTHS_NM). Only new wells are read; targets and blanks are read in the first read.
   Absorbance is blank-subtracted with the mean of the blank wells (first read).
5. Recommend: fit one shared composition -> absorbance model on every measured well, pick the
   unfinished target with the worst best distance (ties: round robin), propose up to
   BATCH_SIZE wells for it (cut to the free wells and to the target's remaining
   MAX_SEARCH_WELLS).
6. Dispense, read, repeat 5-6 until every target is done or the plate is full.
7. Finish: re-read targets (REREAD_TARGETS, drift check only); then one Cytation color imaging
   read (IMAGE_PROTOCOL_FILE) of the targets, blanks and each target's IMAGE_TOP_N closest wells by
   absorbance. Images are corrected (exposure, then flat field from the blanks; see
   tools/cytation_color_images.py) and the camera picks each target's final well among its
   candidates (smallest distance in camera absorbance R, G, B). Without images the absorbance best
   is the pick. Wells CSV, targets summary CSV, distance plot, image figure, Slack summary.

Targets: TARGET_COMPOSITIONS lists recipes, or "random" draws N_TARGETS different recipes at the
start (total dye a random step multiple in RANDOM_TARGET_TOTAL_UL, split among the dyes at random).

Objective: Euclidean distance between a sample's and a target's blank-subtracted absorbance
vectors. A target is matched when its best distance < MATCH_THRESHOLD_AU, and given up after
MAX_SEARCH_WELLS wells aimed at it. Target compositions are never given to the optimizer.

Simulation: the reader returns nothing, so absorbances are made up from each well's
composition (SIM_ABS_PER_UL, plus SIM_NOISE_AU noise). Only when SIMULATE is True; a live run
without reader data stops with an error.
"""
import sys
sys.path.append("../utoronto_demo")  # Always first, before any local imports

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from recommenders import color_matching_bo_recommender as rec

_WORKFLOW_NAME = Path(__file__).stem
_REPO = Path(__file__).resolve().parents[1]
_PLATE_WELLS = 96
_PLATE_COLUMNS = 12
_SIM_PLATE_BASELINE_AU = 0.04  # simulation only: empty-plate + water absorbance at every wavelength
_SIM_SEED = 0                  # simulation only: noise generator seed

SIMULATE = True
INPUT_VIAL_STATUS_FILE = "workflow_configs/color_matching_bo_vials.csv"
MEASUREMENT_PROTOCOL_FILE = r"C:\Protocols\Color_Matching_Peaks_96.prt"  # shake, then absorbance at the peaks
DYES = [  # name, stock vial, peak wavelength (guesses: check with a scan), liquids.yaml name
    {"name": "red", "vial": "red_dye", "peak_nm": 504, "liquid": "water"},
    {"name": "yellow", "vial": "yellow_dye", "peak_nm": 427, "liquid": "water"},
    {"name": "blue", "vial": "blue_dye", "peak_nm": 630, "liquid": "water"},
]
WATER_VIAL = "water"
WATER_RESERVOIR = 1            # pump that refills WATER_VIAL
WATER_VIAL_FILL_ML = 7.0       # WATER_VIAL is topped up to this before a dispense that needs it
VIAL_DEAD_ML = 2.0             # never drawn below this in any source vial
WAVELENGTHS_NM = None          # None = each dye's peak_nm, in DYES order
N_TARGETS = 4
TARGET_WELLS = ["A1", "B1", "C1", "D1"]
MAKE_TARGETS = True
# uL of each dye per target (water fills the rest), e.g. [{"red": 30, "yellow": 40, "blue": 0}, ...];
# or "random": new random recipes each run (RANDOM_TARGET_*). Hidden from the optimizer.
TARGET_COMPOSITIONS = "random"
RANDOM_TARGET_TOTAL_UL = [40, 80]  # random targets: total dye per target, uL (a random multiple of the step)
RANDOM_TARGET_SEED = None          # random targets: null = different targets every run
BLANK_WELLS = ["E1", "F1"]
WELL_VOLUME_UL = 250
DISPENSE_STEP_UL = 5
INITIAL_WELLS = 8
BATCH_SIZE = 4
MATCH_THRESHOLD_AU = 0.05
MAX_SEARCH_WELLS = 22
REREAD_TARGETS = "at_end"
EXPLORATION_BETA = 1.0
IMAGE_PROTOCOL_FILE = r"C:\Protocols\Color_Matching_Image_96.prt"  # color bright-field image; null = no imaging
IMAGE_TOP_N = 3                # at the end, image each target's N closest wells (by absorbance); camera picks
SIM_ABS_PER_UL = {             # simulation only, made up: AU per uL of dye in the well, by wavelength
    "red": {427: 0.002, 504: 0.010, 630: 0.0002},
    "yellow": {427: 0.010, 504: 0.003, 630: 0.0},
    "blue": {427: 0.0005, 504: 0.001, 630: 0.012},
}
SIM_NOISE_AU = 0.003           # simulation only: SD of the made-up reader noise

_CONFIG_KEYS = [
    "SIMULATE", "INPUT_VIAL_STATUS_FILE", "MEASUREMENT_PROTOCOL_FILE", "DYES", "WATER_VIAL",
    "WATER_RESERVOIR", "WATER_VIAL_FILL_ML", "VIAL_DEAD_ML", "WAVELENGTHS_NM", "N_TARGETS",
    "TARGET_WELLS", "MAKE_TARGETS", "TARGET_COMPOSITIONS", "RANDOM_TARGET_TOTAL_UL", "RANDOM_TARGET_SEED",
    "BLANK_WELLS", "WELL_VOLUME_UL", "DISPENSE_STEP_UL", "INITIAL_WELLS", "BATCH_SIZE", "MATCH_THRESHOLD_AU",
    "MAX_SEARCH_WELLS", "REREAD_TARGETS", "EXPLORATION_BETA", "IMAGE_PROTOCOL_FILE", "IMAGE_TOP_N",
    "SIM_ABS_PER_UL", "SIM_NOISE_AU",
]

_CONFIG_DOCS = {
    "SIMULATE": {"description": "Run without hardware; the scheduler sets this per job.",
                 "unit": None, "affects": []},
    "INPUT_VIAL_STATUS_FILE": {"description": "Vial layout CSV with the dye stock vials and the water vial.",
                               "unit": None, "affects": ["vials", "liquids"], "shares": "vial_layout"},
    "MEASUREMENT_PROTOCOL_FILE": {"description": "Cytation protocol: shake, then absorbance at every WAVELENGTHS_NM.",
                                  "unit": None, "affects": ["duration"]},
    "DYES": {"description": "Dye stocks: list of {name, vial, peak_nm, liquid}; any number of dyes, water fills the rest.",
             "unit": None, "affects": ["vials", "liquids", "tips"], "shares": "dye",
             "effect": "one fresh tip per dye per dispense round"},
    "WATER_VIAL": {"description": "Water vial used to fill every well to WELL_VOLUME_UL; refilled from WATER_RESERVOIR.",
                   "unit": None, "affects": ["vials", "liquids"]},
    "WATER_RESERVOIR": {"description": "Reservoir pump that refills WATER_VIAL.", "unit": None, "affects": ["liquids"]},
    "WATER_VIAL_FILL_ML": {"description": "WATER_VIAL is topped up to this volume when a dispense needs more.",
                           "unit": "mL", "affects": ["liquids", "duration"]},
    "VIAL_DEAD_ML": {"description": "Volume never drawn from a source vial.", "unit": "mL", "affects": ["liquids"]},
    "WAVELENGTHS_NM": {"description": "Absorbance wavelengths read and compared; null = each dye's peak_nm.",
                       "unit": "nm", "affects": []},
    "N_TARGETS": {"description": "Number of target colors on the plate (must match TARGET_WELLS).",
                  "unit": None, "affects": ["duration", "tips", "liquids"], "ask": True,
                  "effect": "each target gets up to MAX_SEARCH_WELLS wells"},
    "TARGET_WELLS": {"description": "Wells holding the target colors (e.g. A1).", "unit": None, "affects": []},
    "MAKE_TARGETS": {"description": "True: the robot makes the targets from TARGET_COMPOSITIONS; false: a person loads them by hand.",
                     "unit": None, "affects": ["tips", "liquids"]},
    "TARGET_COMPOSITIONS": {"description": "uL of each dye per target, in TARGET_WELLS order, or \"random\" (used when MAKE_TARGETS; hidden from the optimizer).",
                            "unit": "uL", "affects": ["liquids"], "ask": True},
    "RANDOM_TARGET_TOTAL_UL": {"description": "Random targets: [min, max] total dye per target; each target's total is a random step multiple in it.",
                               "unit": "uL", "affects": ["liquids"]},
    "RANDOM_TARGET_SEED": {"description": "Random targets: seed; null = different targets every run.",
                           "unit": None, "affects": []},
    "BLANK_WELLS": {"description": "1-2 water-only wells; their mean absorbance is subtracted from every well.",
                    "unit": None, "affects": ["liquids"]},
    "WELL_VOLUME_UL": {"description": "Total volume in every well.", "unit": "uL", "affects": ["liquids"]},
    "DISPENSE_STEP_UL": {"description": "Optimizer resolution: every dye volume is a multiple of this.",
                         "unit": "uL", "affects": ["liquids"]},
    "INITIAL_WELLS": {"description": "Space-filling compositions made before the optimizer starts, shared by all targets.",
                      "unit": None, "affects": ["duration", "tips", "liquids"]},
    "BATCH_SIZE": {"description": "Wells proposed per round (cut to the free wells left).", "unit": None,
                   "affects": ["duration", "tips"], "effect": "one plate read per round"},
    "MATCH_THRESHOLD_AU": {"description": "A target is matched when its best distance is below this.",
                           "unit": "AU", "affects": ["duration", "tips", "liquids"]},
    "MAX_SEARCH_WELLS": {"description": "Wells aimed at one target before it is given up.", "unit": None,
                         "affects": ["duration", "tips", "liquids"],
                         "effect": "sample wells <= min(96 - fixed wells, N_TARGETS * MAX_SEARCH_WELLS + INITIAL_WELLS)"},
    "REREAD_TARGETS": {"description": "Re-read the target wells as a drift check.", "unit": None,
                       "choices": ["never", "each_round", "at_end"], "affects": ["duration"]},
    "EXPLORATION_BETA": {"description": "Optimizer exploration weight (0 = trust the model's prediction only).",
                         "unit": None, "affects": []},
    "IMAGE_PROTOCOL_FILE": {"description": "Cytation color bright-field imaging protocol for the final pick; null = no imaging (absorbance picks).",
                            "unit": None, "affects": ["duration"], "effect": "one ~1 min imaging read at the end"},
    "IMAGE_TOP_N": {"description": "Closest wells per target (by absorbance) imaged at the end; the camera picks among them.",
                    "unit": None, "affects": ["duration"]},
    "SIM_ABS_PER_UL": {"description": "Simulation only: made-up absorbance per uL of each dye at each wavelength.",
                       "unit": "AU/uL", "affects": []},
    "SIM_NOISE_AU": {"description": "Simulation only: SD of the made-up reader noise.", "unit": "AU", "affects": []},
}

_PRODUCT_VIALS = []


# ---------------------------------------------------------------- plate and settings

def well_label(index):
    return f"{chr(ord('A') + index // _PLATE_COLUMNS)}{index % _PLATE_COLUMNS + 1}"


def well_index(label):
    text = str(label).strip().upper()
    match = re.fullmatch(r"([A-H])0*(\d{1,2})", text)
    if not match or not 1 <= int(match.group(2)) <= _PLATE_COLUMNS:
        raise ValueError(f"Not a 96-well label: {label!r}")
    return (ord(match.group(1)) - ord("A")) * _PLATE_COLUMNS + int(match.group(2)) - 1


def dye_names(c):
    return [d["name"] for d in c["DYES"]]


def wavelengths(c):
    if c["WAVELENGTHS_NM"] is None:
        return [int(d["peak_nm"]) for d in c["DYES"]]
    return [int(w) for w in c["WAVELENGTHS_NM"]]


def _on_step(value, step):
    return abs(value / step - round(value / step)) < 1e-9


def composition_problems(comp, c, label):
    """Problems with one fixed composition {dye: uL}: unknown dyes, off-grid, overfull."""
    problems = []
    names = dye_names(c)
    unknown = sorted(set(comp) - set(names))
    if unknown:
        problems.append(f"{label}: unknown dyes {unknown}")
    for name in names:
        if name not in comp:
            problems.append(f"{label}: no volume for {name}")
            continue
        value = comp[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            problems.append(f"{label}: {name} volume must be a number >= 0 uL, got {value!r}")
        elif not _on_step(value, c["DISPENSE_STEP_UL"]):
            problems.append(f"{label}: {name} {value} uL is not a multiple of {c['DISPENSE_STEP_UL']} uL")
    total = sum(v for v in comp.values() if isinstance(v, (int, float)) and not isinstance(v, bool))
    if total > c["WELL_VOLUME_UL"] + 1e-9:
        problems.append(f"{label}: dyes total {total} uL > well volume {c['WELL_VOLUME_UL']} uL")
    return problems


def random_target_problems(c):
    """Problems with the random-target settings (TARGET_COMPOSITIONS "random")."""
    p = []
    if c["MAKE_TARGETS"] is not True:
        p.append('TARGET_COMPOSITIONS "random" needs MAKE_TARGETS true (the robot makes them)')
    span = c["RANDOM_TARGET_TOTAL_UL"]
    numbers = isinstance(span, list) and len(span) == 2 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in span)
    if not numbers or not 0 < span[0] <= span[1] <= c["WELL_VOLUME_UL"]:
        p.append("RANDOM_TARGET_TOTAL_UL must be [min, max] with 0 < min <= max <= WELL_VOLUME_UL")
    elif not random_target_totals(c).size:
        p.append(f"RANDOM_TARGET_TOTAL_UL {span} holds no multiple of DISPENSE_STEP_UL")
    seed = c["RANDOM_TARGET_SEED"]
    if seed is not None and (type(seed) is not int or seed < 0):
        p.append("RANDOM_TARGET_SEED must be null or an integer >= 0")
    return p


def random_target_totals(c):
    """Allowed total dye volumes (uL) for a random target: step multiples in RANDOM_TARGET_TOTAL_UL."""
    lo, hi = c["RANDOM_TARGET_TOTAL_UL"]
    step = c["DISPENSE_STEP_UL"]
    units = np.arange(int(np.ceil(lo / step - 1e-9)), int(np.floor(hi / step + 1e-9)) + 1)
    return units[units > 0] * step


def random_target_compositions(c, rng):
    """N_TARGETS different random recipes {dye: uL}: a random total from random_target_totals,
    split among the dyes at random proportions, in whole dispense steps."""
    names, step = dye_names(c), c["DISPENSE_STEP_UL"]
    totals = random_target_totals(c)
    comps = []
    for _ in range(1000):
        if len(comps) == c["N_TARGETS"]:
            return comps
        units = int(round(rng.choice(totals) / step))
        split = rng.multinomial(units, rng.dirichlet(np.ones(len(names))))
        comp = {n: float(u * step) for n, u in zip(names, split)}
        if comp not in comps:
            comps.append(comp)
    raise ValueError(f"Could not make {c['N_TARGETS']} different random targets from RANDOM_TARGET_TOTAL_UL")


def with_targets(c, rng):
    """The settings with TARGET_COMPOSITIONS made concrete: random recipes drawn here (checked
    like fixed ones), otherwise unchanged. Returns a new dict."""
    if c["TARGET_COMPOSITIONS"] != "random":
        return c
    comps = random_target_compositions(c, rng)
    problems = [q for name, comp in zip(target_names(c), comps)
                for q in composition_problems(comp, c, f"target {name}")]
    if problems:
        raise ValueError("Random targets:\n  " + "\n  ".join(problems))
    return {**c, "TARGET_COMPOSITIONS": comps}


def validate_settings(c):
    """Setup check (spec 'Safety'). Raises ValueError listing every problem."""
    p = []
    dyes = c["DYES"]
    if not isinstance(dyes, list) or not dyes:
        raise ValueError("DYES must be a non-empty list")
    for d in dyes:
        if not isinstance(d, dict) or set(d) != {"name", "vial", "peak_nm", "liquid"}:
            raise ValueError(f"Each DYES entry needs exactly name, vial, peak_nm, liquid: {d!r}")
    names = dye_names(c)
    if len(set(names)) != len(names) or "water" in names:
        p.append("DYES names must be unique and not 'water'")
    vials = [d["vial"] for d in dyes] + [c["WATER_VIAL"]]
    if len(set(vials)) != len(vials):
        p.append("Dye vials and WATER_VIAL must all be different")
    for key in ("WELL_VOLUME_UL", "DISPENSE_STEP_UL", "MATCH_THRESHOLD_AU", "WATER_VIAL_FILL_ML"):
        if isinstance(c[key], bool) or not isinstance(c[key], (int, float)) or c[key] <= 0:
            p.append(f"{key} must be a number > 0")
    for key in ("VIAL_DEAD_ML", "EXPLORATION_BETA"):
        if isinstance(c[key], bool) or not isinstance(c[key], (int, float)) or c[key] < 0:
            p.append(f"{key} must be a number >= 0")
    for key in ("N_TARGETS", "INITIAL_WELLS", "BATCH_SIZE", "MAX_SEARCH_WELLS", "IMAGE_TOP_N"):
        if type(c[key]) is not int or c[key] < 1:
            p.append(f"{key} must be an integer >= 1")
    if type(c["MAKE_TARGETS"]) is not bool:
        p.append("MAKE_TARGETS must be true or false")
    if c["IMAGE_PROTOCOL_FILE"] is not None and (not isinstance(c["IMAGE_PROTOCOL_FILE"], str)
                                                 or not c["IMAGE_PROTOCOL_FILE"].strip()):
        p.append("IMAGE_PROTOCOL_FILE must be a file path or null")
    if c["TARGET_COMPOSITIONS"] == "random":
        p.extend(random_target_problems(c))
    if c["REREAD_TARGETS"] not in ("never", "each_round", "at_end"):
        p.append("REREAD_TARGETS must be never, each_round or at_end")
    wl = c["WAVELENGTHS_NM"]
    if wl is not None and (not isinstance(wl, list) or not wl or len(set(wl)) != len(wl)):
        p.append("WAVELENGTHS_NM must be null or a list of different wavelengths")
    if p:
        raise ValueError("Settings problems:\n  " + "\n  ".join(p))

    targets, blanks = list(c["TARGET_WELLS"]), list(c["BLANK_WELLS"])
    if len(targets) != c["N_TARGETS"]:
        p.append(f"N_TARGETS is {c['N_TARGETS']} but TARGET_WELLS lists {len(targets)} wells")
    if not 1 <= len(blanks) <= 2:
        p.append("BLANK_WELLS must list 1 or 2 wells")
    try:
        fixed = [well_index(w) for w in targets + blanks]
        if len(set(fixed)) != len(fixed):
            p.append("TARGET_WELLS and BLANK_WELLS must all be different wells")
    except ValueError as error:
        p.append(str(error))
    n_fixed = len(targets) + len(blanks) + c["INITIAL_WELLS"]
    if n_fixed > _PLATE_WELLS:
        p.append(f"Targets + blanks + INITIAL_WELLS = {n_fixed} > {_PLATE_WELLS} wells")
    if c["MAKE_TARGETS"] and c["TARGET_COMPOSITIONS"] != "random":  # random ones are checked when made
        comps = c["TARGET_COMPOSITIONS"]
        if not isinstance(comps, list) or len(comps) != len(targets):
            p.append(f"MAKE_TARGETS needs one TARGET_COMPOSITIONS entry per target well ({len(targets)})")
        else:
            for name, comp in zip(target_names(c), comps):
                p.extend(composition_problems(comp, c, f"target {name}"))
    if not p:
        try:
            initial = initial_compositions(c)
        except ValueError as error:
            p.append(f"Initial batch: {error}")
        else:
            for i, row in enumerate(initial):
                p.extend(composition_problems(dict(zip(names, row.tolist())), c, f"initial well {i + 1}"))
    if p:
        raise ValueError("Settings problems:\n  " + "\n  ".join(p))


def validate_simulation_settings(c):
    """SIM_ABS_PER_UL must give every dye at every wavelength (simulation only)."""
    table = c["SIM_ABS_PER_UL"]
    missing = [f"{name}@{nm}" for name in dye_names(c) for nm in wavelengths(c)
               if name not in table or (nm not in table[name] and str(nm) not in table[name])]
    if missing:
        raise ValueError(f"SIM_ABS_PER_UL is missing {missing}")
    if not c["MAKE_TARGETS"] and (not isinstance(c["TARGET_COMPOSITIONS"], list)
                                  or len(c["TARGET_COMPOSITIONS"]) != c["N_TARGETS"]):
        raise ValueError("Simulating hand-loaded targets needs TARGET_COMPOSITIONS to make up their readings")


def target_names(c):
    return [f"T{i + 1}" for i in range(len(c["TARGET_WELLS"]))]


def sample_well_order(c):
    """Free wells for samples, in plate order."""
    reserved = {well_index(w) for w in list(c["TARGET_WELLS"]) + list(c["BLANK_WELLS"])}
    return [i for i in range(_PLATE_WELLS) if i not in reserved]


def initial_compositions(c):
    """INITIAL_WELLS space-filling grid compositions (no all-water point; the blanks cover it)."""
    n = len(c["DYES"])
    design = rec.initial_design(c["INITIAL_WELLS"] + 1, n, c["DISPENSE_STEP_UL"], c["WELL_VOLUME_UL"])
    design = design[design.sum(axis=1) > 0]
    return design[: c["INITIAL_WELLS"]]


def _rows(c, indices, kind, compositions, round_no, target=None, aimed_at=None):
    names = dye_names(c)
    rows = []
    for idx, comp in zip(indices, compositions):
        row = {"well_index": int(idx), "well": well_label(idx), "type": kind, "round": round_no,
               "target": target[len(rows)] if isinstance(target, list) else target, "aimed_at": aimed_at}
        if comp is None:
            row.update({f"{n}_ul": np.nan for n in names})
            row["water_ul"] = np.nan
        else:
            values = [float(comp[n]) for n in names] if isinstance(comp, dict) else [float(v) for v in comp]
            row.update({f"{n}_ul": v for n, v in zip(names, values)})
            row["water_ul"] = float(c["WELL_VOLUME_UL"]) - sum(values)
        rows.append(row)
    return rows


def first_round_wells(c):
    """Round 0: targets, blanks and the initial batch, as a DataFrame."""
    names = target_names(c)
    t_idx = [well_index(w) for w in c["TARGET_WELLS"]]
    # Hand-loaded targets have unknown compositions (blank in the table).
    known = c["TARGET_COMPOSITIONS"] if c["MAKE_TARGETS"] else [None] * len(names)
    rows = _rows(c, t_idx, "target", known, 0, target=names)
    rows += _rows(c, [well_index(w) for w in c["BLANK_WELLS"]], "blank",
                  [np.zeros(len(c["DYES"]))] * len(c["BLANK_WELLS"]), 0)
    initial = initial_compositions(c)
    rows += _rows(c, sample_well_order(c)[: len(initial)], "sample", initial, 0)
    return pd.DataFrame(rows)


def dispense_table(c, wells):
    """Wells to dispense -> mL table (one column per source vial, index = well index).

    Hand-loaded targets are not dispensed. Water is first; all-zero columns are dropped.
    """
    todo = wells if c["MAKE_TARGETS"] else wells[wells["type"] != "target"]
    todo = todo.set_index("well_index")
    table = pd.DataFrame({c["WATER_VIAL"]: todo["water_ul"] / 1000.0}, index=todo.index)
    for d in c["DYES"]:
        table[d["vial"]] = todo[f"{d['name']}_ul"] / 1000.0
    if table.isna().any().any():
        raise ValueError("Missing volumes in the dispense table")
    return table.loc[:, (table > 0).any()]


# ---------------------------------------------------------------- readings and analysis

def simulate_reads(c, wells, rng):
    """Simulation only: made-up raw absorbance from composition (baseline + Beer-Lambert + noise)."""
    out = pd.DataFrame(index=wells["well"].values)
    table = c["SIM_ABS_PER_UL"]
    for nm in wavelengths(c):
        values = np.full(len(wells), _SIM_PLATE_BASELINE_AU)
        for name in dye_names(c):
            per_ul = table[name][nm] if nm in table[name] else table[name][str(nm)]
            ul = wells[f"{name}_ul"].to_numpy(dtype=float)
            if np.isnan(ul).any():
                raise ValueError("Simulated reads need a composition for every well")
            values = values + per_ul * ul
        out[f"abs_{nm}_raw"] = values + rng.normal(0.0, c["SIM_NOISE_AU"], len(wells))
    return out


def parse_reader_data(raw, wavelength_list):
    """Cytation frame (rows = wells, columns = (rep_protocol, measurement)) -> abs_<nm>_raw by well label.

    Each wavelength must match exactly one measurement column (the number appears in its name).
    """
    if raw is None or raw.empty:
        raise ValueError("No reader data")
    frame = raw.dropna(how="all")
    names = [str(col[-1]) if isinstance(col, tuple) else str(col) for col in frame.columns]
    out = pd.DataFrame(index=[well_label(well_index(w)) for w in frame.index])
    for nm in wavelength_list:
        pattern = re.compile(rf"(?<!\d){int(nm)}(?!\d)")
        hits = [k for k, name in enumerate(names) if pattern.search(name)]
        if len(hits) != 1:
            raise ValueError(f"Expected one reader column for {nm} nm, found {len(hits)} in {names}")
        out[f"abs_{nm}_raw"] = pd.to_numeric(frame.iloc[:, hits[0]], errors="raise").to_numpy()
    # The reader reports an over-range reading as a large negative number (about -636).
    over = out.index[(out < 0).any(axis=1)].tolist()
    if over:
        raise ValueError(f"Reader over range (negative raw absorbance) in wells {over}; "
                         f"dilute the dye stocks and restart")
    return out


def merge_reads(wells, reads, wavelength_list):
    """Put raw reads into the wells table (by well label). Every read well must be present."""
    missing = sorted(set(reads.index) - set(wells["well"]))
    if missing:
        raise ValueError(f"Reads for wells not in the table: {missing}")
    wells = wells.copy()
    for nm in wavelength_list:
        col = f"abs_{nm}_raw"
        if col not in wells:
            wells[col] = np.nan
        mapped = wells["well"].map(reads[col])
        wells[col] = mapped.where(mapped.notna(), wells[col])
    return wells


def blank_baseline(wells, wavelength_list):
    blanks = wells[wells["type"] == "blank"]
    values = blanks[[f"abs_{nm}_raw" for nm in wavelength_list]]
    if blanks.empty or values.isna().any().any():
        raise ValueError("Blank wells have no readings")
    return values.mean().to_numpy()


def analyze(wells, c):
    """Blank-subtract, then distance of every sample to every target and to its aimed target."""
    wl = wavelengths(c)
    wells = wells.copy()
    base = blank_baseline(wells, wl)
    for nm, b in zip(wl, base):
        wells[f"abs_{nm}"] = wells[f"abs_{nm}_raw"] - b
    cols = [f"abs_{nm}" for nm in wl]
    targets = wells[wells["type"] == "target"].set_index("target")
    if targets[cols].isna().any().any():
        raise ValueError("Target wells have no readings")
    samples = wells["type"] == "sample"
    for name, vector in targets[cols].iterrows():
        wells[f"dist_{name}"] = np.where(
            samples, np.linalg.norm(wells[cols].to_numpy() - vector.to_numpy(), axis=1), np.nan)
    wells["distance"] = [row[f"dist_{row['aimed_at']}"] if isinstance(row["aimed_at"], str) else np.nan
                         for _, row in wells.iterrows()]
    return wells


def target_status(wells, c):
    """One row per target: best well, recipe, distance, wells aimed, matched, done."""
    names = dye_names(c)
    samples = wells[(wells["type"] == "sample") & wells["abs_" + str(wavelengths(c)[0])].notna()]
    rows = []
    for name, tw in zip(target_names(c), c["TARGET_WELLS"]):
        aimed = int((wells["aimed_at"] == name).sum())
        dist = samples[f"dist_{name}"]
        if dist.notna().any():
            best = samples.loc[dist.idxmin()]
            best_d = float(dist.min())
            recipe = _recipe(best, names)
            best_well = best["well"]
        else:
            best_d, recipe, best_well = np.inf, "", ""
        matched = best_d < c["MATCH_THRESHOLD_AU"]
        rows.append({"target": name, "target_well": tw, "best_well": best_well, "best_recipe": recipe,
                     "best_distance_au": best_d, "matched": bool(matched), "wells_aimed": aimed,
                     "done": bool(matched or aimed >= c["MAX_SEARCH_WELLS"])})
    return pd.DataFrame(rows)


def pick_target(status, last_target=None):
    """Unfinished target with the worst (largest) best distance; ties go round robin after last_target."""
    open_ = status[~status["done"]]
    if open_.empty:
        return None
    worst = open_["best_distance_au"].max()
    tied = open_[np.isclose(open_["best_distance_au"], worst, rtol=0, atol=1e-12)
                 | (open_["best_distance_au"] == worst)]["target"].tolist()
    if len(tied) == 1 or last_target is None:
        return tied[0]
    order = status["target"].tolist()
    start = order.index(last_target)
    for step in range(1, len(order) + 1):
        candidate = order[(start + step) % len(order)]
        if candidate in tied:
            return candidate
    return tied[0]


def batch_size_for(c, status, target, free_wells):
    aimed = int(status.set_index("target").at[target, "wells_aimed"])
    return max(0, min(c["BATCH_SIZE"], free_wells, c["MAX_SEARCH_WELLS"] - aimed))


def training_data(wells, c):
    """Known-composition measured wells (samples and blanks) -> (x uL, y blank-subtracted AU)."""
    names, wl = dye_names(c), wavelengths(c)
    known = wells[wells["type"].isin(["sample", "blank"])].dropna(subset=[f"abs_{nm}" for nm in wl])
    return known[[f"{n}_ul" for n in names]].to_numpy(float), known[[f"abs_{nm}" for nm in wl]].to_numpy(float)


def stop_reason(status, free_wells):
    if status["done"].all():
        return "all targets done"
    if free_wells <= 0:
        return "plate full"
    return None


def _recipe(row, names):
    if pd.isna(row["water_ul"]):
        return "unknown (loaded by hand)"
    return ", ".join(f"{n} {row[f'{n}_ul']:g}" for n in names) + f", water {row['water_ul']:g} uL"


# ---------------------------------------------------------------- final images (camera pick)

_CAM_COLS = ["cam_abs_R", "cam_abs_G", "cam_abs_B"]


def image_candidates(wells, c):
    """{target: its IMAGE_TOP_N measured sample wells closest by absorbance, closest first}."""
    samples = wells[wells["type"] == "sample"]
    return {t: samples.dropna(subset=[f"dist_{t}"]).nsmallest(c["IMAGE_TOP_N"], f"dist_{t}")["well"].tolist()
            for t in target_names(c)}


def wells_to_image(wells, candidates):
    """Well indices to image: targets, blanks and every candidate (each once, plate order)."""
    keep = set(wells.loc[wells["type"].isin(["target", "blank"]), "well"])
    keep |= {w for ws in candidates.values() for w in ws}
    return sorted(int(i) for i in wells.loc[wells["well"].isin(keep), "well_index"])


def add_camera_results(wells, images, c):
    """Camera absorbance (R, G, B) per imaged well and camera distance of each sample to each target."""
    wells = wells.copy()
    for i, col in enumerate(_CAM_COLS):
        wells[col] = wells["well"].map(lambda w: images[w]["camera_abs"][i] if w in images else np.nan)
    targets = wells[wells["type"] == "target"].set_index("target")
    if targets[_CAM_COLS].isna().any().any():
        raise ValueError("Target wells have no camera reading")
    samples = (wells["type"] == "sample") & wells[_CAM_COLS].notna().all(axis=1)
    for name, vector in targets[_CAM_COLS].iterrows():
        wells[f"cam_dist_{name}"] = np.where(
            samples, np.linalg.norm(wells[_CAM_COLS].to_numpy() - vector.to_numpy(), axis=1), np.nan)
    return wells


def final_summary(status, wells, c, candidates=None, pick_method="absorbance"):
    """Per target: the picked well (camera among `candidates` when camera results exist, else the
    absorbance best), its recipe and distances, the absorbance best, and the target's own recipe.
    'matched' is the search result (absorbance distance below MATCH_THRESHOLD_AU)."""
    names = dye_names(c)
    by_well = wells.set_index("well")
    out = status.copy().rename(columns={"best_well": "absorbance_best_well", "best_recipe": "absorbance_best_recipe",
                                        "best_distance_au": "absorbance_best_distance_au"})
    rows = []
    for r in out.itertuples():
        pick, cam_d, method = r.absorbance_best_well, np.nan, pick_method
        if candidates is not None:
            cams = {w: by_well.at[w, f"cam_dist_{r.target}"] for w in candidates[r.target]}
            cams = {w: d for w, d in cams.items() if pd.notna(d)}
            if cams:
                pick = min(cams, key=cams.get)
                cam_d = float(cams[pick])
            else:
                method = "absorbance (no camera reading)"
        rows.append({
            "target_recipe": _recipe(by_well.loc[r.target_well], names),
            "picked_well": pick,
            "picked_recipe": _recipe(by_well.loc[pick], names) if pick else "",
            "picked_absorbance_distance_au": float(by_well.at[pick, f"dist_{r.target}"]) if pick else np.inf,
            "picked_camera_distance_au": cam_d,
            "pick_method": method,
        })
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["result"] = np.where(out["matched"], "matched", "not matched")
    out["sample_wells_total"] = int((wells["type"] == "sample").sum())
    return out.drop(columns=["done"])


def _short_recipe(row, names):
    if pd.isna(row["water_ul"]):
        return "loaded by hand"
    return " ".join(f"{n[0].upper()}{row[f'{n}_ul']:g}" for n in names) + " uL"


def image_figure(summary, wells, images, c, path):
    """Corrected images: per target, the target, the picked well and (if different) the absorbance best."""
    from tools.cytation_color_images import figure
    names = dye_names(c)
    by_well = wells.set_index("well")

    def caption(well, role, target):
        text = f"{well} {role}\n{_short_recipe(by_well.loc[well], names)}"
        if role != "target":
            text += (f"\ncam {by_well.at[well, f'cam_dist_{target}']:.3f} | "
                     f"abs {by_well.at[well, f'dist_{target}']:.3f} AU")
        return text

    rows = []
    for r in summary.itertuples():
        panels = [(images[r.target_well]["transmittance"], caption(r.target_well, "target", r.target))]
        same = r.picked_well == r.absorbance_best_well
        panels.append((images[r.picked_well]["transmittance"],
                       caption(r.picked_well, "camera + absorbance pick" if same else "camera pick", r.target)))
        if not same:
            panels.append((images[r.absorbance_best_well]["transmittance"],
                           caption(r.absorbance_best_well, "absorbance pick", r.target)))
        rows.append({"label": f"{r.target} ({r.result})", "panels": panels})
    return figure(rows, path, "Targets vs picked matches (corrected Cytation images)")


def save_images(images, folder, output_dir):
    """Corrected PNG per imaged well, plus camera readings and exposures, in output_dir/images/."""
    from tools.cytation_color_images import CHANNELS, save_png
    out = output_dir / "images"
    out.mkdir(exist_ok=True)
    rows = []
    for well, result in images.items():
        save_png(result["transmittance"], out / f"{well}.png")
        row = {"well": well, **dict(zip(_CAM_COLS, result["camera_abs"]))}
        for ch, e in zip(CHANNELS, result["exposure"]):
            row.update({f"{ch}_shutter_ms": e["shutter_ms"], f"{ch}_gain_db": e["gain_db"], f"{ch}_led": e["led"]})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "camera_reads.csv", index=False)
    (out / "source_folder.txt").write_text(f"{folder}\n", encoding="utf-8")
    return out


def plot_history(history, threshold, path):
    """Best distance per target vs sample wells measured so far, with the match threshold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    frame = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    targets = [col for col in frame.columns if col != "sample_wells"]
    for i, name in enumerate(targets):
        color = palette[i] if i < len(palette) else "#9c9c9c"
        y = frame[name].replace(np.inf, np.nan)
        # Log axis: distances span ~1 AU down to the threshold; clip at 1e-4 so 0 stays plottable.
        ax.plot(frame["sample_wells"], y.clip(lower=1e-4), color=color, linewidth=2, marker="o",
                markersize=5, label=name)
    ax.axhline(threshold, color="#666666", linestyle="--", linewidth=1.5, label=f"match threshold ({threshold:g} AU)")
    ax.set_yscale("log")
    ax.set_xlabel("Sample wells measured", color="#191919")
    ax.set_ylabel("Best distance to target (AU, log)", color="#191919")
    ax.set_title("Color matching: best distance per target", color="#191919", loc="left")
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- robot steps

def _volume(lash_e, vial):
    return float(lash_e.nr_robot.get_vial_info(vial, "vial_volume"))


def _chunks(table, max_water_ml, water_col):
    """Split wells so each chunk's water fits one water-vial fill."""
    chunks, current, total = [], [], 0.0
    water = table[water_col] if water_col in table else pd.Series(0.0, index=table.index)
    for idx, ml in water.items():
        if current and total + ml > max_water_ml + 1e-9:
            chunks.append(table.loc[current])
            current, total = [], 0.0
        current.append(idx)
        total += ml
    if current:
        chunks.append(table.loc[current])
    return chunks


def dispense_wells(lash_e, c, wells):
    """Dispense water, then each dye, into the given wells (flow: dispense_from_vials_into_wellplate)."""
    table = dispense_table(c, wells)
    if table.empty:
        return
    liquids = {c["WATER_VIAL"]: "water", **{d["vial"]: d["liquid"] for d in c["DYES"]}}
    water = c["WATER_VIAL"]
    for chunk in _chunks(table, c["WATER_VIAL_FILL_ML"] - c["VIAL_DEAD_ML"], water):
        chunk = chunk.loc[:, (chunk > 0).any()]
        for vial in chunk.columns:
            need = float(chunk[vial].sum())
            if vial == water and _volume(lash_e, vial) - need < c["VIAL_DEAD_ML"] - 1e-9:
                lash_e.nr_robot.refill_vial(vial, c["WATER_VIAL_FILL_ML"], reservoir=c["WATER_RESERVOIR"],
                                            liquid="water")
            have = _volume(lash_e, vial)
            if have - need < c["VIAL_DEAD_ML"] - 1e-9:
                raise RuntimeError(f"{vial}: needs {need:.3f} mL above {c['VIAL_DEAD_ML']:g} mL dead volume, "
                                   f"has {have:.3f} mL. Refill it and restart.")
        lash_e.logger.info(f"Dispensing wells {[well_label(i) for i in chunk.index]} from {list(chunk.columns)}")
        lash_e.nr_robot.dispense_from_vials_into_wellplate(
            chunk, liquid={v: liquids[v] for v in chunk.columns})


def read_wells(lash_e, c, wells, output_dir, tag, rng):
    """Read the given wells -> raw absorbance by well label. Made-up reads only in simulation."""
    indices = sorted(int(i) for i in wells["well_index"])
    raw = lash_e.measure_wellplate(c["MEASUREMENT_PROTOCOL_FILE"], indices)
    if raw is None:
        if not lash_e.simulate:
            raise RuntimeError(f"No reader data for {tag}; stopping (no made-up values in a live run)")
        lash_e.logger.info(f"Simulation: made-up absorbance for {len(indices)} wells ({tag})")
        return simulate_reads(c, wells, rng)
    raw.to_csv(output_dir / f"raw_{tag}.csv")
    return parse_reader_data(raw, wavelengths(c))


def reread_targets(lash_e, c, wells, output_dir, tag, rng, rereads):
    """Drift check: read the target wells again; never changes the objective."""
    wl = wavelengths(c)
    targets = wells[wells["type"] == "target"]
    sim_wells = targets
    if lash_e.simulate and not c["MAKE_TARGETS"]:
        sim_wells = targets.copy()
        for n in dye_names(c):
            sim_wells[f"{n}_ul"] = [comp[n] for comp in c["TARGET_COMPOSITIONS"]]
    reads = read_wells(lash_e, c, sim_wells, output_dir, f"reread_{tag}", rng)
    base = blank_baseline(wells, wl)
    for _, t in targets.iterrows():
        now = reads.loc[t["well"], [f"abs_{nm}_raw" for nm in wl]].to_numpy(float) - base
        before = t[[f"abs_{nm}" for nm in wl]].to_numpy(float)
        row = {"when": tag, "target": t["target"], "well": t["well"],
               **{f"abs_{nm}": v for nm, v in zip(wl, now)}, "drift_au": float(np.linalg.norm(now - before))}
        rereads.append(row)
        lash_e.logger.info(f"Re-read {t['target']} ({t['well']}): drift {row['drift_au']:.4f} AU")
    pd.DataFrame(rereads).to_csv(output_dir / "target_rereads.csv", index=False)


def image_and_pick(lash_e, c, wells, output_dir):
    """Final imaging read of targets, blanks and each target's closest wells (flow: image_wellplate).

    Returns (wells with camera columns, candidates, pick_method, images or None). Without images
    (no IMAGE_PROTOCOL_FILE, simulation, or images that cannot be found or corrected) the absorbance
    best stays the pick and pick_method says why. A reader error is not caught (plate may be in it).
    """
    if c["IMAGE_PROTOCOL_FILE"] is None:
        return wells, None, "absorbance (imaging off)", None
    from tools.cytation_color_images import analyze_read
    candidates = image_candidates(wells, c)
    indices = wells_to_image(wells, candidates)
    lash_e.logger.info(f"Imaging {len(indices)} wells (targets, blanks, top {c['IMAGE_TOP_N']} per target): "
                       f"{[well_label(i) for i in indices]}")
    try:
        folder = lash_e.image_wellplate(c["IMAGE_PROTOCOL_FILE"], indices)
        if folder is None:
            lash_e.logger.info("Simulation: no images; the absorbance best stays the pick")
            return wells, None, "absorbance (simulation: no images)", None
        labels = [well_label(i) for i in indices]
        blanks = wells.loc[wells["type"] == "blank", "well"].tolist()
        images = analyze_read(folder, [w for w in labels if w not in blanks], blanks)
        for b in blanks:  # each blank vs the blanks' mean; should be ~0 (water is water)
            off = float(np.linalg.norm(images[b]["camera_abs"]))
            if off > c["MATCH_THRESHOLD_AU"] / 2:
                lash_e.logger.warning(f"Blank {b} differs from the blank mean by {off:.3f} AU in the camera "
                                      f"(debris, bubble or uneven light?); check images/{b}.png")
        save_images(images, folder, output_dir)
        wells = add_camera_results(wells, images, c)
    except (FileNotFoundError, ValueError, OSError) as error:
        lash_e.logger.error(f"Imaging failed, absorbance best stays the pick: {error}")
        _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME}: imaging failed ({error}); final pick by absorbance")
        return wells, None, f"absorbance (imaging failed: {error})", None
    return wells, candidates, "camera", images


def validate_experiment(config, lash_e):
    """Template checks (vial file, mode, protocol) plus the spec's setup check."""
    if not isinstance(config["SIMULATE"], bool):
        raise ValueError("SIMULATE must be a boolean.")
    vial_file = config["INPUT_VIAL_STATUS_FILE"]
    if vial_file is None or not Path(vial_file).is_file():
        raise FileNotFoundError(vial_file)
    if Path(vial_file).resolve() != Path(lash_e.nr_robot.VIAL_FILE).resolve():
        raise ValueError("Vial file changed during review. Restart with the new vial file before running.")
    if config["SIMULATE"] != lash_e.simulate:
        raise ValueError("Workflow and controller simulation modes do not match.")
    if not lash_e.simulate and not Path(config["MEASUREMENT_PROTOCOL_FILE"]).is_file():
        raise FileNotFoundError(config["MEASUREMENT_PROTOCOL_FILE"])
    if not lash_e.simulate and config["IMAGE_PROTOCOL_FILE"] is not None \
            and not Path(config["IMAGE_PROTOCOL_FILE"]).is_file():
        raise FileNotFoundError(config["IMAGE_PROTOCOL_FILE"])
    validate_settings(config)
    if lash_e.simulate:
        validate_simulation_settings(config)
    vials = set(lash_e.nr_robot.VIAL_DF["vial_name"])
    missing = [v for v in [d["vial"] for d in config["DYES"]] + [config["WATER_VIAL"]] if v not in vials]
    if missing:
        raise ValueError(f"Vials not in {vial_file}: {missing}")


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


def _send_workflow_slack_file(lash_e, path, message):
    """Post a file (the plot) to Slack in live runs; failures are warnings."""
    if lash_e.simulate:
        return
    try:
        import slack_agent
        if not slack_agent.upload_and_post_file(str(path), message):
            lash_e.logger.warning("Slack file upload was not delivered (non-fatal)")
    except Exception as error:
        lash_e.logger.warning(f"Slack file upload failed (non-fatal): {error}")


def _save(wells, status, history, output_dir):
    wells.to_csv(output_dir / "wells.csv", index=False)
    status.to_csv(output_dir / "targets_status.csv", index=False)
    pd.DataFrame(history).to_csv(output_dir / "distance_history.csv", index=False)


def execute(config=None, show_gui=True):
    """Find dye + water recipes matching each target color with a shared-model BO loop on one plate."""
    from master_usdl_coordinator import Lash_E
    lash_e = Lash_E(
        initialize_t8=False, initialize_p2=False,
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
        random_targets = c["TARGET_COMPOSITIONS"] == "random"
        c = with_targets(c, np.random.default_rng(c["RANDOM_TARGET_SEED"]))
        if random_targets:
            logger.info("Random targets (hidden from the optimizer): " + "; ".join(
                f"{t} {comp}" for t, comp in zip(target_names(c), c["TARGET_COMPOSITIONS"])))
        wl = wavelengths(c)
        rng = np.random.default_rng(_SIM_SEED)
        free = sample_well_order(c)
        mode = "SIMULATION" if lash_e.simulate else "LIVE"
        output_dir = (_REPO / "output" / _WORKFLOW_NAME /
                      f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{mode}_targets-{c['N_TARGETS']}")
        output_dir.mkdir(parents=True, exist_ok=False)
        lash_e.save_run_info(output_dir)
        logger.info(f"Run output directory: {output_dir}")
        logger.info(f"Dyes {dye_names(c)}, wavelengths {wl} nm, {c['N_TARGETS']} targets "
                    f"({'made by robot' if c['MAKE_TARGETS'] else 'loaded by hand'}), well {c['WELL_VOLUME_UL']} uL, "
                    f"step {c['DISPENSE_STEP_UL']} uL, initial {c['INITIAL_WELLS']}, batch {c['BATCH_SIZE']}, "
                    f"threshold {c['MATCH_THRESHOLD_AU']} AU, max {c['MAX_SEARCH_WELLS']} wells per target")
        _send_workflow_slack(
            lash_e, f"{_WORKFLOW_NAME} started | {c['N_TARGETS']} targets | dyes {', '.join(dye_names(c))} | "
                    f"{wl} nm | threshold {c['MATCH_THRESHOLD_AU']} AU | up to {c['MAX_SEARCH_WELLS']} wells per target")

        lash_e.grab_new_wellplate()

        # Round 0: targets (if made here), blanks, initial batch; read all of them.
        wells = first_round_wells(c)
        n_initial = int((wells["type"] == "sample").sum())
        free = free[n_initial:]
        logger.info(f"Round 0: {len(wells)} wells ({c['N_TARGETS']} targets, {len(c['BLANK_WELLS'])} blanks, "
                    f"{n_initial} initial)")
        dispense_wells(lash_e, c, wells)
        read_input = wells
        if lash_e.simulate and not c["MAKE_TARGETS"]:
            read_input = wells.copy()
            for n in dye_names(c):
                read_input.loc[read_input["type"] == "target", f"{n}_ul"] = [
                    comp[n] for comp in c["TARGET_COMPOSITIONS"]]
        wells = analyze(merge_reads(wells, read_wells(lash_e, c, read_input, output_dir, "round0", rng), wl), c)
        status = target_status(wells, c)
        history = [{"sample_wells": n_initial, **dict(zip(status["target"], status["best_distance_au"]))}]
        _save(wells, status, history, output_dir)
        rereads, last_target, round_no = [], None, 0

        while True:
            reason = stop_reason(status, len(free))
            if reason:
                logger.info(f"Stopping: {reason}")
                break
            round_no += 1
            target = pick_target(status, last_target)
            n = batch_size_for(c, status, target, len(free))
            t_vec = wells.loc[wells["target"] == target, [f"abs_{nm}" for nm in wl]].to_numpy(float)[0]
            x, y = training_data(wells, c)
            picks, predicted, _ = rec.propose_batch(x, y, t_vec, n, c["DISPENSE_STEP_UL"], c["WELL_VOLUME_UL"],
                                                    c["EXPLORATION_BETA"])
            new = pd.DataFrame(_rows(c, free[: len(picks)], "sample", picks, round_no, aimed_at=target))
            new["predicted_distance"] = predicted
            free = free[len(picks):]
            logger.info(f"Round {round_no}: aiming at {target} (best so far "
                        f"{status.set_index('target').at[target, 'best_distance_au']:.4f} AU), {len(new)} wells "
                        f"{new['well'].tolist()}; {len(free)} free wells left")
            dispense_wells(lash_e, c, new)
            wells = pd.concat([wells, new], ignore_index=True)
            reads = read_wells(lash_e, c, new, output_dir, f"round{round_no}", rng)
            wells = analyze(merge_reads(wells, reads, wl), c)
            status = target_status(wells, c)
            history.append({"sample_wells": int((wells["type"] == "sample").sum()),
                            **dict(zip(status["target"], status["best_distance_au"]))})
            last_target = target
            _save(wells, status, history, output_dir)
            best_new = float(wells.loc[wells["round"] == round_no, "distance"].min())
            logger.info(f"Round {round_no}: best new distance to {target} {best_new:.4f} AU; "
                        f"matched {int(status['matched'].sum())}/{len(status)}")
            _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} round {round_no}: aimed at {target}, best new "
                                         f"distance {best_new:.3f} AU, matched {int(status['matched'].sum())}/"
                                         f"{len(status)}, {len(free)} wells left")
            if c["REREAD_TARGETS"] == "each_round":
                reread_targets(lash_e, c, wells, output_dir, f"round{round_no}", rng, rereads)

        if c["REREAD_TARGETS"] == "at_end":
            reread_targets(lash_e, c, wells, output_dir, "end", rng, rereads)

        wells, candidates, pick_method, images = image_and_pick(lash_e, c, wells, output_dir)
        summary = final_summary(status, wells, c, candidates, pick_method)
        wells.to_csv(output_dir / "wells.csv", index=False)
        summary.to_csv(output_dir / "targets_summary.csv", index=False)
        plot = plot_history(history, c["MATCH_THRESHOLD_AU"], output_dir / "best_distance.png")
        figure = image_figure(summary, wells, images, c, output_dir / "image_figure.png") if images else None
        lash_e.discard_used_wellplate()

        lines = [f"{r.target} ({r.target_well}, {r.target_recipe}): {r.result}; picked {r.picked_well} "
                 f"[{r.picked_recipe}] by {r.pick_method}, absorbance {r.picked_absorbance_distance_au:.3f} AU"
                 + (f", camera {r.picked_camera_distance_au:.3f} AU" if pd.notna(r.picked_camera_distance_au) else "")
                 + f"; {r.wells_aimed} wells aimed" for r in summary.itertuples()]
        for line in lines:
            logger.info(line)
        logger.info(f"Workflow complete ({reason}); results in {output_dir}")
        _send_workflow_slack_file(
            lash_e, plot, f"{_WORKFLOW_NAME} finished ({reason}, {int((wells['type'] == 'sample').sum())} sample "
                          f"wells):\n" + "\n".join(lines) + "\nPlot: ")
        if figure is not None:
            _send_workflow_slack_file(lash_e, figure, f"{_WORKFLOW_NAME}: targets vs picked matches (Cytation images)")
        return output_dir

    except (Exception, KeyboardInterrupt) as e:
        logger.exception(f"Workflow failed with error: {e}")
        from workflows.helpers.interrupt_cleanup import cleanup_after_keyboard_interrupt
        cleanup_after_keyboard_interrupt(lash_e)
        if isinstance(e, KeyboardInterrupt):
            _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} interrupted by operator; cleanup attempted, "
                                         "review experiment log")
        raise


if __name__ == "__main__":
    execute()
