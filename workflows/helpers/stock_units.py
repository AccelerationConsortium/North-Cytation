"""Stock concentrations from status/stocks.csv, in the unit a workflow plans in.

A vial's row in the vial file names its stock_id; status/stocks.csv gives that
stock's material, concentration and units. Molar units convert directly; mass
units (g/L, mg/mL, % w/v, ...) need the material's molecular weight from
robot_state/components.yaml.
"""
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
STOCKS_FILE = _ROOT / "status" / "stocks.csv"
COMPONENTS_FILE = _ROOT / "robot_state" / "components.yaml"

# Factor to mM.
_MOLAR = {"m": 1e3, "mm": 1.0, "um": 1e-3, "µm": 1e-3, "μm": 1e-3, "nm": 1e-6}
# Factor to g/L.
_MASS = {"g/l": 1.0, "mg/ml": 1.0, "mg/l": 1e-3, "ug/ml": 1e-3, "µg/ml": 1e-3, "μg/ml": 1e-3,
         "%w/v": 10.0, "%": 10.0, "wt%": 10.0}
_TO_MM = {"mM": 1.0, "uM": 1e3}  # planning units: factor from mM


def _unit_key(units):
    return str(units).strip().lower().replace(" ", "")


def _name_key(name):
    return str(name).strip().lower().replace(" ", "").replace("-", "").replace("_", "")


def molecular_weight(material, components_file=COMPONENTS_FILE):
    """g/mol for a material (name or alias in components.yaml), or None if unknown."""
    import yaml
    entries = yaml.safe_load(Path(components_file).read_text(encoding="utf-8"))["components"]
    want = _name_key(material)
    for name, entry in entries.items():
        if want in {_name_key(name), *(_name_key(a) for a in entry.get("aliases") or [])}:
            return entry.get("mw_g_mol")
    return None


def convert(value, units, to, material=None, components_file=COMPONENTS_FILE):
    """value in `units` -> `to` ("mM" or "uM"). Mass units need the material's molecular weight."""
    if to not in _TO_MM:
        raise ValueError(f"Can only convert to {', '.join(_TO_MM)}, not {to!r}")
    key = _unit_key(units)
    if key in _MOLAR:
        mm = float(value) * _MOLAR[key]
    elif key in _MASS:
        mw = molecular_weight(material, components_file) if material else None
        if not mw:
            raise ValueError(f"{material}: a stock in {units} needs a molecular weight "
                             f"(mw_g_mol in {Path(components_file).name})")
        mm = float(value) * _MASS[key] / mw * 1e3
    else:
        raise ValueError(f"Unknown concentration units {units!r}")
    return mm * _TO_MM[to]


def stock_concentration(vial_file, vial, to, stocks_file=STOCKS_FILE, components_file=COMPONENTS_FILE):
    """Concentration of the stock in `vial` (by its stock_id), in `to` units."""
    vials = pd.read_csv(vial_file).set_index("vial_name")
    if vial not in vials.index:
        raise ValueError(f"{vial} is not in {vial_file}")
    stock_id = vials.loc[vial].get("stock_id")
    if pd.isna(stock_id) or not str(stock_id).strip():
        raise ValueError(f"{vial} in {vial_file} has no stock_id, so its concentration is unknown; "
                         "add the stock_id or set the concentration in the config")
    stocks = pd.read_csv(stocks_file, dtype=str).set_index("stock_id")
    if stock_id not in stocks.index:
        raise ValueError(f"{vial}: stock_id {stock_id} is not in {Path(stocks_file).name}")
    row = stocks.loc[stock_id]
    if pd.isna(row["concentration"]) or pd.isna(row["units"]):
        raise ValueError(f"{vial}: stock {stock_id} has no concentration or units in {Path(stocks_file).name}")
    return convert(row["concentration"], row["units"], to, row["material"], components_file)


def vial_liquid(vial_file, vial, liquid=None, stocks_file=STOCKS_FILE):
    """The liquids.yaml name to pipette `vial` as.

    1. `liquid` given (the workflow's own setting): that, always. It is an override.
    2. Otherwise the liquid saved on the vial's stock (its stock_id in the vial file).
    3. Neither: ValueError, never a guess. Call it before pipetting starts, so a simulation shows it.
    """
    if liquid:
        return liquid
    vials = pd.read_csv(vial_file).set_index("vial_name")
    if vial not in vials.index:
        raise ValueError(f"No liquid for {vial}: it is not in {vial_file}, and the workflow gives no liquid")
    stock_id = vials.loc[vial].get("stock_id")
    if stock_id is None or pd.isna(stock_id) or not str(stock_id).strip():
        raise ValueError(f"No liquid for {vial}: the workflow gives none and the vial has no stock_id "
                         f"in {Path(vial_file).name}")
    from experiment_tracking.sample_tracking import stock_liquid
    saved = stock_liquid(str(stock_id).strip(), stocks_file)
    if not saved:
        raise ValueError(f"No liquid for {vial}: the workflow gives none and stock {stock_id} has no liquid "
                         f"saved (set it in status/stocks.csv, or give the workflow a liquid)")
    return saved
