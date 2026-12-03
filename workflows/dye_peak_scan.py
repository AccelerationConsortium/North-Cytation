"""
dye_peak_scan: absorbance spectra of dye stocks -> peak wavelength of each dye.

Fills water blanks plus each dye at a few volumes (made up to WELL_VOLUME_UL with
water), reads one absorbance spectrum, subtracts the mean blank and reports each
well's peak wavelength and peak absorbance. Wells above MAX_RELIABLE_AU are flagged
(too dark for the reader), as are wells with any over-range point (the reader reports
those as a large negative number; they are left out of spectra.csv "abs"). Used to set peak_nm in color_matching_bo.

Outputs (output/dye_peak_scan/<time>_<mode>_dyes-<N>/): spectra.csv (long format,
raw and blank-subtracted), peaks.csv (one row per well), spectra.png.
"""
import sys
sys.path.append("../utoronto_demo")  # Always first, before any local imports

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_WORKFLOW_NAME = Path(__file__).stem
_PLATE_COLUMNS = 12

SIMULATE = True
INPUT_VIAL_STATUS_FILE = "workflow_configs/color_matching_bo_vials.csv"
MEASUREMENT_PROTOCOL_FILE = r"C:\Protocols\Coumarin_AbsSpectrum_96.prt"  # 400-750 nm, 5 nm steps
DYE_VIALS = ["red_dye", "yellow_dye", "blue_dye"]
DYE_LIQUID = "water"
WATER_VIAL = "water"
WATER_RESERVOIR = 1
WATER_VIAL_FILL_ML = 7.0
DYE_VOLUMES_UL = [50, 125, 250]
WELL_VOLUME_UL = 250
N_BLANKS = 2
MAX_RELIABLE_AU = 2.5

_CONFIG_KEYS = [
    "SIMULATE", "INPUT_VIAL_STATUS_FILE", "MEASUREMENT_PROTOCOL_FILE", "DYE_VIALS", "DYE_LIQUID",
    "WATER_VIAL", "WATER_RESERVOIR", "WATER_VIAL_FILL_ML", "DYE_VOLUMES_UL", "WELL_VOLUME_UL",
    "N_BLANKS", "MAX_RELIABLE_AU",
]

_CONFIG_DOCS = {
    "SIMULATE": {"description": "Run without hardware; the scheduler sets this per job.",
                 "unit": None, "affects": []},
    "INPUT_VIAL_STATUS_FILE": {"description": "Vial layout CSV (repository-relative) for this run.",
                               "unit": None, "affects": ["vials", "liquids"], "shares": "vial_layout"},
    "MEASUREMENT_PROTOCOL_FILE": {"description": "Cytation absorbance spectrum protocol (.prt).",
                                  "unit": None, "affects": ["duration"]},
    "DYE_VIALS": {"description": "Dye stock vials to scan.", "unit": None,
                  "affects": ["vials", "liquids", "tips", "duration"], "ask": True,
                  "effect": "wells = N_BLANKS + len(DYE_VIALS) x len(DYE_VOLUMES_UL)"},
    "DYE_LIQUID": {"description": "liquids.yaml name used to pipette the dye stocks.",
                   "unit": None, "affects": ["liquids"]},
    "WATER_VIAL": {"description": "Water vial used for blanks and make-up; refilled from WATER_RESERVOIR.",
                   "unit": None, "affects": ["vials", "liquids"]},
    "WATER_RESERVOIR": {"description": "Reservoir pump that refills WATER_VIAL.", "unit": None,
                        "affects": ["liquids"]},
    "WATER_VIAL_FILL_ML": {"description": "Volume WATER_VIAL is topped up to before dispensing.",
                           "unit": "mL", "affects": ["liquids"]},
    "DYE_VOLUMES_UL": {"description": "Dye volume per well, one well per volume per dye.",
                       "unit": "uL", "affects": ["liquids", "tips"]},
    "WELL_VOLUME_UL": {"description": "Total volume per well (dye + water).", "unit": "uL",
                       "affects": ["liquids"]},
    "N_BLANKS": {"description": "Water-only blank wells; their mean spectrum is subtracted.",
                 "unit": None, "affects": ["liquids", "tips"]},
    "MAX_RELIABLE_AU": {"description": "Peak absorbance above this is flagged as too dark to trust.",
                        "unit": "AU", "affects": []},
}

_PRODUCT_VIALS = []


def well_label(index):
    return f"{chr(ord('A') + index // _PLATE_COLUMNS)}{index % _PLATE_COLUMNS + 1}"


def plan_wells(c):
    """One row per well: well_index, well, type, dye_vial, dye_ul, water_ul."""
    rows = [{"type": "blank", "dye_vial": None, "dye_ul": 0.0} for _ in range(c["N_BLANKS"])]
    rows += [{"type": "dye", "dye_vial": vial, "dye_ul": float(ul)}
             for vial in c["DYE_VIALS"] for ul in c["DYE_VOLUMES_UL"]]
    wells = pd.DataFrame(rows)
    wells.insert(0, "well_index", range(len(wells)))
    wells.insert(1, "well", [well_label(i) for i in wells["well_index"]])
    wells["water_ul"] = c["WELL_VOLUME_UL"] - wells["dye_ul"]
    return wells


def validate_experiment(c, lash_e):
    if not isinstance(c["SIMULATE"], bool):
        raise ValueError("SIMULATE must be a boolean.")
    if c["SIMULATE"] != lash_e.simulate:
        raise ValueError("Workflow and controller simulation modes do not match.")
    if not Path(c["INPUT_VIAL_STATUS_FILE"]).is_file():
        raise FileNotFoundError(c["INPUT_VIAL_STATUS_FILE"])
    if Path(c["INPUT_VIAL_STATUS_FILE"]).resolve() != Path(lash_e.nr_robot.VIAL_FILE).resolve():
        raise ValueError("Vial file changed during review. Restart with the new vial file before running.")
    if not lash_e.simulate and not Path(c["MEASUREMENT_PROTOCOL_FILE"]).is_file():
        raise FileNotFoundError(c["MEASUREMENT_PROTOCOL_FILE"])
    if not c["DYE_VIALS"] or type(c["N_BLANKS"]) is not int or c["N_BLANKS"] < 1:
        raise ValueError("Need at least one dye vial and one blank.")
    if any(not 0 < ul <= c["WELL_VOLUME_UL"] for ul in c["DYE_VOLUMES_UL"]):
        raise ValueError("Each DYE_VOLUMES_UL value must be > 0 and <= WELL_VOLUME_UL.")
    if c["N_BLANKS"] + len(c["DYE_VIALS"]) * len(c["DYE_VOLUMES_UL"]) > 96:
        raise ValueError("Too many wells for one 96-well plate.")


def dispense_table(wells, c):
    """mL table: one column per source vial, index = well index (water first)."""
    table = pd.DataFrame({c["WATER_VIAL"]: wells["water_ul"].values / 1000.0}, index=wells["well_index"])
    for vial in c["DYE_VIALS"]:
        table[vial] = np.where(wells["dye_vial"] == vial, wells["dye_ul"], 0.0) / 1000.0
    return table.loc[:, (table > 0).any()]


def simulated_spectrum(wells):
    """Made-up spectra (simulation only): one Gaussian band per dye, scaled by volume."""
    centers = {"red_dye": 505, "yellow_dye": 430, "blue_dye": 630}
    wl = np.arange(400, 751, 5)
    data = {"Wavelengths": wl}
    rng = np.random.default_rng(0)
    for r in wells.itertuples():
        band = 0.0 if r.dye_vial is None else (
            r.dye_ul * 0.008 * np.exp(-((wl - centers.get(r.dye_vial, 550)) / 40.0) ** 2))
        data[r.well] = 0.04 + band + rng.normal(0, 0.002, wl.size)
    return pd.DataFrame(data)


def spectrum_to_long(raw):
    """Reader spectrum (Wavelengths + one column per well) -> well, wavelength_nm, abs_raw."""
    frame = raw.dropna(how="all").copy()
    frame.columns = [col[1] if isinstance(col, tuple) else col for col in frame.columns]
    if "Wavelengths" not in frame.columns:
        raise ValueError("No Wavelengths column in reader data; is it a spectrum protocol?")
    long = frame.melt(id_vars="Wavelengths", var_name="well", value_name="abs_raw")
    long["well"] = [f"{str(w).strip()[0].upper()}{int(str(w).strip()[1:])}" for w in long["well"]]
    long["abs_raw"] = pd.to_numeric(long["abs_raw"], errors="raise")
    return long.rename(columns={"Wavelengths": "wavelength_nm"})


def analyse(wells, long, c):
    """Blank-subtract, then peak wavelength and absorbance per well."""
    spectra = long.merge(wells[["well", "type", "dye_vial", "dye_ul"]], on="well", how="inner")
    missing = set(wells["well"]) - set(spectra["well"])
    if missing:
        raise RuntimeError(f"No reader data for wells {sorted(missing)}")
    # The reader reports an over-range reading as a large negative number (about -636).
    spectra["over_range"] = spectra["abs_raw"] < 0
    blank_rows = spectra[spectra["type"] == "blank"]
    if blank_rows["over_range"].any():
        raise RuntimeError("Blank wells read over range; check the plate and protocol")
    blank = blank_rows.groupby("wavelength_nm")["abs_raw"].mean()
    spectra["abs"] = (spectra["abs_raw"] - spectra["wavelength_nm"].map(blank)).mask(spectra["over_range"])
    dyes = spectra[spectra["type"] == "dye"]
    peaks = dyes.loc[dyes.groupby("well")["abs"].idxmax(),
                     ["well", "dye_vial", "dye_ul", "wavelength_nm", "abs"]]
    peaks = peaks.rename(columns={"wavelength_nm": "peak_nm", "abs": "peak_abs"})
    over = dyes.groupby("well")["over_range"].sum().rename("over_range_points")
    peaks = peaks.merge(over, left_on="well", right_index=True)
    peaks["too_dark"] = (peaks["peak_abs"] > c["MAX_RELIABLE_AU"]) | (peaks["over_range_points"] > 0)
    return spectra, peaks.sort_values(["dye_vial", "dye_ul"]).reset_index(drop=True)


def plot_spectra(spectra, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for (vial, ul), group in spectra[spectra["type"] == "dye"].groupby(["dye_vial", "dye_ul"]):
        ax.plot(group["wavelength_nm"], group["abs"], label=f"{vial} {ul:g} uL")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Absorbance, blank-subtracted (AU)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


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
    """Dispense blanks and dye dilutions, read one absorbance spectrum, report each dye's peak."""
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
        wells = plan_wells(c)

        mode = "SIMULATION" if lash_e.simulate else "LIVE"
        output_dir = (Path(__file__).resolve().parents[1] / "output" / _WORKFLOW_NAME /
                      f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{mode}_dyes-{len(c['DYE_VIALS'])}")
        output_dir.mkdir(parents=True, exist_ok=False)
        lash_e.save_run_info(output_dir)
        logger.info(f"Run output directory: {output_dir}")
        logger.info(f"Dyes {c['DYE_VIALS']} at {c['DYE_VOLUMES_UL']} uL in {c['WELL_VOLUME_UL']} uL, "
                    f"{c['N_BLANKS']} blanks, {len(wells)} wells")
        _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME}: scanning {', '.join(c['DYE_VIALS'])} at "
                                     f"{c['DYE_VOLUMES_UL']} uL ({len(wells)} wells)")

        lash_e.nr_robot.refill_vial(c["WATER_VIAL"], c["WATER_VIAL_FILL_ML"],
                                    reservoir=c["WATER_RESERVOIR"], liquid="water")
        lash_e.grab_new_wellplate()
        table = dispense_table(wells, c)
        liquids = {v: ("water" if v == c["WATER_VIAL"] else c["DYE_LIQUID"]) for v in table.columns}
        lash_e.nr_robot.dispense_from_vials_into_wellplate(table, liquid=liquids)

        raw = lash_e.measure_wellplate(c["MEASUREMENT_PROTOCOL_FILE"], list(wells["well_index"]))
        if raw is None:
            if not lash_e.simulate:
                raise RuntimeError("No reader data returned; stopping (no made-up values in a live run)")
            logger.info("Simulation: made-up spectra")
            raw = simulated_spectrum(wells)
        lash_e.discard_used_wellplate()

        spectra, peaks = analyse(wells, spectrum_to_long(raw), c)
        spectra.to_csv(output_dir / "spectra.csv", index=False)
        peaks.to_csv(output_dir / "peaks.csv", index=False)
        plot_spectra(spectra, output_dir / "spectra.png")

        lines = [f"{r.dye_vial} {r.dye_ul:g} uL: peak {r.peak_nm:g} nm, {r.peak_abs:.2f} AU"
                 f"{' (TOO DARK)' if r.too_dark else ''}" for r in peaks.itertuples()]
        for line in lines:
            logger.info(line)
        _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} results:\n" + "\n".join(lines))
        logger.info("Workflow completed successfully")
        return peaks

    except (Exception, KeyboardInterrupt) as e:
        logger.exception(f"Workflow failed with error: {e}")
        from workflows.helpers.interrupt_cleanup import cleanup_after_keyboard_interrupt
        cleanup_after_keyboard_interrupt(lash_e)
        if isinstance(e, KeyboardInterrupt):
            _send_workflow_slack(lash_e, f"{_WORKFLOW_NAME} interrupted by operator; cleanup attempted, review experiment log")
        raise


if __name__ == "__main__":
    execute()
