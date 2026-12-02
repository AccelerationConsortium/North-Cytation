"""Real reads with settings changed from code. Plate already in the Cytation; no robot moves,
and the plate stays in the reader (run_plate keeps it in).

Run: python -m hardware_tests.cytation_procedure_edit_read_test (from utoronto_demo).
Reads wells A1, A2, B1 three ways and saves each result:
  baseline    CMC_Absorbance_96.prt unchanged (600 nm)
  two_wl      same file, changed in code to 450 + 650 nm
  shake_read  same file, a 10 s shake added before the 600 nm read
Output: output/cytation_procedure_edit_read/<time>/ (csv per read, summary.json).
"""
import sys
sys.path.append("../utoronto_demo")

import json
import logging
from datetime import datetime
from pathlib import Path

from hardware_tests import cytation_procedure_edit_test as edit

PROTOCOL = r"C:\Protocols\CMC_Absorbance_96.prt"
SHAKE_SOURCE = r"C:\Protocols\shake_5.prt"
WELLS = [0, 1, 12]   # A1, A2, B1
PLATE_TYPE = "96 WELL PLATE"
OUTPUT_ROOT = "output/cytation_procedure_edit_read"

logger = logging.getLogger("cytation_procedure_edit_read")


def setter(change, record):
    """plate_setup hook: apply change(xml) with SetProcedure; stop the read if Gen5 refuses."""
    def apply(plate):
        before = plate.get_procedure()
        sent, removed, error = edit.set_procedure_dropping_unsupported(plate, change(before))
        record.update(removed_tokens=removed)
        if error:
            raise RuntimeError(f"Gen5 refused the change: {error}")
        after = plate.get_procedure()
        record.update(readback=edit.describe(after), validation=plate.validate_procedure(False))
    return apply


def execute():
    from biotek_new import Biotek_Wrapper
    folder = Path(OUTPUT_ROOT) / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, force=True, handlers=[
        logging.StreamHandler(), logging.FileHandler(folder / "run.log", encoding="utf-8")])
    gen5 = Biotek_Wrapper(simulate=False, logger=logger)

    exp, plate = edit._open(gen5, SHAKE_SOURCE)
    shake = edit.shake_step(plate.get_procedure())
    del exp, plate   # let Gen5 free it before the next open
    shake.find("DurationSec").text = "10.000"   # shake_5 is 5 min; 10 s is enough here

    runs = {
        "baseline": None,
        "two_wl": lambda x: edit.set_abs_wavelengths(x, [450, 650]),
        "shake_read": lambda x: edit.add_shake_before_read(x, shake),
    }
    summary = {}
    try:
        for name, change in runs.items():
            record = summary.setdefault(name, {})
            logger.info("== %s", name)
            try:
                data = gen5.run_protocol(PROTOCOL, wells=WELLS, plate_type=PLATE_TYPE,
                                         plate_setup=setter(change, record) if change else None)
            except Exception as error:
                record["error"] = repr(error)
                logger.exception("%s failed", name)
                continue
            if data is None:
                record["error"] = "no data returned"
                continue
            data.to_csv(folder / f"{name}.csv")
            record.update(rows=list(map(str, data.index)), columns=list(map(str, data.columns)),
                          values=data.round(4).astype(str).to_dict())
            logger.info("%s:\n%s", name, data)
    finally:
        (folder / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        logger.info("Saved in %s", folder)
    return summary


if __name__ == "__main__":
    execute()
