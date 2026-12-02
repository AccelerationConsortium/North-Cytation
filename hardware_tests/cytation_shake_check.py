"""Check a shake set from code on the real reader. Plate already in the Cytation; no robot moves.

Run: python -m hardware_tests.cytation_shake_check (from utoronto_demo).
1. Biotek_Wrapper.shake(SHAKE_SECONDS) - shake from code, its forced whole-plate read discarded.
2. A normal read of WELLS with PROTOCOL, which must return only those wells.
Output: output/cytation_shake_check/<time>/ (read.csv, summary.json, run.log).
"""
import sys
sys.path.append("../utoronto_demo")

import json
import logging
import time
from datetime import datetime
from pathlib import Path

SHAKE_SECONDS = 30
PROTOCOL = r"C:\Protocols\CMC_Absorbance_96.prt"
WELLS = [0, 1, 12]   # A1, A2, B1
PLATE_TYPE = "96 WELL PLATE"
OUTPUT_ROOT = "output/cytation_shake_check"

logger = logging.getLogger("cytation_shake_check")


def execute():
    from biotek_new import Biotek_Wrapper
    folder = Path(OUTPUT_ROOT) / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, force=True, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(folder / "run.log", encoding="utf-8")])
    reader = Biotek_Wrapper(simulate=False, logger=logger)
    summary = {"shake_seconds": SHAKE_SECONDS, "wells": WELLS}
    try:
        start = time.monotonic()
        reader.shake(SHAKE_SECONDS, plate_type=PLATE_TYPE)
        summary["shake_total_seconds"] = round(time.monotonic() - start, 1)
        start = time.monotonic()
        data = reader.run_protocol(PROTOCOL, wells=WELLS, plate_type=PLATE_TYPE)
        summary["read_seconds"] = round(time.monotonic() - start, 1)
        data.to_csv(folder / "read.csv")
        summary.update(rows=list(map(str, data.index)), columns=list(map(str, data.columns)),
                       values=data.round(4).astype(str).to_dict())
        summary["only_chosen_wells"] = list(map(str, data.index)) == ["A1", "A2", "B1"]
        logger.info("Read after shake:\n%s", data)
    except Exception as error:
        summary["error"] = repr(error)
        logger.exception("Check failed")
    finally:
        (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Summary: %s", summary)
    return summary


if __name__ == "__main__":
    execute()
