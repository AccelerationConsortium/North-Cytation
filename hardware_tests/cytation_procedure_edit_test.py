"""Can we change Gen5 protocols from code? Settings only: no read, no carrier or robot moves.

Run: python -m hardware_tests.cytation_procedure_edit_test (from utoronto_demo, Gen5 free,
reader on, nothing else using it). Talks to Gen5 only; does not start Lash_E or the robot.

Part 1, read every protocol: for each .prt in PROTOCOL_FOLDER (not the archive folder), open it in Gen5,
save its procedure XML and its "modifiable" XML (which fields Gen5 lets code change), then
close it. Protocols whose steps are identical are listed as duplicates.

Part 2, edit tests: each loads a protocol, changes its settings in memory with SetProcedure
(or SetModifiableProcedure), reads the settings back and asks Gen5 to validate them. Nothing
is saved to any .prt file. Results: OK (Gen5 took the change and it reads back), REJECTED
(Gen5 refused it), or CHANGED (Gen5 took it but read back something else).

Output: output/cytation_procedure_edit/<time>/ with procedures/, edits/, summary.json, report.txt.
"""
import sys
sys.path.append("../utoronto_demo")

import copy
import hashlib
import json
import logging
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

PROTOCOL_FOLDER = r"C:\Protocols"
OUTPUT_ROOT = "output/cytation_procedure_edit"
READ_ALL = True        # part 1
RUN_EDITS = True       # part 2

logger = logging.getLogger("cytation_procedure_edit")


# ── XML edits (pure functions; tested offline in software_tests) ─────────────────────────

def _root(xml):
    return ET.fromstring(xml)


def _text(root):
    return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + ET.tostring(root, encoding="unicode")


def _read_step(root):
    step = root.find("StepList/ReadStep")
    if step is None:
        raise ValueError("no ReadStep")
    return step


def set_abs_wavelengths(xml, wavelengths):
    """Absorbance endpoint read at these wavelengths (replaces the Measurements list)."""
    root = _root(xml)
    step = _read_step(root)
    if step.findtext("Detection") != "Absorbance":
        raise ValueError("not an absorbance read")
    measurements = step.find("Measurements")
    for m in list(measurements):
        measurements.remove(m)
    for i, nm in enumerate(wavelengths, 1):
        m = ET.SubElement(measurements, "Measurement", Index=str(i))
        ET.SubElement(m, "Wavelength").text = str(nm)
    return _text(root)


def set_spectrum_range(xml, start, stop, step_nm):
    """Absorbance spectrum from start to stop nm in step_nm steps."""
    root = _root(xml)
    step = _read_step(root)
    for tag, value in (("WavelengthStartnm", start), ("WavelengthStopnm", stop), ("WavelengthStepnm", step_nm)):
        el = step.find(f".//{tag}")
        if el is None:
            raise ValueError(f"no {tag}: not an absorbance spectrum")
        el.text = str(value)
    return _text(root)


def replace_read_step(xml, donor_xml):
    """This procedure with its read step swapped for donor_xml's (e.g. endpoint -> spectrum)."""
    root = _root(xml)
    steps = root.find("StepList")
    old = _read_step(root)
    steps.insert(list(steps).index(old), copy.deepcopy(_read_step(_root(donor_xml))))
    steps.remove(old)
    return _text(root)


def shake_step(xml):
    step = _root(xml).find("StepList/ShakeStep")
    if step is None:
        raise ValueError("no ShakeStep")
    return step


def set_shake_seconds(xml, seconds):
    """The first shake step lasts this long (DurationSec)."""
    root = _root(xml)
    step = root.find("StepList/ShakeStep")
    if step is None or step.find("DurationSec") is None:
        raise ValueError("no ShakeStep/DurationSec")
    step.find("DurationSec").text = f"{float(seconds):.3f}"
    return _text(root)


def add_shake_before_read(xml, shake):
    """Put a copy of this ShakeStep element first in the step list."""
    root = _root(xml)
    steps = root.find("StepList")
    steps.insert(0, copy.deepcopy(shake))
    return _text(root)


def set_emission(xml, nm):
    """Fluorescence: first measurement's emission to nm, keeping its bandwidth. Gen5's guide says
    SetProcedure does not take fluorescence; this checks it on our Gen5."""
    root = _root(xml)
    em = _read_step(root).find(".//Measurement/Emission")
    if em is None:
        raise ValueError("no Emission: not a fluorescence read")
    band = em.text.split("/", 1)[1] if "/" in em.text else None
    em.text = f"{nm}/{band}" if band else str(nm)
    return _text(root)


def modifiable_fields(xml):
    """[(path, value)] of every field Gen5 marks Modifiable="Yes"."""
    out = []

    def walk(el, path):
        here = f"{path}/{el.tag}" + (f"[{el.get('Index')}]" if el.get("Index") else "")
        if el.get("Modifiable") == "Yes":
            out.append((here, (el.text or "").strip()))
        for child in el:
            walk(child, here)
    walk(_root(xml), "")
    return out


def set_modifiable(xml, tag, value):
    """Change the first Modifiable="Yes" element named tag."""
    root = _root(xml)
    for el in root.iter(tag):
        if el.get("Modifiable") == "Yes":
            el.text = str(value)
            return _text(root)
    raise ValueError(f"no modifiable {tag}")


def steps_key(xml):
    """Canonical step list, for finding protocols that read the same way."""
    steps = _root(xml).find("StepList")
    text = ET.canonicalize(ET.tostring(steps, encoding="unicode"), strip_text=True) if steps is not None else ""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def describe(xml):
    """One line per step, e.g. 'Shake Linear 5.000 s' or 'Fluorescence EndPoint 470/20->510/20 gain Auto'."""
    lines = []
    steps = _root(xml).find("StepList")
    for step in (list(steps) if steps is not None else []):
        if step.tag == "ShakeStep":
            lines.append(f"Shake {step.findtext('Mode', '')} {step.findtext('DurationSec', '')} s".strip())
        elif step.tag == "ReadStep":
            det, kind = step.findtext("Detection"), step.findtext("ReadType")
            parts = []
            for m in step.iter("Measurement"):
                if m.findtext("Wavelength"):
                    parts.append(m.findtext("Wavelength"))
                elif m.findtext("Excitation"):
                    gain = m.find("Gain")
                    g = (gain.get("Mode") or gain.text) if gain is not None else "?"
                    parts.append(f"{m.findtext('Excitation')}->{m.findtext('Emission')} gain {g}")
            for scan in ("Wavelength", "Emission", "Excitation"):
                if step.find(f".//{scan}Startnm") is not None:
                    parts.append(f"{scan} {step.findtext(f'.//{scan}Startnm')}-{step.findtext(f'.//{scan}Stopnm')}"
                                 f" step {step.findtext(f'.//{scan}Stepnm')}")
            lines.append(f"{det} {kind} " + ", ".join(parts))
        else:
            lines.append(step.tag)
    return lines


# ── Gen5 ──────────────────────────────────────────────────────────────────────────────

def _open(gen5, path):
    """New experiment + plate. Like normal runs (biotek_new.run_protocol), nothing keeps the
    experiment once the caller returns, so Gen5 frees it; the 2026-10-30 test held one and the
    next open failed with "A document is already in memory". Keep no Gen5 objects in summary."""
    import gc
    gc.collect()
    experiment = gen5.biotek.new_experiment(path)
    if not experiment:
        raise RuntimeError(f"Gen5 could not open {path} (see run.log)")
    return experiment, experiment.plates.add()


def _close(experiment):
    """Nothing: the caller's references end when it returns (see _open)."""


def reader_options(gen5):
    """What the connected reader says it has (absorbance range, temperature, shake, fluorescence...)."""
    from biotek_driver.utils.util_classes import ReaderCharacteristicsID as ID
    app, out = gen5.biotek.app, {}
    for cid in ID:
        try:
            if cid == ID.eAbsorbanceReadModeName:
                count = int(out.get("eAbsorbanceReadModeCount") or 0)
                out[cid.name] = [app.get_reader_characteristics(cid, i) for i in range(1, count + 1)]
            else:
                out[cid.name] = app.get_reader_characteristics(cid)
        except Exception as error:
            out[cid.name] = f"error: {error!r}"
    try:
        from biotek_driver.utils.util_classes import PlateTypeSelectionFlag as F
        out["plate_types"] = app.get_plate_type_names(F.ePlateTypeSelectionTypeDefault | F.ePlateTypeSelectionTypeCustom)
    except Exception as error:
        out["plate_types"] = f"error: {error!r}"
    return out


def read_protocol(gen5, path, folder):
    experiment, plate = _open(gen5, str(path))
    try:
        xml = plate.get_procedure()
        (folder / f"{path.stem}.xml").write_text(xml, encoding="utf-8")
        entry = {"steps": describe(xml), "steps_key": steps_key(xml)}
        try:
            mod = plate.get_modifiable_procedure()
            (folder / f"{path.stem}.modifiable.xml").write_text(mod, encoding="utf-8")
            entry["modifiable"] = [f"{p} = {v}" for p, v in modifiable_fields(mod)]
        except Exception as error:
            entry["modifiable_error"] = repr(error)
        return entry
    finally:
        _close(experiment)


def drop_token(xml, path):
    """Remove the element at a Gen5 token path like 'BTIProcedure | WellSelection'."""
    root = _root(xml)
    parts = [p.strip() for p in path.split("|")][1:]
    parent = root
    for part in parts[:-1]:
        parent = parent.find(part)
        if parent is None:
            raise ValueError(f"no {path}")
    el = parent.find(parts[-1])
    if el is None:
        raise ValueError(f"no {path}")
    parent.remove(el)
    return _text(root)


def set_procedure_dropping_unsupported(plate, xml, tries=8):
    """SetProcedure, calling Gen5 directly (the driver logs and hides errors). When Gen5 says
    "Token X is not supported", remove X and try again. Returns (xml sent, removed, error)."""
    import re
    removed = []
    for _ in range(tries):
        try:
            plate._invoke_method("SetProcedure", xml)
            return xml, removed, None
        except Exception as error:
            match = re.search(r"Token (.+?) is not supported", str(error))
            if not match:
                return xml, removed, str(error)
            token = match.group(1)
            try:
                xml = drop_token(xml, token)
            except ValueError:
                return xml, removed, str(error)
            removed.append(token)
    return xml, removed, "too many unsupported tokens"


def run_edit(gen5, name, protocol, change, folder, modifiable=False, check=None):
    """change(xml) -> new xml. check(readback) -> True when the change is there."""
    result = {"protocol": protocol}
    experiment = None
    try:
        experiment, plate = _open(gen5, protocol)
        before = plate.get_modifiable_procedure() if modifiable else plate.get_procedure()
        (folder / f"{name}.before.xml").write_text(before, encoding="utf-8")
        requested = change(before)
        if modifiable:
            try:
                plate._invoke_method("SetModifiableProcedure", requested)
            except Exception as error:
                result.update(result="REJECTED", error=repr(error))
                return result
        else:
            requested, removed, error = set_procedure_dropping_unsupported(plate, requested)
            result["removed_tokens"] = removed
            if error:
                result.update(result="REJECTED", error=error)
                return result
        (folder / f"{name}.requested.xml").write_text(requested, encoding="utf-8")
        after = plate.get_modifiable_procedure() if modifiable else plate.get_procedure()
        (folder / f"{name}.readback.xml").write_text(after, encoding="utf-8")
        status, reason = plate.validate_procedure(False)
        result.update(readback=describe(plate.get_procedure()), validation=status, validation_reason=reason)
        ok = check(after) if check else steps_key(after) == steps_key(requested)
        result["result"] = "OK" if ok and status == 1 else "CHANGED" if not ok else "INVALID"
        return result
    except Exception as error:
        result.update(result="ERROR", error=repr(error))
        return result
    finally:
        _close(experiment)


def edit_tests(protocols):
    """(name, protocol, change, kwargs). Uses kept protocols only."""
    p = lambda stem: str(Path(PROTOCOL_FOLDER) / f"{stem}.prt")
    shake_xml = protocols.get("shake_5", {}).get("xml")
    tests = [
        ("abs_one_wavelength", p("CMC_Absorbance_96"), lambda x: set_abs_wavelengths(x, [650]),
         {"check": lambda a: describe(a)[-1].endswith(" 650")}),
        ("abs_two_wavelengths", p("CMC_Absorbance_96"), lambda x: set_abs_wavelengths(x, [460, 750]),
         {"check": lambda a: describe(a)[-1].endswith(" 460, 750")}),
        ("abs_spectrum_range", p("Coumarin_AbsSpectrum_96"), lambda x: set_spectrum_range(x, 350, 700, 10),
         {"check": lambda a: "350-700 step 10" in describe(a)[-1]}),
        ("shake_10s", p("shake_5"), lambda x: set_shake_seconds(x, 10),
         {"check": lambda a: describe(a)[0].endswith("10.000 s")}),
        ("fluor_emission_set_procedure", p("Coumarin_96"), lambda x: set_emission(x, 520),
         {"check": lambda a: "->520" in describe(a)[-1]}),
        # sends back Gen5's own modifiable XML unchanged: does SetModifiableProcedure work at all?
        ("fluor_modifiable_roundtrip", p("Coumarin_96"), lambda x: x, {"modifiable": True}),
        ("fluor_read_height_modifiable", p("Coumarin_96"),
         lambda x: set_modifiable(x, "ReadHeight", "7.5"), {"modifiable": True}),
    ]
    spectrum_xml = protocols.get("Coumarin_AbsSpectrum_96", {}).get("xml")
    if spectrum_xml:  # one base file could then give every absorbance read
        tests.append(("abs_endpoint_to_spectrum", p("CMC_Absorbance_96"),
                      lambda x: set_spectrum_range(replace_read_step(x, spectrum_xml), 350, 700, 10),
                      {"check": lambda a: "350-700 step 10" in describe(a)[-1]}))
    if shake_xml:
        shake = shake_step(shake_xml)
        tests.append(("abs_with_shake_first", p("CMC_Absorbance_96"),
                      lambda x: add_shake_before_read(x, shake),
                      {"check": lambda a: describe(a)[0].startswith("Shake")}))
    return tests


def execute():
    from biotek_new import Biotek_Wrapper
    folder = Path(OUTPUT_ROOT) / datetime.now().strftime("%Y%m%d_%H%M%S")
    (folder / "procedures").mkdir(parents=True)
    (folder / "edits").mkdir()
    logging.basicConfig(level=logging.INFO, force=True, handlers=[
        logging.StreamHandler(), logging.FileHandler(folder / "run.log", encoding="utf-8")])
    gen5 = Biotek_Wrapper(simulate=False, logger=logger)
    summary = {"reader": {}, "protocols": {}, "duplicates": [], "edits": {}}
    try:
        summary["reader"] = reader_options(gen5)
        if READ_ALL:
            # plus the one archived imaging protocol, to see what imaging is set up
            extra = [Path(PROTOCOL_FOLDER) / "archive" / "Ilya_Measurement_imaging.prt"]
            for path in sorted(Path(PROTOCOL_FOLDER).glob("*.prt")) + [e for e in extra if e.exists()]:
                logger.info("Reading %s", path.name)
                try:
                    summary["protocols"][path.stem] = read_protocol(gen5, path, folder / "procedures")
                except Exception as error:
                    summary["protocols"][path.stem] = {"error": repr(error)}
            groups = {}
            for stem, entry in summary["protocols"].items():
                if "steps_key" in entry:
                    groups.setdefault(entry["steps_key"], []).append(stem)
            summary["duplicates"] = [g for g in groups.values() if len(g) > 1]
        if RUN_EDITS:
            known = {}
            for stem in ("shake_5", "Coumarin_AbsSpectrum_96"):
                saved = folder / "procedures" / f"{stem}.xml"
                if saved.exists():
                    known[stem] = {"xml": saved.read_text(encoding="utf-8")}
            for name, protocol, change, kwargs in edit_tests(known):
                logger.info("Edit test %s on %s", name, Path(protocol).name)
                summary["edits"][name] = run_edit(gen5, name, protocol, change, folder / "edits", **kwargs)
                logger.info("  -> %s", summary["edits"][name].get("result"))
    finally:
        (folder / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        lines = ["Gen5 protocol settings and edit tests (no reads)", "", "Reader:"]
        lines += [f"  {k}: {v}" for k, v in summary["reader"].items()] + [""]
        for stem, entry in summary["protocols"].items():
            lines.append(f"{stem}: " + ("; ".join(entry.get("steps", [])) or entry.get("error", "")))
        lines += ["", "Same steps (possible duplicates):"] + [", ".join(g) for g in summary["duplicates"]]
        lines += ["", "Edit tests:"]
        for name, r in summary["edits"].items():
            lines.append(f"  {name}: {r.get('result')} {r.get('error', '') or '; '.join(r.get('readback', []))}")
        (folder / "report.txt").write_text("\n".join(lines), encoding="utf-8")
        logger.info("Saved in %s", folder)
    return summary


if __name__ == "__main__":
    execute()
