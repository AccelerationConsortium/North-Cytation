"""Offline checks of the XML edits in hardware_tests/cytation_procedure_edit_test.py, on procedure
XML Gen5 returned in earlier runs. Gen5 itself is only tested by running the hardware test."""
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from hardware_tests import cytation_procedure_edit_test as t

OUT = Path(__file__).resolve().parents[1] / "output"
ABS = OUT / "cytation_xml_only/20261030T170653_416677Z/original.xml"
FLUOR = OUT / "cytation_protocol_preview/20261130_155812/procedure_Coumarin_96.xml"
SPECTRUM = OUT / "cytation_protocol_preview/20261120_185938/procedure_Coumarin_AbsSpectrum_96.xml"
MODIFIABLE = OUT / "cytation_labware_test/20261030T163248_246951Z/modifiable.xml"

SHAKE = """<?xml version="1.0" encoding="UTF-8"?><BTIProcedure Version="1.00"><StepList>
<ShakeStep><Mode>Linear</Mode><DurationSec>5.000</DurationSec><DisplacementMM>3</DisplacementMM></ShakeStep>
</StepList></BTIProcedure>"""


def _xml(path):
    if not path.exists():
        pytest.skip(f"{path.name} not saved on this machine")
    return path.read_text(encoding="utf-8")


def test_abs_wavelengths():
    out = t.set_abs_wavelengths(_xml(ABS), [460, 750])
    assert t.describe(out) == ["Absorbance EndPoint 460, 750"]
    assert t.describe(_xml(ABS)) == ["Absorbance EndPoint 600"]


def test_abs_wavelengths_refuses_fluorescence():
    with pytest.raises(ValueError):
        t.set_abs_wavelengths(_xml(FLUOR), [600])


def test_spectrum_range():
    out = t.set_spectrum_range(_xml(SPECTRUM), 350, 700, 10)
    assert "Wavelength 350-700 step 10" in t.describe(out)[-1]


def test_endpoint_to_spectrum():
    out = t.set_spectrum_range(t.replace_read_step(_xml(ABS), _xml(SPECTRUM)), 350, 700, 10)
    assert "Wavelength 350-700 step 10" in t.describe(out)[-1]
    assert ET.fromstring(out).findtext("Labware/Name") == ET.fromstring(_xml(ABS)).findtext("Labware/Name")


def test_shake_seconds_and_add_shake():
    assert t.describe(t.set_shake_seconds(SHAKE, 10)) == ["Shake Linear 10.000 s"]
    out = t.add_shake_before_read(_xml(ABS), t.shake_step(SHAKE))
    assert t.describe(out) == ["Shake Linear 5.000 s", "Absorbance EndPoint 600"]
    assert ET.fromstring(out).find("StepList")[1].tag == "ReadStep"


def test_emission_keeps_bandwidth():
    out = t.set_emission(_xml(FLUOR), 520)
    assert ET.fromstring(out).findtext(".//Emission").endswith("520/20") or "->520/" in t.describe(out)[-1]


def test_steps_key_finds_same_steps():
    xml = _xml(ABS)
    assert t.steps_key(xml) == t.steps_key(t.set_abs_wavelengths(xml, [600]))
    assert t.steps_key(xml) != t.steps_key(t.set_abs_wavelengths(xml, [650]))


class _FakePlate:
    """Stands in for Gen5: keeps a procedure, takes absorbance/shake edits, refuses fluorescence."""
    def __init__(self, xml):
        self.xml = xml

    def get_procedure(self):
        return self.xml

    def get_modifiable_procedure(self):
        return MODIFIABLE.read_text(encoding="utf-8")

    def _invoke_method(self, name, xml):
        if name == "SetModifiableProcedure":
            return
        if "<WellSelection>" in xml:  # what the real Gen5 said on 2026-12-02
            raise RuntimeError("(0, 'Gen5', 'Token BTIProcedure | WellSelection is not supported in this version.')")
        if "Fluorescence" in xml:
            raise RuntimeError("Value of token BTIProcedure | StepList | ReadStep | Detection is unexpected")
        self.xml = xml

    def validate_procedure(self, rotate):
        return 1, None


class _FakeGen5:
    def __init__(self, folder):
        self.folder, self.opened = folder, []
        self.biotek = self
        self.app = self

    def new_experiment(self, path):
        self.opened.append(Path(path).name)
        xml = (self.folder / Path(path).name).with_suffix(".xml").read_text(encoding="utf-8")
        plate = _FakePlate(xml)

        class Experiment:
            class plates:
                @staticmethod
                def add():
                    return plate
        return Experiment()

    def get_reader_characteristics(self, cid, index=0):
        return 0

    def get_plate_type_names(self, flags):
        return ["96 WELL PLATE"]


def test_whole_run_with_fake_gen5(tmp_path, monkeypatch):
    protocols = tmp_path / "Protocols"
    protocols.mkdir()
    sources = {"CMC_Absorbance_96": _xml(ABS), "Coumarin_96": _xml(FLUOR),
               "Coumarin_AbsSpectrum_96": _xml(SPECTRUM), "shake_5": SHAKE.replace(
                   "</StepList>", ET.tostring(ET.fromstring(_xml(ABS)).find("StepList/ReadStep"),
                                              encoding="unicode") + "</StepList>")}
    for stem, xml in sources.items():
        (protocols / f"{stem}.prt").write_bytes(b"")
        (protocols / f"{stem}.xml").write_text(xml, encoding="utf-8")
    (protocols / "CMC_Absorbance_48.prt").write_bytes(b"")
    (protocols / "CMC_Absorbance_48.xml").write_text(_xml(ABS), encoding="utf-8")
    import biotek_new
    monkeypatch.setattr(biotek_new, "Biotek_Wrapper", lambda **kw: _FakeGen5(protocols))
    monkeypatch.setattr(t, "PROTOCOL_FOLDER", str(protocols))
    monkeypatch.setattr(t, "OUTPUT_ROOT", str(tmp_path / "out"))
    monkeypatch.setattr(t, "reader_options", lambda gen5: {"fake": True})
    summary = t.execute()
    edits = {k: v["result"] for k, v in summary["edits"].items()}
    assert edits["abs_one_wavelength"] == "OK"
    assert edits["abs_two_wavelengths"] == "OK"
    assert edits["abs_spectrum_range"] == "OK"
    assert edits["abs_endpoint_to_spectrum"] == "OK"
    assert edits["shake_10s"] == "OK"
    assert edits["abs_with_shake_first"] == "OK"
    assert edits["fluor_emission_set_procedure"] == "REJECTED"
    assert summary["edits"]["abs_one_wavelength"]["removed_tokens"] == ["BTIProcedure | WellSelection"]
    assert ["CMC_Absorbance_48", "CMC_Absorbance_96"] in summary["duplicates"]
    report = next((tmp_path / "out").glob("*/report.txt")).read_text(encoding="utf-8")
    assert "abs_with_shake_first: OK" in report


def test_modifiable_fields():
    fields = t.modifiable_fields(_xml(MODIFIABLE))
    assert fields and all(isinstance(v, str) for _, v in fields)
