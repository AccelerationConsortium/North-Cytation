"""Shakes set from code (biotek_new.shake, Lash_E.measure_wellplate(shake_seconds=...)).
Gen5 itself is checked by hardware_tests/cytation_procedure_edit_read_test.py."""
import ast
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import biotek_new
from biotek_new import Biotek_Wrapper, shake_procedure_xml, shake_seconds_in
from workflow_config_manager import ConfigManager

ROOT = Path(__file__).resolve().parents[1]

# What Gen5 returned for CMC_Absorbance_96.prt on 2026-12-02.
BASE = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<BTIProcedure Version="1.00">
  <Labware><Type>Microplate</Type><Name>96 WELL PLATE</Name><UseLid>false</UseLid></Labware>
  <WellSelection>Runtime</WellSelection>
  <StepList>
    <ReadStep><Detection>Absorbance</Detection><ReadType>EndPoint</ReadType><Wells>Full Plate</Wells>
      <Measurements><Measurement Index="1"><Wavelength>600</Wavelength></Measurement></Measurements>
      <ReadSpeed>Sweep</ReadSpeed></ReadStep>
  </StepList>
  <Options><SkipLoadPlateDialog>false</SkipLoadPlateDialog></Options>
</BTIProcedure>"""


def test_default_shake_is_double_orbital_3mm_fast_and_drops_what_gen5_rejects():
    root = ET.fromstring(shake_procedure_xml(BASE, 300))
    assert root.find("WellSelection") is None and root.find("Options") is None
    steps = [el.tag for el in root.find("StepList")]
    assert steps == ["ShakeStep", "ReadStep"]
    shake = root.find("StepList/ShakeStep")
    assert {el.tag: el.text for el in shake} == {
        "Mode": "DoubleOrbital", "DurationSec": "300.000", "DisplacementMM": "3", "OrbitalSpeed": "Fast"}
    assert root.findtext("Labware/Name") == "96 WELL PLATE"


def test_shake_xml_replaces_old_shake_and_delay_steps():
    old = BASE.replace("<StepList>", "<StepList><ShakeStep><DurationSec>5</DurationSec></ShakeStep>"
                                     "<DelayStep><DurationSec>300</DurationSec></DelayStep>")
    xml = shake_procedure_xml(old, 10, mode="Linear")
    assert [el.tag for el in ET.fromstring(xml).find("StepList")] == ["ShakeStep", "ReadStep"]
    assert shake_seconds_in(xml) == 10
    assert ET.fromstring(xml).find("StepList/ShakeStep/OrbitalSpeed") is None


@pytest.mark.parametrize("seconds", [0, -5, 4000, True, "300", None])
def test_shake_xml_refuses_bad_seconds(seconds):
    with pytest.raises(ValueError):
        shake_procedure_xml(BASE, seconds)


def test_shake_xml_refuses_bad_mode():
    with pytest.raises(ValueError):
        shake_procedure_xml(BASE, 10, mode="Vortex")


class FakePlate:
    def __init__(self, refuse=None, report_seconds=None):
        self.xml, self.refuse, self.report_seconds, self.reads = BASE, refuse, report_seconds, 0
        self.kept_in = False

    def get_procedure(self):
        if self.report_seconds is not None:
            return shake_procedure_xml(BASE, self.report_seconds)
        return self.xml

    def _invoke_method(self, name, xml):
        assert name == "SetProcedure"
        if self.refuse:
            raise RuntimeError(self.refuse)
        self.xml = xml

    def keep_plate_in_after_read(self):
        self.kept_in = True


def _reader(plate):
    reader = object.__new__(Biotek_Wrapper)
    reader.simulate = False
    reader.logger = None
    reader.biotek = MagicMock()
    reader.biotek.new_experiment.return_value.plates.add.return_value = plate
    reader.monitor_plate_read = MagicMock()
    return reader


def test_reader_shake_sets_checks_and_reads_with_plate_kept_in():
    plate = FakePlate()
    reader = _reader(plate)
    reader.shake(120, plate_type="48 WELL PLATE")
    reader.biotek.new_experiment.assert_called_once_with(biotek_new.SHAKE_BASE_PROTOCOLS["48 WELL PLATE"])
    assert shake_seconds_in(plate.xml) == 120
    assert plate.kept_in
    reader.monitor_plate_read.assert_called_once_with(plate)


def test_reader_shake_stops_when_gen5_refuses():
    reader = _reader(FakePlate(refuse="Token X is not supported"))
    with pytest.raises(RuntimeError, match="refused"):
        reader.shake(10)
    reader.monitor_plate_read.assert_not_called()


def test_reader_shake_stops_when_gen5_reports_other_length():
    reader = _reader(FakePlate(report_seconds=5))
    with pytest.raises(RuntimeError, match="5.0 s shake"):
        reader.shake(10)
    reader.monitor_plate_read.assert_not_called()


def test_reader_shake_refuses_unknown_plate_type_even_simulated():
    reader = _reader(FakePlate())
    reader.simulate = True
    with pytest.raises(ValueError):
        reader.shake(10, plate_type="384 WELL PLATE")
    reader.shake(10)  # simulated: no Gen5 calls
    reader.biotek.new_experiment.assert_not_called()


def _measure_wellplate():
    source = ROOT / "master_usdl_coordinator.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Lash_E")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "measure_wellplate")
    check = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_check_wait_seconds")
    namespace = {"pd": pd, "os": os, "np": np}
    exec(compile(ast.Module(body=[check, method], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["measure_wellplate"]


def _lash(simulate=False):
    lash = MagicMock()
    lash.simulate = simulate
    lash._resolve_plate.return_value = ("plate-1", "48 WELL PLATE", False, "48 WELL PLATE")
    lash.nr_track.inventory.definitions = {"48 WELL PLATE": {"num_wells": 48}}
    lash._run_plate_protocol.return_value = pd.DataFrame({"600": [0.1]})
    return lash


def test_measure_wellplate_shake_is_off_by_default():
    lash = _lash()
    _measure_wellplate()(lash, "read.prt", [0])
    lash.shake_wellplate_in_cytation.assert_not_called()


def test_measure_wellplate_shakes_once_before_reads():
    lash = _lash()
    order = []
    lash.shake_wellplate_in_cytation.side_effect = lambda *a, **k: order.append("shake")
    lash._run_plate_protocol.side_effect = lambda *a, **k: order.append("read") or pd.DataFrame({"600": [0.1]})
    _measure_wellplate()(lash, "read.prt", [0, 1], repeats=2, shake_seconds=300, wait_after_shake_seconds=60)
    assert order == ["shake", "read", "read"]
    lash.shake_wellplate_in_cytation.assert_called_once_with(300, "48 WELL PLATE", wait_seconds=60, mode="DoubleOrbital")


def test_measure_wellplate_refuses_shake_and_file_together_before_moving():
    lash = _lash()
    with pytest.raises(ValueError):
        _measure_wellplate()(lash, "read.prt", [0], shake_seconds=10, preparation_protocol="shake_5.prt")
    with pytest.raises(ValueError):
        _measure_wellplate()(lash, "read.prt", [0], shake_seconds=10, wait_after_shake_seconds=-1)
    lash.move_wellplate_to_cytation.assert_not_called()


def test_old_saved_config_without_new_keys_still_loads():
    workflow = {"SIMULATE": True, "INPUT_VIAL_STATUS_FILE": None, "SHAKE_SECONDS": 300,
                "_CONFIG_KEYS": ["SIMULATE", "INPUT_VIAL_STATUS_FILE", "SHAKE_SECONDS"],
                "_OPTIONAL_CONFIG_KEYS": ("SHAKE_SECONDS",)}
    selected = ConfigManager.resolve_workflow_config("w", workflow, config={"SIMULATE": True,
                                                     "INPUT_VIAL_STATUS_FILE": None}, show_gui=False)
    assert selected["SHAKE_SECONDS"] == 300
    selected = ConfigManager.resolve_workflow_config("w", workflow, config={
        "SIMULATE": True, "INPUT_VIAL_STATUS_FILE": None, "SHAKE_SECONDS": 30}, show_gui=False)
    assert selected["SHAKE_SECONDS"] == 30
    workflow["_OPTIONAL_CONFIG_KEYS"] = ()
    with pytest.raises(KeyError):
        ConfigManager.resolve_workflow_config("w", workflow, config={"SIMULATE": True,
                                              "INPUT_VIAL_STATUS_FILE": None}, show_gui=False)


def test_target_samples_shake_options():
    from workflows import surfactant_target_samples as w
    assert w.shake_options({"SHAKE_SECONDS": 300, "WAIT_AFTER_SHAKE_SECONDS": 300,
                            "PREPARATION_PROTOCOL_FILE": None}) == {
        "shake_seconds": 300, "wait_after_shake_seconds": 300}
    assert w.shake_options({"SHAKE_SECONDS": 0, "PREPARATION_PROTOCOL_FILE": None}) == {}
    assert w.shake_options({"PREPARATION_PROTOCOL_FILE": "old.prt", "SHAKE_SECONDS": 300}) == {
        "preparation_protocol": "old.prt"}
    with pytest.raises(ValueError):
        w.shake_options({"SHAKE_SECONDS": -1, "PREPARATION_PROTOCOL_FILE": None})


def test_no_workflow_config_still_names_a_shake_file():
    """Configs the four workflows read by default use seconds now (old saved lists may not)."""
    for name in ("fluorescence_calibration_workflow", "surfactant_target_samples",
                 "surfactant_grid_adaptive_concentrations"):
        text = (ROOT / "workflow_configs" / f"{name}.yaml").read_text(encoding="utf-8")
        assert "shake_" not in text, name
    for path in (ROOT / "workflow_configs" / "fluorescence_six_pairs").glob("*.yaml"):
        assert "shake_" not in path.read_text(encoding="utf-8"), path.name


def test_ailsa_and_adaptive_shake_steps_call_the_shared_shake(monkeypatch):
    from workflows import surfactant_grid_ailsa as ailsa
    from workflows import surfactant_grid_adaptive_concentrations as adaptive
    lash = MagicMock()
    ailsa.shake_study_wellplate(lash)
    lash.shake_wellplate_in_cytation.assert_called_once_with(300, ailsa.WELLPLATE_TYPE, wait_seconds=300)

    lash = MagicMock()
    adaptive.shake_wellplate(lash)
    lash.shake_wellplate_in_cytation.assert_called_once_with(300, "96 WELL PLATE", wait_seconds=300)
    lash.cytation.run_protocol.assert_not_called()

    lash = MagicMock()  # an older config naming the file still runs the file
    monkeypatch.setattr(adaptive, "SHAKE_WAIT_PROTOCOL", r"C:\Protocols\shake_5_wait_5.prt")
    lash.simulate = False
    adaptive.shake_wellplate(lash)
    lash.cytation.run_protocol.assert_called_once_with(r"C:\Protocols\shake_5_wait_5.prt", [0])
    lash.shake_wellplate_in_cytation.assert_not_called()


def test_real_coordinator_shake_in_simulation_logs_and_skips_wait(monkeypatch):
    import master_usdl_coordinator as m
    lash = object.__new__(m.Lash_E)
    lash.simulate = True
    lash.logger = MagicMock()
    lash.cytation = Biotek_Wrapper(simulate=True)
    sleeps = []
    monkeypatch.setattr(m.time, "sleep", sleeps.append)
    lash.shake_wellplate_in_cytation(300, "96 WELL PLATE", wait_seconds=300)
    assert sleeps == [] and lash._cytation_reading is False
    with pytest.raises(ValueError):
        lash.shake_wellplate_in_cytation(300, "96 WELL PLATE", wait_seconds=-1)
    lash.simulate = False
    lash.cytation = MagicMock()
    lash.shake_wellplate_in_cytation(10, "48 WELL PLATE", wait_seconds=5)
    lash.cytation.shake.assert_called_once_with(10, plate_type="48 WELL PLATE", mode="DoubleOrbital")
    assert sleeps == [5]
