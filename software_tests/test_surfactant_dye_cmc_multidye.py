"""Several dyes on one plate, levels from the CMC guess, and stock units (surfactant_dye_cmc)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from workflows import surfactant_dye_cmc as workflow
from workflows.helpers import stock_units
from workflows.surfactant_dye_cmc import build_plan, cmc_levels, read_protocols, total_demand

BASE = {key: getattr(workflow, key) for key in workflow._CONFIG_KEYS}
BASE["SURFACTANT_STOCK_MM"] = 50.0  # given directly; the default vial file has no stock_ids

DYES = [dict(dye="coumarin-6", stock_vial="coumarin6_stock", stock_uM=918.0),
        dict(dye="pyrene", stock_vial="pyrene_stock", stock_uM=3990.0),
        dict(dye="nile-red", stock_vial="nilered_stock", stock_uM=2180.0)]
BLOCKS = [dict(name="cmc", batch=1, matrix="water", replicates=2,
               surfactant_around_cmc={"levels": 14}, dye_uM=[0.5]),
          dict(name="blank", batch=1, matrix="water", replicates=1, surfactant_x_cmc=[0.0, 3.0], dye_uM=[0.0])]


def config(**changes):
    c = dict(BASE, DYES=DYES, BLOCKS=BLOCKS, READS=["intensity", "fluorescence_spectrum"],
             BATCH_SCHEDULES_MIN=[[0, 60]],
             DISPENSE_PAUSES=[{"batch": 1, "after": "dye", "minutes": 60}])
    c.update(changes)
    return c


class CmcLevelTests(unittest.TestCase):
    def test_levels_span_and_cluster_near_the_cmc(self):
        levels = cmc_levels(8.6, 14)
        self.assertEqual(levels[0], 0.0)
        self.assertAlmostEqual(levels[1], 4.3)
        self.assertAlmostEqual(levels[-1], 25.8)
        steps = np.diff(np.log(levels[1:]))
        self.assertLess(steps[len(steps) // 2], steps[0])   # tighter in the middle...
        self.assertLess(steps[len(steps) // 2], steps[-1])  # ...than at either end

    def test_no_focus_is_even_log_spacing(self):
        steps = np.diff(np.log(cmc_levels(10.0, 5, low_x=0.5, high_x=2.0, focus=0.0, zero=False)))
        self.assertTrue(np.allclose(steps, steps[0]))

    def test_bad_spec_is_refused(self):
        bad = dict(BLOCKS[0], surfactant_around_cmc={"levels": 14, "low_x": 2.0})
        with self.assertRaisesRegex(ValueError, "low_x"):
            build_plan(config(BLOCKS=[bad]))


class MultiDyePlanTests(unittest.TestCase):
    def test_every_block_once_per_dye_on_one_plate(self):
        wells = build_plan(config())["wells"]
        self.assertEqual(len(wells), 96)
        self.assertTrue(wells.well_index.is_unique)
        self.assertEqual(wells.groupby("dye").size().to_dict(), {"coumarin-6": 32, "nile-red": 32, "pyrene": 32})

    def test_each_dye_comes_from_its_own_substocks(self):
        plan = build_plan(config())
        wells = plan["wells"]
        dyed = wells[wells.dye_uM > 0]
        for dye, prefix in (("coumarin-6", "coumarin6_sub"), ("pyrene", "pyrene_sub"), ("nile-red", "nilered_sub")):
            self.assertTrue(dyed[dyed.dye == dye].dye_source.str.startswith(prefix).all(), dye)
        recipes = plan["recipes"]
        for r in recipes[recipes.component == "dye"].itertuples():
            self.assertTrue(r.name.startswith(workflow._slug(r.dye) + "_sub_"))
        # blanks get pure solvent
        self.assertTrue((wells[wells.dye_uM == 0].dye_source == BASE["DYE_SOLVENT_VIAL"]).all())

    def test_surfactant_substocks_are_shared_by_the_dyes(self):
        plan = build_plan(config())
        one = build_plan(config(DYES=DYES[:1]))
        surf = lambda p: sorted(p["recipes"].loc[p["recipes"].component == "surfactant", "name"])
        self.assertEqual(surf(plan), surf(one))
        # three dyes put three times the surfactant into wells, from the same substocks
        self.assertAlmostEqual(plan["wells"].surfactant_ul.sum(), 3 * one["wells"].surfactant_ul.sum())
        demand = total_demand(plan)
        self.assertGreater(demand[BASE["SURFACTANT_STOCK_VIAL"]], total_demand(one)[BASE["SURFACTANT_STOCK_VIAL"]])

    def test_same_levels_for_every_dye(self):
        wells = build_plan(config())["wells"]
        levels = {dye: sorted(g.surfactant_mM.round(6)) for dye, g in wells.groupby("dye")}
        self.assertEqual(len({tuple(v) for v in levels.values()}), 1)

    def test_reads_are_per_dye(self):
        reads = read_protocols(config())
        self.assertEqual(set(reads), {"coumarin-6", "pyrene", "nile-red"})
        self.assertEqual([r[1] for r in reads["pyrene"]],
                         [r"C:\Protocols\CMC_Fluorescence_96.prt", r"C:\Protocols\Pyrene_FluorSpectrum_HiRes_96.prt"])

    def test_old_coumarin_configs_read_the_same_files(self):
        # what the workflow read before measurements.yaml (commit 4d244b1b)
        before = [("fluorescence", r"C:\Protocols\Coumarin_96.prt", "endpoint"),
                  ("absorbance", r"C:\Protocols\Coumarin_Abs_96.prt", "endpoint"),
                  ("Coumarin_FluorSpectrum_96", r"C:\Protocols\Coumarin_FluorSpectrum_96.prt", "spectrum"),
                  ("Coumarin_AbsSpectrum_96", r"C:\Protocols\Coumarin_AbsSpectrum_96.prt", "spectrum")]
        import yaml
        for name in ("surfactant_dye_cmc.yaml", "surfactant_dye_cmc_queue/dye_last.yaml"):
            c = yaml.safe_load(open(f"workflow_configs/{name}"))
            self.assertEqual([r[:3] for r in read_protocols(c)["coumarin-6"]], before, name)

    def test_plate_reads_cover_every_well_once(self):
        c = config(READS=["intensity", "turbidity"])
        reads = read_protocols(c)
        self.assertEqual([r[0] for r in reads[workflow.PLATE_READS]], ["turbidity"])
        wells = build_plan(c)["wells"]
        calls = []

        def read(paths, well_indices, **kwargs):
            calls.append((tuple(paths), tuple(well_indices)))
            return None

        with tempfile.TemporaryDirectory() as folder:
            lash = SimpleNamespace(simulate=True, logger=mock.Mock(), measure_wellplate=read)
            result = workflow.measure_batch(lash, c, wells, 1, reads, np.random.default_rng(0), Path(folder))
        self.assertEqual(len(calls), 2 * 4)  # plate trip + three dye trips, at two read times
        self.assertEqual(len(calls[0][1]), 96)
        self.assertEqual(len(result), 2 * 96)  # one row per well per read time, with turbidity merged in
        self.assertTrue(result.turbidity_600.notna().all())

    def test_shake_only_before_each_batchs_first_plate_trip(self):
        c = config(READS=["intensity", "turbidity"])
        wells = build_plan(c)["wells"]
        for setting, expected in ((300, 300), (0, None), (None, None)):
            shakes = []

            def read(paths, well_indices, **kwargs):
                shakes.append(kwargs.get("shake_seconds"))
                return None

            with self.subTest(SHAKE_SECONDS=setting), tempfile.TemporaryDirectory() as folder:
                lash = SimpleNamespace(simulate=True, logger=mock.Mock(), measure_wellplate=read)
                workflow.measure_batch(lash, {**c, "SHAKE_SECONDS": setting}, wells, 1, read_protocols(c),
                                       np.random.default_rng(0), Path(folder))
                self.assertEqual(shakes, [expected] + [None] * 7)  # 4 trips at each of 2 read times
        self.assertEqual(workflow.shake_seconds({}), workflow.SHAKE_SECONDS)  # older configs: default
        for bad in (-1, 4000, "300", True):
            with self.assertRaisesRegex(ValueError, "SHAKE_SECONDS"):  # refused before the run
                build_plan(config(SHAKE_SECONDS=bad))

    def test_unknown_read_and_missing_plate_size_are_refused(self):
        with self.assertRaisesRegex(ValueError, "no dye in this run"):
            build_plan(config(READS=["intensity", "nonsense"]))
        with self.assertRaisesRegex(ValueError, "no 48 WELL PLATE version"):
            read_protocols(config(WELLPLATE_TYPE="48 WELL PLATE", READS=["intensity", "fluorescence_spectrum"]))

    def test_duplicate_dyes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "own dye"):
            build_plan(config(DYES=[DYES[0], dict(DYES[0], stock_vial="other")]))

    def test_single_dye_config_still_plans_as_before(self):
        # one dye keeps the old substock names (dye_sub_<n>), so existing vial layouts still fit
        wells = build_plan(config(DYES=[dict(DYES[0], stock_uM=300.0)], BLOCKS=BASE["BLOCKS"],
                                  READS=BASE["READS"], BATCH_SCHEDULES_MIN=BASE["BATCH_SCHEDULES_MIN"],
                                  DISPENSE_PAUSES=BASE["DISPENSE_PAUSES"]))["wells"]
        self.assertEqual(set(wells.dye), {"coumarin-6"})
        self.assertTrue(wells.loc[wells.dye_uM > 0, "dye_source"].str.startswith("dye_sub").all())

    def test_old_coumarin_configs_plan_the_same_plate(self):
        import yaml
        for name in ("surfactant_dye_cmc.yaml", "surfactant_dye_cmc_queue/dye_last.yaml"):
            c = yaml.safe_load(open(f"workflow_configs/{name}"))
            resolved = workflow.resolve_stocks(c)
            self.assertEqual(resolved["SURFACTANT_STOCK_MM"], 50.0)  # SDS-001 in stocks.csv
            self.assertEqual(resolved["DYES"][0]["stock_uM"], 918.0)  # COUMARIN6-004, as the config had
            wells = build_plan(c)["wells"]
            self.assertEqual(wells.groupby("block").size().to_dict(), {"cmc": 42, "dye_matrix": 44, "stock_check": 10})

    def test_each_dye_is_read_on_its_own_wells(self):
        c = config()
        wells = build_plan(c)["wells"]
        calls = []

        def read(paths, well_indices, **kwargs):
            calls.append((tuple(paths), tuple(well_indices)))
            return None

        with tempfile.TemporaryDirectory() as folder:
            lash = SimpleNamespace(simulate=True, logger=mock.Mock(), measure_wellplate=read)
            result = workflow.measure_batch(lash, c, wells, 1, read_protocols(c), np.random.default_rng(0), Path(folder))
            spectra = pd.read_csv(Path(folder) / "spectra.csv")
        self.assertEqual(len(calls), 3 * 2)  # three dyes x two read times
        by_dye = wells.groupby("dye").well_index.apply(set).to_dict()
        for paths, indices in calls[:3]:
            dye = next(d for d, s in by_dye.items() if s == set(indices))
            self.assertIn(dye, {"coumarin-6", "pyrene", "nile-red"})
        pyrene = result[result.dye == "pyrene"]
        self.assertTrue(pyrene.ratio.notna().all())                 # I1/I3 for the analysis
        self.assertTrue(result[result.dye != "pyrene"].ratio.isna().all())
        self.assertEqual(set(spectra.dye), {"coumarin-6", "pyrene", "nile-red"})


    def test_analysis_runs_once_per_dye(self):
        c = config(BATCH_SCHEDULES_MIN=[[0, 60, 120]])
        wells = build_plan(c)["wells"]
        logger = mock.Mock()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            lash = SimpleNamespace(simulate=True, logger=logger, measure_wellplate=lambda *a, **k: None)
            workflow.measure_batch(lash, c, wells, 1, read_protocols(c), np.random.default_rng(1), out)
            wells.to_csv(out / "planned_wells.csv", index=False)
            workflow.run_analysis(c, out, None, True, logger)
            for slug, dye in (("coumarin6", "coumarin-6"), ("pyrene", "pyrene"), ("nilered", "nile-red")):
                folder_d = out / "by_dye" / slug
                self.assertEqual(set(pd.read_csv(folder_d / "results.csv").dye), {dye})
                self.assertTrue((folder_d / "analysis" / "2_cmc_fits.csv").exists(), slug)
        failed = [call for call in logger.warning.call_args_list if "analysis failed" in str(call)]
        self.assertEqual(failed, [])


    def test_dye_diluent_moves_to_the_next_solvent_vial(self):
        c = config(SOLVENT_REFILL_VIAL=["e1", "e2", "e3"])
        volumes = {"e1": 3.0, "e2": 10.0, "e3": 10.0}
        lash = SimpleNamespace(nr_robot=SimpleNamespace(get_vial_info=lambda vial, key: volumes[vial]))
        self.assertEqual(workflow._solvent_vial_for(lash, c, "e1", 1.5), "e1")
        self.assertEqual(workflow._solvent_vial_for(lash, c, "e1", 4.5), "e2")
        self.assertEqual(workflow.planning_rules(c)["solvent_diluent_vial"], "e1")


class StockUnitTests(unittest.TestCase):
    def test_conversions(self):
        self.assertAlmostEqual(stock_units.convert(918, "µM", "uM"), 918.0)
        self.assertAlmostEqual(stock_units.convert(3.99, "mM", "uM"), 3990.0)
        self.assertAlmostEqual(stock_units.convert(14.42, "g/L", "mM", "SDS"), 14.42 / 288.38 * 1e3)
        self.assertAlmostEqual(stock_units.convert(1.0, "% w/v", "mM", "SDS"), 10.0 / 288.38 * 1e3)

    def test_mass_units_need_a_molecular_weight(self):
        with self.assertRaisesRegex(ValueError, "molecular weight"):
            stock_units.convert(1.0, "g/L", "mM", "unknown_thing")

    def test_concentration_from_the_vial_stock_id(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            pd.DataFrame([dict(vial_name="S", stock_id="S-1"), dict(vial_name="D", stock_id="D-1"),
                          dict(vial_name="X", stock_id="")]).to_csv(folder / "vials.csv", index=False)
            pd.DataFrame([dict(stock_id="S-1", material="SDS", concentration="14.42", units="g/L"),
                          dict(stock_id="D-1", material="pyrene", concentration="3.99", units="mM")]
                         ).to_csv(folder / "stocks.csv", index=False)
            get = lambda vial, to: stock_units.stock_concentration(folder / "vials.csv", vial, to, folder / "stocks.csv")
            self.assertAlmostEqual(get("S", "mM"), 50.0, places=1)
            self.assertAlmostEqual(get("D", "uM"), 3990.0)
            with self.assertRaisesRegex(ValueError, "no stock_id"):
                get("X", "uM")

    def test_null_concentrations_are_filled_from_stocks_csv(self):
        # Its own vial file (the deck file's stock_ids change as stocks are remade).
        rows = [("SDS_stock", "SDS-001"), ("coumarin6_stock", "COUMARIN6-004"),
                ("pyrene_stock", "PYRENE-001"), ("nilered_stock", "NILERED-001")]
        folder = tempfile.mkdtemp()
        vial_file = str(Path(folder) / "vials.csv")
        pd.DataFrame([dict(vial_name=v, stock_id=s) for v, s in rows]).to_csv(vial_file, index=False)
        c = config(INPUT_VIAL_STATUS_FILE=vial_file, SURFACTANT_STOCK_MM=None,
                   DYES=[dict(d, stock_uM=None) for d in DYES])
        resolved = workflow.resolve_stocks(c)
        self.assertEqual(resolved["SURFACTANT_STOCK_MM"], 50.0)
        self.assertEqual({d["dye"]: d["stock_uM"] for d in resolved["DYES"]},
                         {"coumarin-6": 918.0, "pyrene": 3990.0, "nile-red": 2180.0})
        self.assertIsNone(c["DYES"][0]["stock_uM"])  # the config itself is not changed


if __name__ == "__main__":
    unittest.main()
