"""Adaptive CMC search in surfactant_dye_cmc: round 1 from the stock, round 2 from
recommenders/cmc_window.py (workflow_configs/surfactant_dye_cmc_adaptive.yaml)."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from workflows import surfactant_dye_cmc as w  # noqa: E402

CONFIG = ROOT / "workflow_configs" / "surfactant_dye_cmc_adaptive.yaml"


def config(**changes):
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    c.update(changes)
    return w.resolve_stocks(c)


def round1_results(c, cmc, width_fold=1.4):
    """Fake first read of round 1: pyrene I1/I3 falling from 1.16 to 1.0 at `cmc` mM."""
    plan = w.build_plan(c)
    r1 = plan["wells"][plan["wells"].block == "round1"].copy()
    x = np.log10(r1.surfactant_mM)
    wd = math.log10(width_fold) / (2 * math.log(9))
    rng = np.random.default_rng(0)
    r1["ratio"] = (1.16 - 0.16 / (1 + np.exp(-(x - math.log10(cmc)) / wd))) * (1 + 0.005 * rng.standard_normal(len(r1)))
    r1["timepoint_min"] = 0
    return r1


def test_plan_fills_the_plate_with_round1_then_three_dyes():
    plan = w.build_plan(config())
    wells = plan["wells"]
    assert len(wells) == 96
    counts = wells.groupby(["block", "dye"]).size().to_dict()
    assert counts[("round1", "pyrene")] == 12
    for dye in ("coumarin-6", "nile-red", "pyrene"):
        assert counts[("round2", dye)] == 26          # (0 + 12 levels) x 2
        assert counts[("blank", dye)] == 2            # water and top, no dye
    r1 = wells[wells.block == "round1"].surfactant_mM
    top = w.top_surfactant_mM(config())
    assert r1.max() == pytest.approx(top) and r1.min() == pytest.approx(top / 1e5)
    assert set(wells[wells.block == "blank"].surfactant_mM.round(6)) == {0.0, round(top, 6)}


def test_round2_is_planned_from_round1_results():
    c = config()
    recs = w.round_recommendations(c, round1_results(c, cmc=7.2))
    rec = recs["round2"]
    assert rec["decision"] == "found" and rec["dye"] == "pyrene" and rec["read_min"] == 0
    assert min(rec["levels"]) < 7.2 < max(rec["levels"])
    rows = w.extra_block_targets(c, 2, round1_results(c, cmc=7.2))
    assert len(rows) == 3 * 13 * 2
    assert sorted(rows.surfactant_mM.unique())[0] == 0.0
    assert rows.groupby("dye").size().to_dict() == {"coumarin-6": 26, "nile-red": 26, "pyrene": 26}


def test_round2_plan_fits_the_plate_and_its_substocks_exist():
    """Plan batch 2 for real from round-1 data: wells fit, and every new substock vial is in the vial file."""
    c = config()
    rng = np.random.default_rng(c.get("RANDOMIZATION_SEED", 42))
    wells1, planned1, _ = w.plan_batch(c, 1, None, set(), rng)
    after = w.after_batch(planned1)
    vials = set(pd.read_csv(ROOT / c["INPUT_VIAL_STATUS_FILE"]).vial_name)
    for cmc in (0.003, 0.2, 7.2, 30.0):
        wells2, _, recipes2 = w.plan_batch(c, 2, [dict(s) for s in after], set(wells1.well_index), rng,
                                           round1_results(c, cmc=cmc))
        assert len(wells2) == 84
        assert set(recipes2.name) <= vials, f"CMC {cmc}: substocks missing from the vial file"


def test_no_transition_and_near_top_are_reported():
    c = config()
    flat = round1_results(c, cmc=1e4)                       # far above the top: nothing moves
    assert w.round_recommendations(c, flat)["round2"]["decision"] == "none"
    near = round1_results(c, cmc=0.75 * w.top_surfactant_mM(c))
    assert w.round_recommendations(c, near)["round2"]["decision"] in ("near_top", "found")


def test_before_round1_is_read_the_plan_is_provisional():
    rec = w.round_recommendations(config())["round2"]
    assert rec["decision"] == "provisional" and len(rec["levels"]) == 12


def test_round1_dye_can_be_switched():
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    c["BLOCKS"][0]["dyes"] = ["coumarin-6"]
    plan = w.build_plan(w.resolve_stocks(c))
    assert set(plan["wells"][plan["wells"].block == "round1"].dye) == {"coumarin-6"}


@pytest.mark.parametrize("change, message", [
    (lambda b: b[1]["surfactant_from_round"].update(block="nope"), "is not a block"),
    (lambda b: b[0].pop("dyes"), "one dye"),
    (lambda b: b[1].update(batch=1), "earlier batch"),
    (lambda b: b[0].update(dyes=["rhodamine"]), "dyes must be"),
])
def test_bad_adaptive_blocks_are_rejected(change, message):
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    change(c["BLOCKS"])
    with pytest.raises(ValueError, match=message):
        w.validate_config(w.resolve_stocks(c))


def test_cmc_guess_is_needed_only_where_used():
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    c["BLOCKS"].append({"name": "extra", "batch": 2, "matrix": "water", "replicates": 1,
                        "surfactant_x_cmc": [1.0], "dye_uM": [0.5]})
    with pytest.raises(ValueError, match="SURFACTANT_CMC_MM must be positive"):
        w.validate_config(w.resolve_stocks(c))


def test_fit_checks_are_written_for_round2(tmp_path):
    c = config()
    rows = w.extra_block_targets(c, 2, round1_results(c, cmc=7.2))
    x = np.log10(rows.surfactant_mM.where(rows.surfactant_mM > 0, 1e-9))
    rows["timepoint_min"] = 0
    rows["ratio"] = 1.16 - 0.16 / (1 + np.exp(-(x - math.log10(7.2)) / 0.02))
    for dye, col in (("coumarin-6", "fluorescence_470_510"), ("nile-red", "fluorescence_550_648")):
        mine = rows.dye == dye
        rows.loc[mine, col] = 500 + 20000 / (1 + np.exp(-(x[mine] - math.log10(7.2)) / 0.02))
    rows.to_csv(tmp_path / "results.csv", index=False)
    checks = w.write_fit_checks(c, tmp_path)
    assert set(checks.dye) == {"coumarin-6", "nile-red", "pyrene"}
    assert (checks.midpoint.between(6.0, 8.5)).all()
    assert (tmp_path / "fit_checks.csv").exists()


def test_dilute_substocks_are_topped_up_from_lower_down():
    """A 23x substock (200 uL parent per top-up brings 4.6 mL) refills below 3.4 mL, not 4 mL."""
    from workflows.helpers.well_plan import refill_level
    assert refill_level(4.0, 0.35, 0.2, 8.0) == 4.0
    assert refill_level(4.0, 0.2597 / 6, 0.2, 8.0, 0.195) == pytest.approx(8.0 - 0.2 * 6 / 0.2597 - 0.195)
    with pytest.raises(ValueError):
        refill_level(4.0, 0.02, 0.2, 8.0)


def test_this_config_uses_40_uL_and_the_scheduler_keeps_it():
    """SURFACTANT_PREFERRED_MIN_UL: 40 in this config only (default 75)."""
    from workflow_config_manager import ConfigManager
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["INPUT_VIAL_STATUS_FILE"] = str(ROOT / raw["INPUT_VIAL_STATUS_FILE"])
    selected = ConfigManager.resolve_workflow_config("surfactant_dye_cmc", dict(vars(w)), config=raw, show_gui=False)
    assert selected["SURFACTANT_PREFERRED_MIN_UL"] == 40.0
    assert w.planning_rules(config())["preferred_min_ul"]["surfactant"] == 40.0


def test_round1_substocks_cover_any_round2_level():
    """Adaptive runs: round 1 makes 7 SDS substocks that reach every level of its range
    with 40-195 uL, so round 2 never needs a new one, wherever the CMC lands."""
    c = config()
    top = w.top_surfactant_mM(c)
    for cmc in np.geomspace(top / 9e4, top * 0.95, 12):
        for width in (1.4, 100):
            rng = np.random.default_rng(42)
            wells1, planned1, recipes1 = w.plan_batch(c, 1, None, set(), rng)
            assert (recipes1.component == "surfactant").sum() == 7
            _, _, recipes2 = w.plan_batch(c, 2, [dict(s) for s in w.after_batch(planned1)], set(wells1.well_index),
                                          rng, round1_results(c, cmc, width))
            assert (recipes2.component == "surfactant").sum() == 0, f"CMC {cmc:.3g}, width {width}"


def test_fixed_runs_do_not_cover_a_range():
    three = yaml.safe_load((ROOT / "workflow_configs" / "surfactant_dye_cmc_3dye.yaml").read_text(encoding="utf-8"))
    assert w.adaptive_cover(w.resolve_stocks(three), 1) is None
    assert w.adaptive_cover(config(), 1) == pytest.approx((w.top_surfactant_mM(config()) / 1e5, w.top_surfactant_mM(config())))
    assert w.adaptive_cover(config(), 2) is None


def test_cover_range_leaves_no_gaps():
    from workflows.helpers.well_plan import _cover_range, _variable_source, stock_sources
    rules = w.planning_rules(config())
    sources = stock_sources(rules)
    _cover_range(0.0005, 48.75, "surfactant", sources, 195.0, rules)
    for level in np.geomspace(0.0005, 48.75, 3000):
        assert _variable_source(level, "surfactant", sources, 195.0, rules) is not None


def test_dye_stocks_and_reused_dye_substocks_are_vortexed_first():
    reused = [{"name": "SDS_sub_1", "component": "surfactant"}, {"name": "nilered_sub_1", "component": "dye"}]
    vials = w.dye_vials_to_vortex(config(), reused)
    assert set(vials) == {"pyrene_stock", "coumarin6_stock", "nilered_stock", "nilered_sub_1"}
    assert w.VORTEX_SECONDS == 10
