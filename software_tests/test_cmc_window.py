"""recommenders/cmc_window.py: round-1 levels, round-2 recommendation, fit checks.

Synthetic data: a logistic step in log10 concentration with 1% noise (about the scatter
of the 11-30 pyrene ratios; coumarin-6 cases add odd wells). Thresholds and their evidence:
docs/plans/adaptive_cmc_recommender.md.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recommenders import cmc_window as cw  # noqa: E402

TOP = 48.75   # 50 mM SDS stock, 195 of 200 uL


def step(conc, cmc, width_fold=1.4, lo=1.0, hi=0.8):
    """Signal from lo (below the CMC) to hi (above); width_fold = 10-90% span as a fold."""
    w = math.log10(width_fold) / (2 * math.log(9))
    x = np.log10(np.asarray(conc, float))
    return lo + (hi - lo) / (1 + np.exp(-(x - math.log10(cmc)) / w))


def noisy(y, rng, cv=0.01, odd=0.0):
    y = np.asarray(y, float) * (1 + cv * rng.standard_normal(len(y)))
    if odd:
        y = np.where(rng.random(len(y)) < odd, y * (1 + 0.3 * rng.standard_normal(len(y))), y)
    return y


# ---------------------------------------------------------------- round 1

def test_round1_levels_span_five_decades_from_the_top():
    levels = cw.round1_levels(TOP)
    assert len(levels) == 12
    assert levels[-1] == pytest.approx(TOP)
    assert levels[0] == pytest.approx(TOP / 1e5)
    steps = np.diff(np.log10(levels))
    assert np.allclose(steps, steps[0])        # even in log, ~2.85x apart


def test_round1_levels_with_a_guess_stay_inside_the_range():
    levels = cw.round1_levels(TOP, guess=1.0)
    assert levels[0] == pytest.approx(1.0 / 100) and levels[-1] == pytest.approx(30.0)
    near_top = cw.round1_levels(TOP, guess=20.0)
    assert near_top[-1] == pytest.approx(TOP)  # guess x 30 clipped to the top


# ---------------------------------------------------------------- round 2

def test_sharp_transition_is_found_and_round2_packs_around_it():
    rng = np.random.default_rng(0)
    conc = cw.round1_levels(TOP)
    rec = cw.recommend(conc, noisy(step(conc, 7.2), rng), "down", TOP)
    assert rec["decision"] == "found"
    assert rec["fit"]["midpoint"] == pytest.approx(7.2, rel=0.5)  # round 1 is coarse; round 2 refines
    levels = np.array(rec["levels"])
    assert len(levels) == 12 and levels.max() <= TOP * (1 + 1e-9)
    assert levels.min() < 7.2 < levels.max()
    assert np.median(levels) == pytest.approx(rec["fit"]["midpoint"], rel=0.6)
    # top end reaches further than the bottom (other dyes may sit higher)
    mid = math.log10(rec["fit"]["midpoint"])
    assert math.log10(levels.max()) - mid > mid - math.log10(levels.min())


def test_broad_transition_gets_a_wider_spread_window():
    rng = np.random.default_rng(1)
    conc = cw.round1_levels(TOP)
    sharp = cw.recommend(conc, noisy(step(conc, 0.5), rng), "down", TOP)
    broad = cw.recommend(conc, noisy(step(conc, 0.5, width_fold=30), rng), "down", TOP)
    assert sharp["decision"] == broad["decision"] == "found"
    span = lambda r: math.log10(max(r["levels"]) / min(r["levels"]))
    assert span(broad) > span(sharp) + 0.5
    assert broad["fit"]["width_fold"] > 5


def test_rising_dye_works_the_same_way():
    rng = np.random.default_rng(2)
    conc = cw.round1_levels(TOP)
    y = noisy(step(conc, 0.2, lo=100, hi=4000), rng, cv=0.02, odd=0.07)
    rec = cw.recommend(conc, y, "up", TOP)
    assert rec["decision"] == "found"
    assert rec["fit"]["midpoint"] == pytest.approx(0.2, rel=0.6)


def test_wrong_direction_is_not_a_transition():
    rng = np.random.default_rng(3)
    conc = cw.round1_levels(TOP)
    rec = cw.recommend(conc, noisy(step(conc, 0.2, lo=1.0, hi=1.3), rng), "down", TOP)
    assert rec["decision"] != "found"


def test_flat_data_spreads_round2_over_the_whole_range():
    rng = np.random.default_rng(4)
    conc = cw.round1_levels(TOP)
    rec = cw.recommend(conc, noisy(np.ones(12), rng), "down", TOP)
    assert rec["decision"] == "none"
    assert min(rec["levels"]) == pytest.approx(min(conc)) and max(rec["levels"]) == pytest.approx(TOP)
    assert any("no transition" in w for w in rec["warnings"])


def test_cmc_just_below_the_top_fills_the_top_decade():
    rng = np.random.default_rng(5)
    top = 15 * 0.975                       # 15 mM SDS stock: only the top round-1 well is above 7.2 mM
    conc = cw.round1_levels(top)
    rec = cw.recommend(conc, noisy(step(conc, 7.2), rng), "down", top)
    assert rec["decision"] == "near_top"
    assert min(rec["levels"]) == pytest.approx(top / 10) and max(rec["levels"]) == pytest.approx(top)
    assert any("more concentrated stock" in w for w in rec["warnings"])


def test_unfinished_change_at_the_top_is_warned():
    rng = np.random.default_rng(6)
    conc = cw.round1_levels(TOP)
    rec = cw.recommend(conc, noisy(step(conc, 8.0, width_fold=100), rng), "down", TOP)
    assert rec["decision"] == "found"
    assert any("near top" in w for w in rec["warnings"])


def test_false_alarms_on_flat_data_are_rare():
    """Flat round-1 plates (CMC outside the range) rarely trigger found or near_top."""
    rng = np.random.default_rng(7)
    conc = cw.round1_levels(TOP)
    calls = [cw.recommend(conc, noisy(np.full(12, 1000.0), rng, cv=0.02, odd=0.07), "up", TOP)["decision"]
             for _ in range(300)]
    assert calls.count("found") / 300 < 0.02
    assert calls.count("near_top") / 300 < 0.05


# ---------------------------------------------------------------- after the run

def test_fit_check_flags_a_two_step_curve_but_not_a_clean_one():
    rng = np.random.default_rng(8)
    conc = np.repeat(np.geomspace(0.01, 40, 13), 2)
    clean = noisy(step(conc, 0.5, width_fold=3, lo=100, hi=1000), rng)
    two = noisy(step(conc, 0.05, lo=100, hi=550) + step(conc, 5.0, lo=0, hi=450), rng)
    assert cw.fit_check(conc, clean)["poor_fit"] is False
    assert cw.fit_check(conc, two)["poor_fit"] is True


def test_describe_flat_tells_above_from_below_range():
    rng = np.random.default_rng(9)
    conc = np.geomspace(0.001, 1, 12)
    zero = noisy(np.full(2, 100.0), rng)
    assert cw.describe_flat(conc, noisy(np.full(12, 100.0), rng), zero, "up") == "above_range"
    assert cw.describe_flat(conc, noisy(np.full(12, 900.0), rng), zero, "up") == "below_range"
    assert cw.describe_flat(conc, noisy(np.full(12, 1.0), rng), noisy(np.full(2, 1.25), rng), "down") == "below_range"
