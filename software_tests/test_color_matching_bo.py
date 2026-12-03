"""color_matching_bo: compositions, limits, stop rules, target choice, analysis and the
optimizer on made-up data. No hardware and no full simulation."""
import copy
from math import comb
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from recommenders import color_matching_bo_recommender as rec
from workflows import color_matching_bo as wf


FIXED_TARGETS = [
    {"red": 30, "yellow": 40, "blue": 0},
    {"red": 0, "yellow": 35, "blue": 15},
    {"red": 25, "yellow": 0, "blue": 20},
    {"red": 20, "yellow": 25, "blue": 10},
]


@pytest.fixture
def c():
    settings = copy.deepcopy({k: getattr(wf, k) for k in wf._CONFIG_KEYS})
    settings["TARGET_COMPOSITIONS"] = copy.deepcopy(FIXED_TARGETS)  # most tests need known targets
    return settings


def _measured(c, noise=0.0, seed=1):
    """Round-0 wells with made-up reads, analyzed."""
    wells = wf.first_round_wells(c)
    c = {**c, "SIM_NOISE_AU": noise}
    reads = wf.simulate_reads(c, wells, np.random.default_rng(seed))
    return wf.analyze(wf.merge_reads(wells, reads, wf.wavelengths(c)), c)


# ---------------------------------------------------------------- grid and compositions

def test_grid_is_multiples_of_step_within_well():
    grid = rec.composition_grid(3, 5, 250)
    assert len(grid) == comb(50 + 3, 3)
    assert np.allclose(grid % 5, 0)
    assert grid.sum(axis=1).max() == 250 and grid.min() == 0
    assert len({tuple(r) for r in grid}) == len(grid)


def test_grid_with_non_integer_step():
    grid = rec.composition_grid(2, 2.5, 10)
    assert len(grid) == comb(4 + 2, 2)
    assert np.allclose(grid / 2.5, np.round(grid / 2.5))


def test_initial_design_space_filling_on_grid(c):
    init = wf.initial_compositions(c)
    assert init.shape == (c["INITIAL_WELLS"], 3)
    assert (init.sum(axis=1) > 0).all()  # no all-water well: the blanks cover it
    assert (init.sum(axis=1) <= c["WELL_VOLUME_UL"]).all()
    assert np.allclose(init % c["DISPENSE_STEP_UL"], 0)
    assert len({tuple(r) for r in init}) == len(init)
    assert np.array_equal(init, wf.initial_compositions(c))  # deterministic


def test_first_round_layout_and_water_fill(c):
    wells = wf.first_round_wells(c)
    assert wells["type"].value_counts().to_dict() == {"target": 4, "blank": 2, "sample": 8}
    assert wells.loc[wells.type == "target", "well"].tolist() == c["TARGET_WELLS"]
    assert wells.loc[wells.type == "target", "target"].tolist() == ["T1", "T2", "T3", "T4"]
    total = wells[["red_ul", "yellow_ul", "blue_ul", "water_ul"]].sum(axis=1)
    assert np.allclose(total, c["WELL_VOLUME_UL"])
    assert (wells.loc[wells.type == "blank", "water_ul"] == c["WELL_VOLUME_UL"]).all()
    reserved = {wf.well_index(w) for w in c["TARGET_WELLS"] + c["BLANK_WELLS"]}
    samples = wells.loc[wells.type == "sample", "well_index"].tolist()
    assert not reserved & set(samples)
    assert samples == wf.sample_well_order(c)[:8]
    assert len(wf.sample_well_order(c)) == 96 - 6


def test_dispense_table_in_ml_water_first(c):
    wells = wf.first_round_wells(c)
    table = wf.dispense_table(c, wells)
    assert table.columns[0] == "water"
    t1 = table.loc[wf.well_index("A1")]
    assert t1["red_dye"] == pytest.approx(0.030) and t1["yellow_dye"] == pytest.approx(0.040)
    assert t1["water"] == pytest.approx(0.180)
    assert (table.sum(axis=1) <= c["WELL_VOLUME_UL"] / 1000 + 1e-12).all()


def test_hand_loaded_targets_are_not_dispensed_and_unknown(c):
    c["MAKE_TARGETS"] = False
    wells = wf.first_round_wells(c)
    assert wells.loc[wells.type == "target", "red_ul"].isna().all()
    table = wf.dispense_table(c, wells)
    assert not {wf.well_index(w) for w in c["TARGET_WELLS"]} & set(table.index)


def test_well_labels_round_trip():
    assert [wf.well_label(i) for i in (0, 11, 12, 95)] == ["A1", "A12", "B1", "H12"]
    assert all(wf.well_index(wf.well_label(i)) == i for i in range(96))
    assert wf.well_index("a01") == 0
    for bad in ("I1", "A13", "A0", "1A"):
        with pytest.raises(ValueError):
            wf.well_index(bad)


# ---------------------------------------------------------------- setup check (limits)

def test_default_settings_pass(c):
    wf.validate_settings(c)
    wf.validate_simulation_settings(c)
    assert wf.wavelengths(c) == [504, 427, 630]


@pytest.mark.parametrize("change, message", [
    ({"INITIAL_WELLS": 91}, "> 96 wells"),
    ({"N_TARGETS": 3}, "N_TARGETS is 3"),
    ({"BLANK_WELLS": ["E1", "F1", "G1"]}, "1 or 2 wells"),
    ({"BLANK_WELLS": ["A1"]}, "all be different"),
    ({"TARGET_COMPOSITIONS": [{"red": 32, "yellow": 40, "blue": 0}] + FIXED_TARGETS[1:]},
     "not a multiple of 5"),
    ({"TARGET_COMPOSITIONS": [{"red": 200, "yellow": 40, "blue": 15}] + FIXED_TARGETS[1:]},
     "> well volume"),
    ({"TARGET_COMPOSITIONS": [{"red": 30, "yellow": 40}] + FIXED_TARGETS[1:]}, "no volume for blue"),
    ({"TARGET_COMPOSITIONS": FIXED_TARGETS[:2]}, "one TARGET_COMPOSITIONS entry per target"),
    ({"REREAD_TARGETS": "sometimes"}, "REREAD_TARGETS"),
    ({"DISPENSE_STEP_UL": 0}, "DISPENSE_STEP_UL"),
    ({"BATCH_SIZE": 0}, "BATCH_SIZE"),
    ({"IMAGE_TOP_N": 0}, "IMAGE_TOP_N"),
    ({"IMAGE_PROTOCOL_FILE": ""}, "IMAGE_PROTOCOL_FILE"),
    ({"TARGET_COMPOSITIONS": "random", "MAKE_TARGETS": False}, "needs MAKE_TARGETS true"),
    ({"TARGET_COMPOSITIONS": "random", "RANDOM_TARGET_TOTAL_UL": [80, 40]}, "RANDOM_TARGET_TOTAL_UL"),
    ({"TARGET_COMPOSITIONS": "random", "RANDOM_TARGET_TOTAL_UL": [41, 44]}, "no multiple"),
    ({"TARGET_COMPOSITIONS": "random", "RANDOM_TARGET_SEED": 1.5}, "RANDOM_TARGET_SEED"),
])
def test_setup_check_rejects(c, change, message):
    c.update(copy.deepcopy(change))
    with pytest.raises(ValueError, match=message):
        wf.validate_settings(c)


def test_hand_loaded_targets_skip_composition_check(c):
    c.update(MAKE_TARGETS=False, TARGET_COMPOSITIONS=[])
    wf.validate_settings(c)
    with pytest.raises(ValueError, match="hand-loaded"):
        wf.validate_simulation_settings(c)


def test_simulation_table_must_cover_every_wavelength(c):
    c["WAVELENGTHS_NM"] = [504, 700]
    with pytest.raises(ValueError, match="700"):
        wf.validate_simulation_settings(c)


def test_fixed_wells_at_plate_limit_pass(c):
    c["INITIAL_WELLS"] = 90  # 4 targets + 2 blanks + 90 = 96
    wf.validate_settings(c)


# ---------------------------------------------------------------- analysis on made-up data

def test_blank_subtraction_and_zero_distance_for_exact_recipe(c):
    wells = wf.first_round_wells(c)
    exact = pd.DataFrame(wf._rows(c, [50], "sample", [c["TARGET_COMPOSITIONS"][0]], 1, aimed_at="T1"))
    wells = pd.concat([wells, exact], ignore_index=True)
    reads = wf.simulate_reads({**c, "SIM_NOISE_AU": 0.0}, wells, np.random.default_rng(0))
    out = wf.analyze(wf.merge_reads(wells, reads, wf.wavelengths(c)), c)
    t1 = out[out.target == "T1"].iloc[0]
    assert t1["abs_504"] == pytest.approx(30 * 0.010 + 40 * 0.003)  # Beer-Lambert, baseline removed
    assert out.loc[out.type == "blank", "abs_427"].abs().max() < 1e-12
    row = out[out.well == wf.well_label(50)].iloc[0]
    assert row["distance"] == pytest.approx(0.0, abs=1e-12)
    assert row["dist_T1"] == pytest.approx(0.0, abs=1e-12)
    assert row["dist_T2"] > 0.1
    assert out.loc[out.type != "sample", "dist_T1"].isna().all()
    assert np.isnan(out.loc[out.type == "sample", "distance"].iloc[0])  # initial wells aim at no target


def test_distance_is_euclidean(c):
    out = _measured(c)
    s = out[out.type == "sample"].iloc[0]
    t = out[out.target == "T2"].iloc[0]
    cols = ["abs_504", "abs_427", "abs_630"]
    assert s["dist_T2"] == pytest.approx(np.sqrt(((s[cols] - t[cols]) ** 2).sum()))


def test_simulated_reads_need_compositions(c):
    c["MAKE_TARGETS"] = False
    wells = wf.first_round_wells(c)
    with pytest.raises(ValueError, match="composition"):
        wf.simulate_reads(c, wells, np.random.default_rng(0))


def test_simulation_table_with_string_keys(c):
    # The scheduler passes config through JSON, which turns wavelength keys into strings.
    c["SIM_ABS_PER_UL"] = {d: {str(k): v for k, v in t.items()} for d, t in c["SIM_ABS_PER_UL"].items()}
    wf.validate_simulation_settings(c)
    assert _measured(c)["abs_630"].notna().all()


def test_parse_reader_data_matches_wavelength_columns():
    raw = pd.DataFrame({("rep1_Color_96", "Read 1:504"): [0.5, 0.1], ("rep1_Color_96", "Read 1:427"): [0.2, 0.3],
                        ("rep1_Color_96", "630"): [0.05, 0.9]}, index=["A01", "B1"])
    out = wf.parse_reader_data(raw, [504, 427, 630])
    assert out.index.tolist() == ["A1", "B1"]
    assert out.loc["B1", "abs_630_raw"] == 0.9 and out.loc["A1", "abs_504_raw"] == 0.5


def test_parse_reader_data_fails_loudly():
    raw = pd.DataFrame({("rep1_p", "504"): [0.5]}, index=["A1"])
    with pytest.raises(ValueError, match="630"):
        wf.parse_reader_data(raw, [504, 630])
    with pytest.raises(ValueError, match="No reader data"):
        wf.parse_reader_data(None, [504])


def test_live_run_without_reader_data_fails(c, tmp_path):
    lash_e = SimpleNamespace(simulate=False, measure_wellplate=lambda *a, **k: None,
                             logger=SimpleNamespace(info=lambda *a: None))
    with pytest.raises(RuntimeError, match="No reader data"):
        wf.read_wells(lash_e, c, wf.first_round_wells(c), tmp_path, "round0", np.random.default_rng(0))


def test_simulation_without_reader_data_makes_up_reads(c, tmp_path):
    lash_e = SimpleNamespace(simulate=True, measure_wellplate=lambda *a, **k: None,
                             logger=SimpleNamespace(info=lambda *a: None))
    wells = wf.first_round_wells(c)
    reads = wf.read_wells(lash_e, c, wells, tmp_path, "round0", np.random.default_rng(0))
    assert set(reads.index) == set(wells.well)


def test_missing_blank_reads_fail(c):
    wells = _measured(c)
    wells.loc[wells.type == "blank", "abs_504_raw"] = np.nan
    with pytest.raises(ValueError, match="Blank"):
        wf.analyze(wells, c)


# ---------------------------------------------------------------- stop rules and target choice

def _status(best, aimed, c):
    return pd.DataFrame({"target": ["T1", "T2", "T3", "T4"], "best_distance_au": best, "wells_aimed": aimed,
                         "matched": [b < c["MATCH_THRESHOLD_AU"] for b in best],
                         "done": [b < c["MATCH_THRESHOLD_AU"] or a >= c["MAX_SEARCH_WELLS"]
                                  for b, a in zip(best, aimed)]})


def test_target_status_matched_and_given_up(c):
    wells = _measured(c)
    c["MAX_SEARCH_WELLS"] = 8
    wells.loc[wells.type == "sample", "aimed_at"] = "T2"  # all 8 initial wells count as aimed at T2
    status = wf.target_status(wells, c).set_index("target")
    assert status.loc["T2", "wells_aimed"] == 8 and status.loc["T2", "done"]
    assert not status.loc["T1", "matched"] and not status.loc["T1", "done"]
    c["MATCH_THRESHOLD_AU"] = 10.0
    assert wf.target_status(wells, c)["matched"].all()


def test_pick_worst_unfinished_target(c):
    status = _status([0.30, 0.90, 0.02, 0.50], [4, 4, 4, 4], c)
    assert wf.pick_target(status) == "T2"
    status = _status([0.30, 0.90, 0.02, 0.50], [4, 22, 4, 4], c)  # T2 given up
    assert wf.pick_target(status) == "T4"


def test_pick_ties_round_robin(c):
    status = _status([0.4, 0.4, 0.4, 0.01], [0, 0, 0, 0], c)
    assert wf.pick_target(status, None) == "T1"
    assert wf.pick_target(status, "T1") == "T2"
    assert wf.pick_target(status, "T3") == "T1"
    assert wf.pick_target(status, "T4") == "T1"


def test_all_done_means_no_target(c):
    status = _status([0.01, 0.02, 0.9, 0.9], [1, 1, 22, 30], c)
    assert wf.pick_target(status) is None
    assert wf.stop_reason(status, 10) == "all targets done"


def test_stop_when_plate_full(c):
    status = _status([0.3, 0.3, 0.3, 0.3], [0, 0, 0, 0], c)
    assert wf.stop_reason(status, 0) == "plate full"
    assert wf.stop_reason(status, 3) is None


def test_batch_cut_to_free_wells_and_target_budget(c):
    status = _status([0.3, 0.3, 0.3, 0.3], [0, 20, 0, 0], c)
    assert wf.batch_size_for(c, status, "T1", 50) == 4
    assert wf.batch_size_for(c, status, "T1", 3) == 3
    assert wf.batch_size_for(c, status, "T2", 50) == 2  # 22 - 20 aimed


def test_campaign_never_exceeds_plate(c):
    """Loop the stop rules with a fake optimizer: never more than 96 wells, every target respected."""
    c["MATCH_THRESHOLD_AU"] = 1e-9  # never matched
    c["MAX_SEARCH_WELLS"] = 40
    free = wf.sample_well_order(c)[c["INITIAL_WELLS"]:]
    aimed = {t: 0 for t in wf.target_names(c)}
    last, used = None, 6 + c["INITIAL_WELLS"]
    while True:
        status = _status([0.5] * 4, list(aimed.values()), c)
        if wf.stop_reason(status, len(free)):
            break
        last = wf.pick_target(status, last)
        n = wf.batch_size_for(c, status, last, len(free))
        assert n >= 1
        free, used, aimed[last] = free[n:], used + n, aimed[last] + n
    assert used == 96 and not free
    assert all(a <= c["MAX_SEARCH_WELLS"] for a in aimed.values())


# ---------------------------------------------------------------- optimizer on made-up data

def test_shared_model_finds_target_recipe(c):
    eps = np.array([[0.010, 0.002, 0.0002], [0.003, 0.010, 0.0], [0.001, 0.0005, 0.012]])  # dye x wl
    x = np.vstack([np.zeros(3), rec.initial_design(8, 3, 5, 250)])
    y = x @ eps
    target = np.array([30, 40, 0]) @ eps
    for _ in range(4):
        picks, predicted, _ = rec.propose_batch(x, y, target, 4, 5, 250, beta=1.0)
        assert picks.shape == (4, 3) and (picks.sum(axis=1) <= 250).all()
        assert np.allclose(picks % 5, 0)
        assert not {tuple(p) for p in picks} & {tuple(r) for r in x}  # never re-proposes a measured well
        assert len({tuple(p) for p in picks}) == 4
        x, y = np.vstack([x, picks]), np.vstack([y, picks @ eps])
    assert np.linalg.norm(y - target, axis=1).min() < 0.05


def test_model_rejects_missing_absorbance():
    with pytest.raises(ValueError, match="non-finite"):
        rec.SharedAbsorbanceModel(250).fit([[0, 0], [10, 0]], [[0.0], [np.nan]])


def test_plot_written(tmp_path, c):
    history = [{"sample_wells": 8, "T1": 0.9, "T2": 0.5}, {"sample_wells": 12, "T1": 0.04, "T2": 0.0}]
    path = wf.plot_history(history, c["MATCH_THRESHOLD_AU"], tmp_path / "p.png")
    assert path.stat().st_size > 1000


# ---------------------------------------------------------------- random targets

def test_random_targets_on_grid_in_range_and_different(c):
    c["TARGET_COMPOSITIONS"] = "random"
    wf.validate_settings(c)
    made = wf.with_targets(c, np.random.default_rng(3))["TARGET_COMPOSITIONS"]
    assert len(made) == c["N_TARGETS"]
    assert len({tuple(sorted(m.items())) for m in made}) == len(made)
    for comp in made:
        assert set(comp) == set(wf.dye_names(c))
        assert all(v % c["DISPENSE_STEP_UL"] == 0 and v >= 0 for v in comp.values())
        assert 40 <= sum(comp.values()) <= 80
    assert c["TARGET_COMPOSITIONS"] == "random"  # the settings dict itself is not changed


def test_random_targets_repeat_with_seed_and_fixed_targets_pass_through(c):
    fixed = wf.with_targets(c, np.random.default_rng(0))
    assert fixed is c
    c["TARGET_COMPOSITIONS"] = "random"
    a = wf.with_targets(c, np.random.default_rng(7))["TARGET_COMPOSITIONS"]
    b = wf.with_targets(c, np.random.default_rng(7))["TARGET_COMPOSITIONS"]
    assert a == b


def test_random_targets_impossible_fails_loudly(c):
    c.update(TARGET_COMPOSITIONS="random", RANDOM_TARGET_TOTAL_UL=[5, 5], N_TARGETS=4)
    with pytest.raises(ValueError, match="different random targets"):
        wf.random_target_compositions(c, np.random.default_rng(0))  # only 3 one-step recipes exist


# ---------------------------------------------------------------- final images and camera pick

def _fake_images(wells, cam_by_well):
    t = np.ones((4, 4, 3))
    return {w: {"transmittance": t, "camera_abs": list(v), "exposure": []} for w, v in cam_by_well.items()}


def test_candidates_and_wells_to_image(c):
    wells = _measured(c, noise=0.0)
    c["IMAGE_TOP_N"] = 2
    cand = wf.image_candidates(wells, c)
    assert set(cand) == {"T1", "T2", "T3", "T4"} and all(len(v) == 2 for v in cand.values())
    for t, ws in cand.items():
        d = wells.set_index("well").loc[ws, f"dist_{t}"].tolist()
        assert d == sorted(d)
    indices = wf.wells_to_image(wells, cand)
    labels = {wf.well_label(i) for i in indices}
    assert set(c["TARGET_WELLS"]) | set(c["BLANK_WELLS"]) <= labels
    assert indices == sorted(set(indices))


def test_camera_picks_smallest_camera_distance(c):
    wells = _measured(c, noise=0.0)
    cand = wf.image_candidates(wells, {**c, "IMAGE_TOP_N": 2})
    first, second = cand["T1"]
    cams = {w: (0.5, 0.5, 0.5) for w in wells["well"]}
    cams["A1"] = (0.1, 0.2, 0.3)          # T1 target
    cams[first] = (0.2, 0.2, 0.3)         # absorbance best, camera 0.1 away
    cams[second] = (0.1, 0.21, 0.3)       # camera 0.01 away -> camera pick
    wells = wf.add_camera_results(wells, _fake_images(wells, cams), c)
    status = wf.target_status(wells, c)
    summary = wf.final_summary(status, wells, c, cand, "camera").set_index("target")
    assert summary.at["T1", "absorbance_best_well"] == first
    assert summary.at["T1", "picked_well"] == second
    assert summary.at["T1", "picked_camera_distance_au"] == pytest.approx(0.01)
    assert summary.at["T1", "pick_method"] == "camera"
    assert summary.at["T1", "target_recipe"].startswith("red 30, yellow 40, blue 0")


def test_without_images_absorbance_best_is_the_pick(c):
    wells = _measured(c, noise=0.0)
    summary = wf.final_summary(wf.target_status(wells, c), wells, c, None, "absorbance (simulation: no images)")
    assert (summary["picked_well"] == summary["absorbance_best_well"]).all()
    assert summary["picked_camera_distance_au"].isna().all()


def test_target_without_camera_reading_fails_loudly(c):
    wells = _measured(c, noise=0.0)
    with pytest.raises(ValueError, match="no camera reading"):
        wf.add_camera_results(wells, {}, c)


def test_simulation_imaging_keeps_absorbance_pick(c, tmp_path):
    calls = []
    lash_e = SimpleNamespace(simulate=True, image_wellplate=lambda *a, **k: calls.append(a) or None,
                             logger=SimpleNamespace(info=lambda *a: None, error=lambda *a: None, warning=lambda *a: None))
    wells = _measured(c, noise=0.0)
    out, cand, method, images = wf.image_and_pick(lash_e, c, wells, tmp_path)
    assert calls and cand is None and images is None and method.startswith("absorbance (simulation")


def test_missing_images_fall_back_to_absorbance(c, tmp_path):
    def no_images(*a, **k):
        raise FileNotFoundError("No new image folder")
    lash_e = SimpleNamespace(simulate=False, image_wellplate=no_images,
                             logger=SimpleNamespace(info=lambda *a: None, error=lambda *a: None, warning=lambda *a: None))
    out, cand, method, images = wf.image_and_pick(lash_e, c, _measured(c, noise=0.0), tmp_path)
    assert cand is None and method.startswith("absorbance (imaging failed")


def test_reader_error_during_imaging_is_not_caught(c, tmp_path):
    def reader_error(*a, **k):
        raise RuntimeError("Plate read error encountered")
    lash_e = SimpleNamespace(simulate=False, image_wellplate=reader_error,
                             logger=SimpleNamespace(info=lambda *a: None, error=lambda *a: None, warning=lambda *a: None))
    with pytest.raises(RuntimeError):
        wf.image_and_pick(lash_e, c, _measured(c, noise=0.0), tmp_path)


def test_image_figure_written(c, tmp_path):
    wells = _measured(c, noise=0.0)
    cand = wf.image_candidates(wells, {**c, "IMAGE_TOP_N": 2})
    cams = {w: (0.1, 0.1, 0.1) for w in wells["well"]}
    images = _fake_images(wells, cams)
    wells = wf.add_camera_results(wells, images, c)
    summary = wf.final_summary(wf.target_status(wells, c), wells, c, cand, "camera")
    path = wf.image_figure(summary, wells, images, c, tmp_path / "fig.png")
    assert path.stat().st_size > 1000
