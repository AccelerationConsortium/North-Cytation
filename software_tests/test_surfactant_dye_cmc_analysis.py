import unittest

import numpy as np
import pandas as pd

from analysis.surfactant_dye_cmc_analysis import (binding_model, block_roles, boltzmann, cmc_by_time, dye_matrix,
                                                  fit_cmc, fit_sigmoid, stock_check)


class SurfactantDyeCmcAnalysisTests(unittest.TestCase):
    def test_block_roles_from_contents_not_names(self):
        rows = []
        def add(block, matrix, surfactant, dyes):
            rows.extend(dict(block=block, matrix=matrix, surfactant_mM=s, dye_uM=d) for s in surfactant for d in dyes)
        add("stock_check", "solvent", [0.0], [0.0, 1.0, 4.0])
        add("round1", "water", [0.0, 1, 2, 4, 8, 16], [0.5])
        add("round2", "water", [0.0, 5, 6, 7, 8, 9, 10], [0.5])
        add("dye_matrix", "water", [0.0, 8.0], [0.0, 1.0, 4.0])
        add("blank", "water", [0.0, 30.0], [0.0])
        self.assertEqual(block_roles(pd.DataFrame(rows)),
                         {"stock_check": "stock_check", "round1": "cmc", "round2": "cmc",
                          "dye_matrix": "dye_matrix", "blank": "blank"})

    def test_cmc_fit_without_guess_starts_from_sigmoid(self):
        s = np.repeat([0, 2, 5, 7, 7.6, 8, 8.4, 8.8, 9.5, 10, 11, 16, 22, 32], 3).astype(float)
        y = binding_model(s, 150, 2200, 8.0, 1.5, 0.05)
        results = pd.DataFrame(dict(block="round2", timepoint_min=0, surfactant_mM=s, f=y))
        fit = cmc_by_time(results, "f", None, "round2").iloc[0]
        self.assertEqual(fit.block, "round2")
        self.assertAlmostEqual(fit.cmc_mM, 8.0, delta=0.2)

    def test_fit_recovers_cmc_and_k(self):
        s = np.repeat([0, 2, 5, 7, 7.6, 8, 8.4, 8.8, 9.5, 10, 11, 16, 22, 32], 3).astype(float)
        rng = np.random.default_rng(1)
        y = binding_model(s, 150, 2200, 8.0, 1.5, 0.05) * (1 + 0.01 * rng.standard_normal(len(s)))
        fit = fit_cmc(s, y, cmc_guess=8.6)
        self.assertAlmostEqual(fit["cmc_mM"], 8.0, delta=0.2)
        self.assertAlmostEqual(fit["k_per_mM"], 1.5, delta=0.3)

    def test_sigmoid_recovers_midpoint(self):
        s = np.repeat([0, 2, 5, 7, 7.6, 8, 8.4, 8.8, 9.5, 10, 11, 16, 22, 32], 3).astype(float)
        x = np.log10(np.where(s > 0, s, 1.0))
        y = np.where(s > 0, boltzmann(x, 100, 2000, np.log10(8.0), 0.05), 100)
        fit = fit_sigmoid(s, y)
        self.assertAlmostEqual(fit["sigmoid_cmc_mM"], 8.0, delta=0.05)

    def test_dye_matrix_background_and_linearity(self):
        # One blank (0 mM, 0 uM) for every surfactant level; 1 uM comes from the CMC block.
        rows = []
        for s, slope in ((0.0, 10.0), (16.0, 100.0)):
            for d in (0.0, 1.0, 4.0, 12.0, 32.0):
                if s > 0 and d == 0:
                    continue
                signal = 50 + slope * (d if d < 32 else 16)  # top level falls to half the line
                rows.append(dict(block="cmc" if d == 1 else "dye_matrix", matrix="water",
                                 surfactant_mM=s, dye_uM=d, timepoint_min=0, f=signal))
        stats, slopes = dye_matrix(pd.DataFrame(rows), "f")
        self.assertTrue(np.allclose(stats.loc[stats.dye_uM == 0, "signal"], 0))
        self.assertEqual(len(stats[(stats.surfactant_mM == 16.0) & (stats.dye_uM == 1.0)]), 1)
        by_s = slopes.set_index("surfactant_mM")
        self.assertAlmostEqual(by_s.loc[16.0, "slope_per_uM"], 100.0)
        self.assertAlmostEqual(by_s.loc[16.0, "top_vs_line"], 0.5)

    def test_stock_check_gives_real_concentration(self):
        dye = np.array([0, 1, 4, 12, 20, 32], float)
        absorbance = 0.04 + dye * 1e-6 * 50000 * 0.6 * 0.9  # stock is 90% of nominal
        data = pd.DataFrame(dict(block="stock_check", timepoint_min=0, dye_uM=dye, a=absorbance, f=dye * 10))
        summary, wells = stock_check(data, "f", "a", epsilon=50000, path_cm=0.6, nominal_stock_uM=2630)
        self.assertAlmostEqual(summary["actual_over_nominal"], 0.9)
        self.assertAlmostEqual(summary["measured_stock_uM"], 2367.0)
        self.assertTrue(np.allclose(wells.stock_estimate_uM.dropna(), 2367.0))
        self.assertTrue(np.allclose(wells.fluorescence_vs_line.dropna(), 1.0))


if __name__ == "__main__":
    unittest.main()
