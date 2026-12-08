import math
import unittest

import numpy as np

from scripts.run_cost_sensitive_week5 import (
    cost_savings_ratio,
    expected_cost,
    make_threshold_grid,
    select_cost_optimal_threshold,
    select_youden_threshold,
    sweep_thresholds,
)


class CostSensitiveWeek5Test(unittest.TestCase):
    def test_expected_cost_matches_known_confusion_case(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.8, 0.2, 0.7, 0.1])

        # threshold=0.5 -> one false positive among negatives and one false negative among positives.
        # pi1=0.5, FNR=0.5, C_FN=5; pi0=0.5, FPR=0.5, C_FP=1.
        ec = expected_cost(y_true, y_score, threshold=0.5, cost_fn=5.0, cost_fp=1.0)

        self.assertAlmostEqual(ec, 1.5)

    def test_threshold_grid_includes_required_cutoffs(self) -> None:
        grid = make_threshold_grid(0.03)

        self.assertIn(0.0, grid)
        self.assertIn(0.5, grid)
        self.assertIn(1.0, grid)

    def test_cost_optimal_threshold_chooses_lowest_ec(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.2, 0.6, 0.4, 0.8])
        sweep = sweep_thresholds(y_true, y_score, cost_fn=5.0, cost_fp=1.0, threshold_step=0.5)

        threshold = select_cost_optimal_threshold(sweep)

        self.assertAlmostEqual(threshold, 0.0)

    def test_youden_threshold_matches_max_tpr_minus_fpr(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.4, 0.35, 0.8])

        threshold = select_youden_threshold(y_true, y_score)

        self.assertAlmostEqual(threshold, 0.8)

    def test_savings_ratio_handles_zero_baseline(self) -> None:
        self.assertEqual(cost_savings_ratio(0.0, 0.0), 0.0)
        self.assertTrue(math.isnan(cost_savings_ratio(0.0, 1.0)))


if __name__ == "__main__":
    unittest.main()
