import math
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.run_homecredit_4model import (
    delong_roc_test,
    evaluate,
    mcnemar_exact_test,
)


class HomeCreditMetricsTest(unittest.TestCase):
    def test_evaluate_includes_accuracy_and_rates(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.7, 0.8, 0.2])

        metrics = evaluate(y_true, y_score, threshold=0.5)

        self.assertAlmostEqual(metrics.accuracy, 0.5)
        self.assertAlmostEqual(metrics.precision, 0.5)
        self.assertAlmostEqual(metrics.recall, 0.5)
        self.assertAlmostEqual(metrics.specificity, 0.5)
        self.assertAlmostEqual(metrics.predicted_positive_rate, 0.5)

    def test_mcnemar_exact_counts_discordant_pairs(self) -> None:
        y_true = np.array([1, 1, 0, 0, 1, 0])
        preds_a = np.array([1, 0, 0, 1, 1, 0])
        preds_b = np.array([0, 1, 0, 0, 1, 1])

        result = mcnemar_exact_test(y_true, preds_a, preds_b)

        self.assertEqual(result["b_a_correct_b_wrong"], 2)
        self.assertEqual(result["c_a_wrong_b_correct"], 2)
        self.assertEqual(result["discordant_pairs"], 4)
        self.assertAlmostEqual(result["p_value"], 1.0)

    def test_delong_returns_auc_values_and_valid_p_value(self) -> None:
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        scores_a = np.array([0.10, 0.82, 0.35, 0.76, 0.20, 0.64, 0.40, 0.58, 0.55, 0.90])
        scores_b = np.array([0.20, 0.60, 0.55, 0.66, 0.30, 0.44, 0.62, 0.52, 0.50, 0.80])

        result = delong_roc_test(y_true, scores_a, scores_b)

        self.assertAlmostEqual(result["auc_a"], roc_auc_score(y_true, scores_a))
        self.assertAlmostEqual(result["auc_b"], roc_auc_score(y_true, scores_b))
        self.assertFalse(math.isnan(result["p_value"]))
        self.assertGreaterEqual(result["p_value"], 0.0)
        self.assertLessEqual(result["p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
