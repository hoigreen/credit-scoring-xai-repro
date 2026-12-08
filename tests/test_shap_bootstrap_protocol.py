"""Regression tests for the scientific controls, pairing, and cache boundary."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from scripts import run_german_credit as german
from scripts import run_shap_bootstrap_b_sweep as home
from scripts.shap_bootstrap_protocol import BootstrapPlan, ensure_manifest, mean_abs_shap


class BootstrapProtocolTest(unittest.TestCase):
    def test_sampling_streams_are_independent_and_prefixes_reproducible(self) -> None:
        plan = BootstrapPlan(80, 30, 42, 12, 20)
        altered_sizes = BootstrapPlan(80, 30, 42, 25, 10)
        for iteration in range(1, 6):
            np.testing.assert_array_equal(plan.bootstrap_indices(iteration), altered_sizes.bootstrap_indices(iteration))
            np.testing.assert_array_equal(plan.bootstrap_indices(iteration), BootstrapPlan(80, 30).bootstrap_indices(iteration))
        self.assertFalse(np.array_equal(plan.bootstrap_indices(1), plan.bootstrap_indices(2)))
        self.assertEqual(len(set(plan.background_indices())), 12)
        self.assertEqual(len(set(plan.evaluation_indices())), 20)
        self.assertTrue(np.all(plan.bootstrap_indices(1) < 80))

    def test_cache_rejects_legacy_data_and_changed_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = {"protocol": "v1", "data_hash": "a", "background": [1, 2]}
            ensure_manifest(root / "new", manifest)
            ensure_manifest(root / "new", manifest)
            for key, value in [("protocol", "v2"), ("data_hash", "b"), ("background", [3, 4])]:
                with self.assertRaisesRegex(ValueError, "changed"):
                    ensure_manifest(root / "new", {**manifest, key: value})
            (root / "legacy").mkdir()
            (root / "legacy" / "LR_iter001_mean_abs.csv").write_text("old cache")
            with self.assertRaisesRegex(ValueError, "no protocol manifest"):
                ensure_manifest(root / "legacy", manifest)

    def test_linear_shap_uses_the_exact_background_including_over_100_rows(self) -> None:
        rng = np.random.default_rng(10)
        train = rng.normal(size=(160, 12))
        labels = (train[:, 0] + train[:, 1] > 0).astype(int)
        clf = LogisticRegression().fit(train, labels)
        evaluation = rng.normal(size=(20, 12))
        actual = mean_abs_shap(clf, "LR", train, evaluation)
        expected = np.abs((evaluation - train.mean(axis=0)) * clf.coef_[0]).mean(axis=0)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

    def test_german_freezes_preprocessing_background_seed_and_pairs_models(self) -> None:
        rng = np.random.default_rng(11)
        train = pd.DataFrame(rng.normal(size=(80, 12)), columns=[f"x{i}" for i in range(12)])
        evaluation = pd.DataFrame(rng.normal(size=(25, 12)), columns=train.columns)
        labels = (train.x0 + train.x1 > 0).astype(int).to_numpy()
        prep = german.build_preprocessor(train.columns.tolist(), [])
        prep.fit(train)
        captured = []
        original_shap = german.shap_mean_abs

        def record(pipe, background, explained, name, n_features):
            captured.append((background.index.tolist(), explained.index.tolist(), pipe['clf'].random_state))
            return original_shap(pipe, background, explained, name, n_features)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(prep, "fit", side_effect=AssertionError("Preprocessor refitted")), \
                 patch.object(prep, "fit_transform", side_effect=AssertionError("Preprocessor refitted")), \
                 patch.object(german, "shap_mean_abs", side_effect=record):
                for name, clf in [("LR", LogisticRegression(random_state=99)),
                                  ("RF", RandomForestClassifier(n_estimators=8, max_depth=3, random_state=99))]:
                    result = german.run_shap_bootstrap(
                        name, Pipeline([('prep', prep), ('clf', clf)]), train, labels,
                        evaluation, np.zeros(25), 12, 3, 42, bg_n=15, eval_n=20, audit_dir=root,
                    )
                    self.assertEqual(result['n_bootstrap_completed'], 3)
                    self.assertEqual(result['n_pairs'], 3)
            self.assertTrue(all(item == captured[0] for item in captured))
            self.assertEqual(captured[0][2], 42)
            lr = json.loads((root / 'LR_sampling.json').read_text())
            rf = json.loads((root / 'RF_sampling.json').read_text())
            self.assertEqual(lr, rf)
            self.assertNotEqual(lr['iterations'][0]['bootstrap_indices'], lr['iterations'][1]['bootstrap_indices'])
            # Independently recompute Spearman from saved mean-|SHAP| values,
            # including zero-importance ties in the small random forests.
            from itertools import combinations
            values = [pd.read_csv(root / f'RF_iter{b:03d}_mean_abs.csv').mean_abs_shap.to_numpy() for b in range(1, 4)]
            expected = np.mean([spearmanr(a, b).statistic for a, b in combinations(values, 2)])
            self.assertAlmostEqual(result['spearman_mean'], expected)

    def test_home_iteration_reuses_cache_without_refitting(self) -> None:
        rng = np.random.default_rng(7)
        train = rng.normal(size=(80, 12))
        labels = (train[:, 0] > 0).astype(int)
        plan = BootstrapPlan(80, 20, 42, 15, 10)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'iteration.csv'
            kwargs = dict(name='LR', strategy='class_weight', X_train_full_arr=train,
                          y_train_full=labels, X_test_sub_arr=train[:10],
                          feature_names=[f'x{i}' for i in range(12)],
                          X_background_arr=train[plan.background_indices()],
                          bootstrap_idx=plan.bootstrap_indices(1), estimator_seed=42, out_path=path)
            expected, cached = home._run_one_iteration(**kwargs)
            self.assertFalse(cached)
            with patch.object(home, '_fit_classifier_on_bootstrap', side_effect=AssertionError('Unexpected refit')):
                actual, cached = home._run_one_iteration(**kwargs)
            self.assertTrue(cached)
            np.testing.assert_allclose(actual, expected, atol=1e-15)

    def test_convergence_is_not_inferred_from_last_b_or_one_small_step(self) -> None:
        self.assertIsNone(home._optimal_B({50: 0.8}, 0.01)[0])
        self.assertIsNone(home._optimal_B({30: 0.8, 50: 0.801, 100: 0.9}, 0.01)[0])
        self.assertEqual(home._optimal_B({30: 0.7, 50: 0.8, 100: 0.805}, 0.01)[0], 50)

    def test_make_model_does_not_mutate_frozen_parameters(self) -> None:
        params = {'n_estimators': 164, 'max_depth': 16, 'min_samples_leaf': 7}
        before = params.copy()
        german.make_model('RF', 42, params)
        self.assertEqual(params, before)

    def test_rf_float32_cutpoint_rounding_preserves_exact_single_feature_shap(self) -> None:
        # Two adjacent native float32 inputs whose midpoint rounds UP to the
        # larger input. Nearest rounding in SHAP's C routine changes its branch.
        low = np.nextafter(np.float32(1000), np.float32(np.inf))
        high = np.nextafter(low, np.float32(np.inf))
        train = np.array([[low, 0], [low, 0], [high, 0], [high, 0]], dtype=np.float64)
        model = RandomForestClassifier(n_estimators=1, bootstrap=False, max_depth=1,
                                       max_features=None, random_state=42).fit(train, [0, 0, 1, 1])
        thresholds_before = model.estimators_[0].tree_.threshold.copy()
        predictions_before = model.predict_proba(train)
        actual = mean_abs_shap(model, 'RF', train, train)
        # There is only one influential feature. Exact Shapley attribution is
        # prediction - background mean = +/- 0.5 for it, and zero for feature 2.
        np.testing.assert_allclose(actual, [0.5, 0], atol=1e-8)
        np.testing.assert_array_equal(model.estimators_[0].tree_.threshold, thresholds_before)
        np.testing.assert_array_equal(model.predict_proba(train), predictions_before)

    def test_lightgbm_close_cutpoints_match_exact_two_feature_shapley_values(self) -> None:
        background = np.array([[1.00000001, 0], [1.00000001, 1],
                               [1.00000003, 0], [1.00000003, 1]])
        train = np.tile(background, (10, 1))
        model = LGBMClassifier(n_estimators=3, num_leaves=4, min_child_samples=1,
                               min_data_in_bin=1, verbosity=-1, n_jobs=1,
                               random_state=42).fit(train, np.tile([0, 0, 0, 1], 10))
        before = model.booster_.model_to_string()
        predict = lambda x: model.booster_.predict(x, raw_score=True)
        empty = predict(background).mean()
        exact = []
        for row in background:
            only_first = background.copy()
            only_first[:, 0] = row[0]
            only_second = background.copy()
            only_second[:, 1] = row[1]
            first, second = predict(only_first).mean(), predict(only_second).mean()
            full = predict(row.reshape(1, -1))[0]
            exact.append([0.5 * (first - empty + full - second),
                          0.5 * (second - empty + full - first)])
        actual = mean_abs_shap(model, 'LightGBM', background, background)
        np.testing.assert_allclose(actual, np.abs(exact).mean(axis=0), atol=1e-7)
        self.assertEqual(model.booster_.model_to_string(), before)


if __name__ == '__main__':
    unittest.main()
