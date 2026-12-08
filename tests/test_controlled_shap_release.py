"""Checks for the weight-path intersection used by the revised thesis."""
import unittest
import pandas as pd
from scripts.build_controlled_shap_release import path_switch


class WeightPathTest(unittest.TestCase):
    def test_analytic_crossing(self):
        points = pd.DataFrame([
            dict(model='A', norm_auc=1., norm_ec=0., norm_stab=0.),
            dict(model='B', norm_auc=0., norm_ec=1., norm_stab=1.),
        ])
        # W_A=(1-w)/2; W_B=-(1-w)/2+w: equal precisely at w=1/2.
        self.assertAlmostEqual(path_switch(points, 'A', 'B'), 0.5)

    def test_identical_scores_do_not_have_a_unique_crossing(self):
        points = pd.DataFrame([dict(model=m, norm_auc=1., norm_ec=0., norm_stab=1.) for m in ['A','B']])
        with self.assertRaises(ValueError):
            path_switch(points, 'A', 'B')
