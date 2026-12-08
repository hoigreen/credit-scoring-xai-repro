#!/usr/bin/env python3
"""Reference decision rules for expected cost on the Home Credit test split.

Compares, for each of the four models:
  - approve-all and reject-all policies;
  - class-weighted model at t = 0.5;
  - class-weighted model at the analytic prior-shift threshold;
  - unweighted model at the Bayes threshold C_FP / (C_FP + C_FN);
  - class-weighted and unweighted models at t* selected on validation.

Balanced class weighting multiplies the positive-class odds by
w = pi0 / pi1 (training prevalence). The Bayes rule p >= C_FP / (C_FP + C_FN)
therefore maps to s >= c*w / (1 + c*w) with c = C_FP / C_FN on the weighted
score, assuming the weighted score is calibrated for the reweighted prior.

Run from the repository root:
    python -m scripts.compute_threshold_baselines
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.run_cost_sensitive_week5 import (
    expected_cost,
    select_cost_optimal_threshold,
    sweep_thresholds,
)
from scripts.run_homecredit_4model import (
    MODEL_NAMES,
    build_pipeline,
    get_features,
    load_preprocessed,
    split_by_sort_key,
)


def fit_scores(name: str, strategy: str, X_tr, y_tr, X_va, X_te, seed: int):
    """Fit one model and return validation and test scores."""
    pipe = build_pipeline(name, X_tr, seed, strategy)
    pipe["prep"].fit(X_tr)
    if name == "XGBoost" and strategy == "class_weight":
        neg, pos = int((y_tr == 0).sum()), int((y_tr == 1).sum())
        pipe["clf"].set_params(scale_pos_weight=neg / max(pos, 1))
    pipe["clf"].fit(pipe["prep"].transform(X_tr), y_tr)
    score = lambda X: pipe["clf"].predict_proba(pipe["prep"].transform(X))[:, 1]
    return score(X_va), score(X_te)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="outputs/homecredit_preprocessed.csv")
    parser.add_argument("--output-json", default="outputs/threshold_baselines_homecredit.json")
    parser.add_argument("--output-csv", default="outputs/tables/threshold_baselines_homecredit.csv")
    parser.add_argument("--cost-fn", type=float, default=5.0)
    parser.add_argument("--cost-fp", type=float, default=1.0)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfn, cfp = args.cost_fn, args.cost_fp
    df = load_preprocessed(Path(args.input), None, args.seed)
    train, val, test = split_by_sort_key(df)
    X_tr, y_tr = get_features(train)
    X_va, y_va = get_features(val)
    X_te, y_te = get_features(test)
    y_tr, y_va, y_te = y_tr.values, y_va.values, y_te.values

    pi1 = float(y_tr.mean())
    w = (1.0 - pi1) / pi1
    bayes_p = cfp / (cfp + cfn)
    analytic_s = (cfp / cfn) * w / (1.0 + (cfp / cfn) * w)
    n = len(y_te)

    summary = {
        "cost_fn": cfn, "cost_fp": cfp,
        "train_default_rate": pi1, "test_default_rate": float(y_te.mean()),
        "class_weight_odds_factor": w,
        "bayes_threshold": bayes_p,
        "analytic_prior_shift_threshold": analytic_s,
        "approve_all_ec": expected_cost(y_te, np.zeros(n), 0.5, cfn, cfp),
        "reject_all_ec": expected_cost(y_te, np.ones(n), 0.5, cfn, cfp),
        "models": {},
    }
    rows = []
    for name in MODEL_NAMES:
        print(f"Fitting {name} …", flush=True)
        res = {}
        for strategy, tag in [("class_weight", "weighted"), ("none", "unweighted")]:
            s_va, s_te = fit_scores(name, strategy, X_tr, y_tr, X_va, X_te, args.seed)
            t_val = select_cost_optimal_threshold(
                sweep_thresholds(y_va, s_va, cfn, cfp, args.threshold_step))
            res[tag] = {
                "roc_auc": float(roc_auc_score(y_te, s_te)),
                "t_star_validation": t_val,
                "ec_at_0_5": expected_cost(y_te, s_te, 0.5, cfn, cfp),
                "ec_at_t_star": expected_cost(y_te, s_te, t_val, cfn, cfp),
            }
            if tag == "weighted":
                res[tag]["ec_at_analytic_prior_shift"] = expected_cost(y_te, s_te, analytic_s, cfn, cfp)
            else:
                res[tag]["ec_at_bayes_threshold"] = expected_cost(y_te, s_te, bayes_p, cfn, cfp)
        summary["models"][name] = res
        rows.append({
            "model": name,
            "approve_all": summary["approve_all_ec"],
            "reject_all": summary["reject_all_ec"],
            "weighted_t_0_5": res["weighted"]["ec_at_0_5"],
            "unweighted_bayes": res["unweighted"]["ec_at_bayes_threshold"],
            "weighted_analytic_prior_shift": res["weighted"]["ec_at_analytic_prior_shift"],
            "weighted_t_star": res["weighted"]["ec_at_t_star"],
            "unweighted_t_star": res["unweighted"]["ec_at_t_star"],
        })

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(summary, indent=2))
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.output_csv, index=False)
    print(f"Analytic prior-shift threshold: {analytic_s:.4f}; Bayes threshold: {bayes_p:.4f}")
    print(table.round(4).to_string(index=False))
    print(f"Saved to {args.output_json} and {args.output_csv}")


if __name__ == "__main__":
    main()
