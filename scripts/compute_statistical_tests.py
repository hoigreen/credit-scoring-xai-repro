#!/usr/bin/env python3
import json
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.run_homecredit_4model import (
    load_preprocessed, split_by_sort_key, get_features, build_pipeline,
    delong_roc_test, mcnemar_exact_test, MODEL_NAMES
)

def main():
    print("Loading data...")
    df = load_preprocessed(Path("outputs/homecredit_preprocessed.csv"), None, 42)
    train, val, test = split_by_sort_key(df)
    X_train, y_train = get_features(train)
    X_test, y_test = get_features(test)

    # Thresholds from week 5
    t_stars = {
        "LR": 0.68,
        "RF": 0.59,
        "XGBoost": 0.68,
        "LightGBM": 0.68
    }

    test_scores = {}
    test_preds = {}
    
    for name in MODEL_NAMES:
        print(f"Training {name}...")
        pipe = build_pipeline(name, X_train, 42, "class_weight")
        pipe["prep"].fit(X_train)
        X_tr_arr = pipe["prep"].transform(X_train)
        y_tr_arr = y_train.values

        if name == "XGBoost":
            neg = int((y_tr_arr == 0).sum())
            pos = int((y_tr_arr == 1).sum())
            pipe["clf"].set_params(scale_pos_weight=neg / max(pos, 1))

        pipe["clf"].fit(X_tr_arr, y_tr_arr)
        
        scores = pipe["clf"].predict_proba(pipe["prep"].transform(X_test))[:, 1]
        test_scores[name] = scores
        test_preds[name] = (scores >= t_stars[name]).astype(int)

    results = {}
    for a, b in itertools.combinations(MODEL_NAMES, 2):
        print(f"Computing stats for {a} vs {b}...")
        delong = delong_roc_test(y_test.values, test_scores[a], test_scores[b])
        mcnemar = mcnemar_exact_test(y_test.values, test_preds[a], test_preds[b])
        
        results[f"{a}_vs_{b}"] = {
            "delong": delong,
            "mcnemar": mcnemar
        }

    out_path = Path("outputs/homecredit_statistical_tests.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved to {out_path}")
    write_holm_table(results, t_stars)


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.empty(p.size)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (p.size - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted


def write_holm_table(results, t_stars, out_path=Path("outputs/tables/homecredit_statistical_tests_holm.csv")):
    """Apply Holm within each family of six tests (DeLong, McNemar) and save Table 5.5."""
    rows = []
    for key, res in results.items():
        a, b = key.split("_vs_")
        rows.append({"model_a": a, "model_b": b, "threshold_a": t_stars[a], "threshold_b": t_stars[b],
                     "delong_p_raw": res["delong"]["p_value"], "mcnemar_p_raw": res["mcnemar"]["p_value"]})
    table = pd.DataFrame(rows)
    table["delong_p_holm"] = holm_adjust(table["delong_p_raw"])
    table["mcnemar_p_holm"] = holm_adjust(table["mcnemar_p_raw"])
    cols = ["model_a", "model_b", "threshold_a", "threshold_b",
            "delong_p_raw", "delong_p_holm", "mcnemar_p_raw", "mcnemar_p_holm"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table[cols].to_csv(out_path, index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
