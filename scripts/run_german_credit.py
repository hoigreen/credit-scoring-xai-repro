#!/usr/bin/env python3
"""German Credit evaluation with controlled SHAP bootstrap (protocol v1).

Uses a stratified 60/20/20 split, frozen training preprocessing, class weighting,
validation-selected cost thresholds, and paired bootstrap refits. Explainability
uses fixed evaluation/background rows and explicit interventional SHAP.

All artifacts are isolated below --output-dir (default:
outputs/shap_protocol_v1/german/B{B:03d}). Existing thesis artifacts are not copied
or updated. --params-json reuses the thesis model configurations without Optuna;
--input can reuse the input.csv snapshot written by a previous run.

Smoke example:
    ./.venv/bin/python scripts/run_german_credit.py \
        --params-json outputs/german_credit_results_b50_corrected.json \
        --bootstrap-b 5 --output-dir outputs/shap_protocol_v1/german_smoke_b5

See notes/shap_bootstrap_protocol_v1.md for scientific scope and validation.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import sys
import warnings
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import optuna

try:
    from shap_bootstrap_protocol import (
        BootstrapPlan, PROTOCOL_VERSION, ensure_manifest, frame_sha256,
        implementation_metadata, mean_abs_shap, write_json,
    )
except ModuleNotFoundError:
    from scripts.shap_bootstrap_protocol import (
        BootstrapPlan, PROTOCOL_VERSION, ensure_manifest, frame_sha256,
        implementation_metadata, mean_abs_shap, write_json,
    )

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names",
                        category=UserWarning)

logging.basicConfig(format="%(message)s", level=logging.INFO)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"

TARGET_COLUMN = "class"
MODEL_NAMES = ["LR", "RF", "XGBoost", "LightGBM"]
COLORS = {"LR": "#4C72B0", "RF": "#55A868",
          "XGBoost": "#C44E52", "LightGBM": "#DD8452"}
LINE_STYLES = {"LR": "-", "RF": "--", "XGBoost": "-.", "LightGBM": ":"}

# Cost matrix: C_FN : C_FP = 5 : 1  (missing a defaulter costs 5× more)
COST_FN = 5.0
COST_FP = 1.0


# ---------------------------------------------------------------------------
# Data loading & preprocessing
# ---------------------------------------------------------------------------

def load_german_credit() -> pd.DataFrame:
    """Load German Credit from ucimlrepo with sklearn fallback."""
    try:
        from ucimlrepo import fetch_ucirepo
        log.info("Fetching German Credit via ucimlrepo …")
        ds = fetch_ucirepo(id=144)           # Statlog German Credit Data
        X = ds.data.features
        y = ds.data.targets.squeeze()
        # target is 1=good, 2=bad → recode to 0=good, 1=default
        y = (y == 2).astype(int)
        df = pd.concat([X, y.rename(TARGET_COLUMN)], axis=1)
        log.info(f"  Loaded {len(df)} rows via ucimlrepo.")
        return df

    except Exception as exc:
        log.warning(f"ucimlrepo failed ({exc}). Trying sklearn fetch_openml …")

    try:
        from sklearn.datasets import fetch_openml
        ds = fetch_openml("german", version=1, as_frame=True, parser="auto")
        df = ds.frame.copy()
        # sklearn labels: '1'=good, '2'=bad
        target_col = ds.target_names[0] if hasattr(ds, "target_names") else "class"
        df[TARGET_COLUMN] = (df[target_col].astype(str) == "2").astype(int)
        if TARGET_COLUMN != target_col:
            df = df.drop(columns=[target_col])
        log.info(f"  Loaded {len(df)} rows via sklearn fetch_openml.")
        return df

    except Exception as exc2:
        sys.exit(
            f"[ERROR] Could not load German Credit dataset:\n"
            f"  ucimlrepo: see above\n  sklearn  : {exc2}\n\n"
            "Install ucimlrepo:  pip install ucimlrepo"
        )


def preprocess_german(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and type-cast the German Credit DataFrame.

    - Strip whitespace from string columns.
    - Ensure numeric columns are float.
    - Drop any fully-duplicate rows.
    """
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    df = df.drop_duplicates()
    log.info(
        f"  After deduplication: {len(df)} rows, "
        f"default rate = {df[TARGET_COLUMN].mean():.1%}"
    )
    return df


def identify_feature_types(
    df: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    """Return (numeric_features, categorical_features) excluding target."""
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    num_cols = df[feature_cols].select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]
    return num_cols, cat_cols


def build_preprocessor(
    num_cols: List[str],
    cat_cols: List[str],
) -> ColumnTransformer:
    """Build sklearn ColumnTransformer: impute + scale num, encode cat."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def split_stratified(
    df: pd.DataFrame,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """60/20/20 stratified split → (train, val, test)."""
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    idx_train, idx_tmp = next(sss1.split(X, y))
    X_tmp, y_tmp = X.iloc[idx_tmp], y.iloc[idx_tmp]

    idx_val, idx_test = next(sss2.split(X_tmp, y_tmp))
    train = df.iloc[idx_train].reset_index(drop=True)
    val = df.iloc[idx_tmp].iloc[idx_val].reset_index(drop=True)
    test = df.iloc[idx_tmp].iloc[idx_test].reset_index(drop=True)
    return train, val, test


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------

def make_model(name: str, seed: int, params: Optional[dict] = None) -> Any:
    """Build a classifier with class_weight='balanced'."""
    p = dict(params or {})
    if name == "LR":
        return LogisticRegression(
            max_iter=1000, class_weight="balanced",
            random_state=seed, **p
        )
    if name == "RF":
        return RandomForestClassifier(
            n_estimators=p.pop("n_estimators", 300),
            class_weight="balanced",
            random_state=seed, n_jobs=1, **p
        )
    if name == "XGBoost":
        return XGBClassifier(
            eval_metric="logloss", use_label_encoder=False,
            scale_pos_weight=p.pop("scale_pos_weight", 3.0),
            random_state=seed, n_jobs=1, verbosity=0, **p
        )
    if name == "LightGBM":
        return LGBMClassifier(
            class_weight="balanced", random_state=seed,
            n_jobs=1, verbose=-1, **p
        )
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(
    name: str,
    num_cols: List[str],
    cat_cols: List[str],
    seed: int,
    params: Optional[dict] = None,
) -> Pipeline:
    preprocessor = build_preprocessor(num_cols, cat_cols)
    clf = make_model(name, seed, params)
    return Pipeline([("prep", preprocessor), ("clf", clf)])


# ---------------------------------------------------------------------------
# Optuna tuning
# ---------------------------------------------------------------------------

def _objective(
    trial: optuna.Trial,
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
) -> float:
    """Optuna objective: Average Precision via 5-fold CV on training data."""
    if name == "LR":
        params = {
            "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
            "solver": trial.suggest_categorical(
                "solver", ["lbfgs", "saga"]),
        }
    elif name == "RF":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        }
    elif name == "XGBoost":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3,
                                                  log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 6.0),
        }
    elif name == "LightGBM":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3,
                                                  log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        }
    else:
        raise ValueError(name)

    clf = make_model(name, seed, params)
    scores = cross_val_score(
        clf, X_train, y_train, cv=5,
        scoring="average_precision", n_jobs=1,
    )
    return float(scores.mean())


def tune_model(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int,
    seed: int,
) -> dict:
    """Run Optuna TPE tuning. Return best params dict."""
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(
        lambda trial: _objective(trial, name, X_train, y_train, seed),
        n_trials=n_trials,
        show_progress_bar=False,
    )
    return study.best_params


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass
class Metrics:
    roc_auc: float
    pr_auc: float
    ks: float
    f1: float
    accuracy: float
    precision: float
    recall: float
    specificity: float


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                    threshold: float = 0.5) -> Metrics:
    y_pred = (y_prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ks = float(np.max(np.abs(tpr - fpr)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return Metrics(
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        pr_auc=float(average_precision_score(y_true, y_prob)),
        ks=ks,
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        specificity=specificity,
    )


# ---------------------------------------------------------------------------
# Expected-cost threshold optimisation
# ---------------------------------------------------------------------------

def expected_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    c_fn: float = COST_FN,
    c_fp: float = COST_FP,
) -> float:
    """Normalised expected cost at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    n = len(y_true)
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    return (c_fn * fn + c_fp * fp) / n


def optimise_threshold(
    y_true_val: np.ndarray,
    y_prob_val: np.ndarray,
    y_true_test: np.ndarray,
    y_prob_test: np.ndarray,
    steps: int = 101,
) -> Tuple[float, float, float]:
    """Find t* on val, report EC(t*) on test.

    Returns (threshold_star, ec_val, ec_test).
    """
    grid = np.linspace(0.01, 0.99, steps)
    ec_vals = [expected_cost(y_true_val, y_prob_val, t) for t in grid]
    t_star = float(grid[int(np.argmin(ec_vals))])
    ec_val = float(min(ec_vals))
    ec_test = expected_cost(y_true_test, y_prob_test, t_star)
    return t_star, ec_val, ec_test


# ---------------------------------------------------------------------------
# SHAP stability (bootstrap)
# ---------------------------------------------------------------------------

def shap_mean_abs(
    pipeline: Pipeline,
    X_bg: np.ndarray,
    X_eval: np.ndarray,
    model_name: str,
    n_features: int,
) -> np.ndarray:
    """Compute mean |SHAP| per feature."""
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    X_bg_t = prep.transform(X_bg)
    X_ev_t = prep.transform(X_eval)

    if X_ev_t.shape[1] != n_features:
        raise ValueError("Preprocessed feature count changed.")
    return mean_abs_shap(clf, model_name, X_bg_t, X_ev_t)


def run_shap_bootstrap(
    name: str,
    pipeline: Pipeline,
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray,
    X_test_raw: pd.DataFrame,
    y_test: np.ndarray,
    n_features: int,
    B: int,
    seed: int,
    bg_n: int = 100,
    eval_n: int = 200,
    audit_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Bootstrap SHAP stability over B iterations.

    Parameters
    ----------
    X_train_raw, X_test_raw : raw (untransformed) DataFrames.
        The fitted ``pipeline.named_steps['prep']`` will transform them
        inside the loop so the ColumnTransformer sees column names.
    """
    if B < 2:
        raise ValueError("At least two bootstrap iterations are required.")
    plan = BootstrapPlan(len(X_train_raw), len(X_test_raw), seed, bg_n, eval_n)
    rankings: List[np.ndarray] = []
    iteration_audits: List[dict] = []

    prep = pipeline.named_steps["prep"]

    # Fixed evaluation subsample (raw rows from DataFrame)
    eval_idx = plan.evaluation_indices()
    X_eval_raw = X_test_raw.iloc[eval_idx]
    bg_idx = plan.background_indices()
    X_bg_raw = X_train_raw.iloc[bg_idx]
    feature_names = prep.get_feature_names_out().tolist()

    for b in range(1, B + 1):
        started = time.perf_counter()
        bs_idx = plan.bootstrap_indices(b)
        X_bs_raw = X_train_raw.iloc[bs_idx]
        y_bs = y_train[bs_idx]

        # Clone & refit classifier only (preprocessor already fitted)
        from sklearn.base import clone
        clf_orig = pipeline.named_steps["clf"]
        clf_copy = clone(clf_orig)
        clf_copy.set_params(random_state=seed)
        X_bs_t = prep.transform(X_bs_raw)
        clf_copy.fit(X_bs_t, y_bs)

        # Temporary pipeline for SHAP
        from sklearn.pipeline import Pipeline as SKPipeline
        tmp_pipe = SKPipeline([("prep", prep), ("clf", clf_copy)])

        try:
            mv = shap_mean_abs(tmp_pipe, X_bg_raw, X_eval_raw, name, n_features)
            # Keep the common feature axis. scipy.spearmanr assigns average
            # ranks to tied importances, matching the Home Credit calculation.
            rankings.append(mv)
        except Exception as exc:
            raise RuntimeError(f"{name} bootstrap {b}/{B} failed; no partial stability report is valid.") from exc
        iteration_audits.append({
            "iteration": b, "bootstrap_indices": bs_idx.tolist(), "estimator_seed": seed,
            "background_indices": bg_idx.tolist(), "evaluation_indices": eval_idx.tolist(),
        })
        if audit_dir is not None:
            audit_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"feature": feature_names, "mean_abs_shap": mv}).to_csv(
                audit_dir / f"{name}_iter{b:03d}_mean_abs.csv", index=False,
            )
        log.info(f"    [{name}] bootstrap {b}/{B}: {time.perf_counter() - started:.2f}s")

    if audit_dir is not None:
        write_json(audit_dir / f"{name}_sampling.json", {
            "plan": plan.metadata(), "iterations": iteration_audits,
        })

    # Pairwise stability
    j5_list, j10_list, sp_list = [], [], []
    for ri, rj in combinations(rankings, 2):
        top5_i = set(np.argsort(-ri, kind="stable")[:5])
        top5_j = set(np.argsort(-rj, kind="stable")[:5])
        top10_i = set(np.argsort(-ri, kind="stable")[:10])
        top10_j = set(np.argsort(-rj, kind="stable")[:10])
        j5 = len(top5_i & top5_j) / len(top5_i | top5_j) if (top5_i | top5_j) else 1.0
        j10 = len(top10_i & top10_j) / len(top10_i | top10_j) if (top10_i | top10_j) else 1.0
        sp, _ = spearmanr(ri, rj)
        if not np.isfinite(sp):
            raise ValueError(f"Undefined Spearman correlation for {name}; inspect constant feature importances.")
        j5_list.append(j5)
        j10_list.append(j10)
        sp_list.append(float(sp))

    return {
        "jaccard5_mean": float(np.mean(j5_list)),
        "jaccard5_std": float(np.std(j5_list)),
        "jaccard10_mean": float(np.mean(j10_list)),
        "jaccard10_std": float(np.std(j10_list)),
        "spearman_mean": float(np.mean(sp_list)),
        "spearman_std": float(np.std(sp_list)),
        "n_pairs": len(j5_list),
        "n_bootstrap_completed": len(rankings),
        "protocol_version": PROTOCOL_VERSION,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def save_figure(fig, out_path: Path, **savefig_kwargs) -> None:
    """Write a figure as both raster PNG and vector PDF.

    The thesis embeds the vector version so the German Credit charts match the
    Home Credit ones; the PNG stays for slide decks and quick previews.
    """
    fig.savefig(out_path, dpi=150, **savefig_kwargs)
    fig.savefig(out_path.with_suffix(".pdf"), **savefig_kwargs)

def plot_roc_curves(
    model_probs: Dict[str, np.ndarray],
    y_test: np.ndarray,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, y_prob in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=COLORS[name], ls=LINE_STYLES[name],
                lw=2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves — German Credit", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)
    log.info(f"[OK] ROC plot → {out_path}")


def plot_ec_curves(
    model_probs: Dict[str, np.ndarray],
    y_test: np.ndarray,
    t_stars: Dict[str, float],
    out_path: Path,
) -> None:
    grid = np.linspace(0.01, 0.99, 101)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, y_prob in model_probs.items():
        ecs = [expected_cost(y_test, y_prob, t) for t in grid]
        ax.plot(grid, ecs, color=COLORS[name], ls=LINE_STYLES[name],
                lw=2, label=name)
        t_star = t_stars.get(name)
        if t_star is not None:
            ec_star = expected_cost(y_test, y_prob, t_star)
            ax.axvline(t_star, color=COLORS[name], lw=1.0, alpha=0.4,
                       linestyle=":")
            ax.scatter([t_star], [ec_star], color=COLORS[name], s=60, zorder=5)
    ax.set_xlabel("Decision Threshold", fontsize=11)
    ax.set_ylabel("Expected Cost (normalised)", fontsize=11)
    ax.set_title("Expected Cost Curves — German Credit", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)
    log.info(f"[OK] EC-curve plot → {out_path}")


def plot_shap_stability(
    stability_results: Dict[str, Dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    names = list(stability_results.keys())

    for ax_idx, metric_key, metric_label in [
        (0, "jaccard10_mean", "Jaccard@10"),
        (1, "spearman_mean",  "Spearman ρ"),
    ]:
        ax = axes[ax_idx]
        vals = [stability_results[m].get(metric_key, float("nan"))
                for m in names]
        stds = [stability_results[m].get(
                    metric_key.replace("mean", "std"), 0.0)
                for m in names]
        bars = ax.bar(names, vals,
                      yerr=stds, capsize=4,
                      color=[COLORS[n] for n in names],
                      edgecolor="black", linewidth=0.8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric_label, fontsize=10)
        ax.set_title(f"SHAP Stability — {metric_label}", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.01,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("German Credit — SHAP Explanation Stability",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    save_figure(fig, out_path, bbox_inches="tight")
    plt.close(fig)
    log.info(f"[OK] Stability plot → {out_path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> None:
    seed = args.seed
    if args.bootstrap_b < 2:
        raise ValueError("--bootstrap-b must be at least 2.")
    output_dir = Path(args.output_dir or OUTPUTS_DIR / "shap_protocol_v1" / "german" / f"B{args.bootstrap_b:03d}").resolve()
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    json_path = Path(args.output_json).resolve() if args.output_json else output_dir / "results.json"
    if not json_path.is_relative_to(output_dir):
        raise ValueError("--output-json must be inside --output-dir to isolate the new protocol.")

    # ── 1. Load & preprocess ─────────────────────────────────────────────
    log.info("\n=== German Credit Pipeline ===")
    log.info("Step 1: Loading German Credit dataset …")
    df = pd.read_csv(args.input) if args.input else load_german_credit()
    if TARGET_COLUMN not in df or set(df[TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError("German Credit input must contain a binary 'class' column (0=good, 1=bad).")
    df = preprocess_german(df)
    num_cols, cat_cols = identify_feature_types(df)
    log.info(f"  Numeric features : {len(num_cols)}")
    log.info(f"  Categorical features: {len(cat_cols)}")

    # ── 2. Stratified 60/20/20 split ────────────────────────────────────
    log.info("\nStep 2: Stratified 60/20/20 split …")
    train_df, val_df, test_df = split_stratified(df, seed)
    log.info(
        f"  Train: {len(train_df)} rows  "
        f"(default={train_df[TARGET_COLUMN].mean():.1%})"
    )
    log.info(
        f"  Val  : {len(val_df)} rows  "
        f"(default={val_df[TARGET_COLUMN].mean():.1%})"
    )
    log.info(
        f"  Test : {len(test_df)} rows  "
        f"(default={test_df[TARGET_COLUMN].mean():.1%})"
    )

    X_train_df = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN].values
    X_val_df = val_df.drop(columns=[TARGET_COLUMN])
    y_val = val_df[TARGET_COLUMN].values
    X_test_df = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN].values

    # ── 3. Build preprocessor and transform once ─────────────────────────
    prep = build_preprocessor(num_cols, cat_cols)
    X_train_t = prep.fit_transform(X_train_df, y_train)
    X_val_t = prep.transform(X_val_df)
    X_test_t = prep.transform(X_test_df)
    n_features = X_train_t.shape[1]
    log.info(f"  Preprocessed feature count: {n_features}")

    # ── 4. Hyperparameter tuning (optional) ──────────────────────────────
    best_params: Dict[str, dict] = {m: {} for m in MODEL_NAMES}
    if args.params_json:
        source_params = json.loads(Path(args.params_json).read_text())
        if source_params.get("seed") != seed:
            raise ValueError("Saved parameter source and current split seed must match.")
        best_params = {name: dict(source_params["models"][name]["best_params"]) for name in MODEL_NAMES}
        log.info("\nStep 3: Reusing frozen parameters from %s (no tuning).", args.params_json)
    elif not args.skip_tuning and args.trials > 0:
        log.info(f"\nStep 3: Optuna tuning ({args.trials} trials/model) …")
        for name in MODEL_NAMES:
            log.info(f"  Tuning {name} …")
            best_params[name] = tune_model(
                name, X_train_t, y_train, args.trials, seed)
            log.info(f"    Best params: {best_params[name]}")
    else:
        log.info("\nStep 3: Hyperparameter tuning SKIPPED (--skip-tuning).")

    plan = BootstrapPlan(len(train_df), len(test_df), seed, args.background_n, args.shap_sample_n)
    manifest = {
        "sampling": plan.metadata(),
        "dataset_sha256": frame_sha256(df),
        "train_sha256": frame_sha256(train_df),
        "test_sha256": frame_sha256(test_df),
        "feature_names": prep.get_feature_names_out().tolist(),
        "bootstrap_b": args.bootstrap_b,
        "best_params": best_params,
        "implementation": implementation_metadata([Path(__file__), Path(__file__).with_name("shap_bootstrap_protocol.py")]),
        "class_weight_rule": "balanced recomputed per fit; XGBoost retains tuned scale_pos_weight",
    }
    ensure_manifest(output_dir, manifest)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "input.csv", index=False)

    # ── 5. Train, evaluate, EC, SHAP stability ───────────────────────────
    log.info("\nStep 4: Training + Evaluation …")
    results: Dict[str, Any] = {}
    model_probs: Dict[str, np.ndarray] = {}
    t_stars: Dict[str, float] = {}
    stability_results: Dict[str, Dict] = {}

    for name in MODEL_NAMES:
        log.info(f"\n  ── {name} ──")

        # Build pipeline with best params
        params = dict(best_params[name])  # copy
        clf = make_model(name, seed, params)
        clf.fit(X_train_t, y_train)

        # Probabilities
        y_prob_val = clf.predict_proba(X_val_t)[:, 1]
        y_prob_test = clf.predict_proba(X_test_t)[:, 1]
        model_probs[name] = y_prob_test

        # Metrics (test set, threshold=0.5)
        metrics = compute_metrics(y_test, y_prob_test, threshold=0.5)
        log.info(
            f"    ROC-AUC={metrics.roc_auc:.4f}  "
            f"AP={metrics.pr_auc:.4f}  "
            f"F1={metrics.f1:.4f}"
        )

        # Expected-cost threshold optimisation
        t_star, ec_val, ec_test = optimise_threshold(
            y_val, y_prob_val, y_test, y_prob_test)
        t_stars[name] = t_star
        log.info(
            f"    t*={t_star:.2f}  EC(val)={ec_val:.4f}  EC(test)={ec_test:.4f}"
        )

        # Metrics at t*
        metrics_tstar = compute_metrics(y_test, y_prob_test, threshold=t_star)

        # SHAP bootstrap stability
        log.info(
            f"    SHAP bootstrap (B={args.bootstrap_b}) …"
        )
        # Wrap as pipeline for SHAP helper (prep already fitted)
        from sklearn.pipeline import Pipeline as SKPipeline
        pipe = SKPipeline([("prep", prep), ("clf", clf)])
        # Pass raw DataFrames so ColumnTransformer can look up columns by name
        stab = run_shap_bootstrap(
            name, pipe,
            X_train_df, y_train,
            X_test_df, y_test,
            n_features, args.bootstrap_b, seed,
            bg_n=args.background_n,
            eval_n=args.shap_sample_n,
            audit_dir=output_dir / "bootstrap",
        )
        stability_results[name] = stab
        log.info(
            f"    Jaccard@10={stab['jaccard10_mean']:.4f}  "
            f"Spearman={stab['spearman_mean']:.4f}  "
            f"({stab['n_pairs']} pairs)"
        )

        results[name] = {
            "metrics_default_threshold": asdict(metrics),
            "metrics_cost_optimal_threshold": asdict(metrics_tstar),
            "threshold_star": round(t_star, 4),
            "ec_val": round(ec_val, 6),
            "ec_test": round(ec_test, 6),
            "best_params": best_params[name],
            "shap_stability": stab,
        }

    # ── 6. Figures ────────────────────────────────────────────────────────
    log.info("\nStep 5: Generating figures …")
    plot_roc_curves(model_probs, y_test,
                    figures_dir / "german_credit_roc.png")
    plot_ec_curves(model_probs, y_test, t_stars,
                   figures_dir / "german_credit_ec_curves.png")
    plot_shap_stability(stability_results,
                        figures_dir / "german_credit_shap_stability.png")

    # ── 7. Save outputs ───────────────────────────────────────────────────
    log.info("\nStep 6: Saving outputs …")
    summary = {
        "dataset": "German Credit (UCI Statlog)",
        "n_rows": len(df),
        "default_rate": round(df[TARGET_COLUMN].mean(), 4),
        "n_features_raw": len(num_cols) + len(cat_cols),
        "n_features_preprocessed": n_features,
        "split": "60/20/20 stratified",
        "imbalance_handling": "class_weight=balanced",
        "cost_matrix": {"C_FN": COST_FN, "C_FP": COST_FP},
        "bootstrap_B": args.bootstrap_b,
        "optuna_trials": 0 if args.skip_tuning or args.params_json else args.trials,
        "parameter_source": str(args.params_json) if args.params_json else "current run",
        "shap_protocol": manifest,
        "seed": seed,
        "models": results,
    }
    write_json(json_path, summary)
    try:
        display_json_path = json_path.resolve().relative_to(ROOT)
    except ValueError:
        display_json_path = json_path.resolve()
    log.info(f"[OK] JSON → {display_json_path}")

    # Pareto table CSV
    rows = []
    for name in MODEL_NAMES:
        r = results[name]
        rows.append({
            "Model": name,
            "ROC-AUC": round(r["metrics_default_threshold"]["roc_auc"], 4),
            "AP": round(r["metrics_default_threshold"]["pr_auc"], 4),
            "F1@0.5": round(r["metrics_default_threshold"]["f1"], 4),
            "t*": r["threshold_star"],
            "EC(t*)_test": round(r["ec_test"], 4),
            "Jaccard@10": round(r["shap_stability"]["jaccard10_mean"], 4),
            "Spearman_rho": round(r["shap_stability"]["spearman_mean"], 4),
        })
    pareto_df = pd.DataFrame(rows)
    csv_path = tables_dir / "table_german_credit_pareto.csv"
    pareto_df.to_csv(csv_path, index=False)
    log.info(f"[OK] Table → {csv_path}")

    # ── Summary table ─────────────────────────────────────────────────────
    log.info("\n" + "─" * 62)
    log.info("RESULTS SUMMARY — German Credit")
    log.info("─" * 62)
    log.info(pareto_df.to_string(index=False))
    log.info("\nGerman Credit Pipeline — DONE ✓")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="German Credit Dataset — Full 4-Model Evaluation Pipeline",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trials", type=int, default=30,
                   help="Number of Optuna trials per model (default: 30).")
    p.add_argument("--skip-tuning", action="store_true",
                   help="Skip Optuna tuning and use default hyperparameters.")
    p.add_argument("--params-json", type=Path,
                   help="Reuse best_params for all four models from an existing results JSON; skips tuning.")
    p.add_argument("--input", type=Path,
                   help="Local German Credit CSV with class encoded as 0/1; otherwise download from UCI.")
    p.add_argument("--background-n", type=int, default=100)
    p.add_argument("--shap-sample-n", type=int, default=200)
    p.add_argument("--output-dir", type=Path,
                   help="Isolated root for ALL artifacts (default: outputs/shap_protocol_v1/german/B{B:03d}).")
    p.add_argument("--bootstrap-b", type=int, default=50,
                   help="Number of SHAP bootstrap iterations (default: 50).")
    p.add_argument(
        "--output-json",
        default=None,
        help="Optional JSON path inside --output-dir (default: OUTPUT_DIR/results.json).",
    )
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run_pipeline(args)
