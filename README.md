# credit-scoring-xai-repro

Reproduction code for the master's thesis *Explainable machine learning for cost
optimization in credit scoring* (Truong Quoc Hoi, UIT – VNU-HCM, 2026).

The code evaluates Logistic Regression, Random Forest, XGBoost and LightGBM on
Home Credit Default Risk and UCI German Credit along three criteria: ROC–AUC,
expected cost (EC) at a cost-optimal threshold (C_FN : C_FP = 5 : 1), and the
stability of global SHAP rankings under bootstrap refitting.

## 1. Setup

Python 3.12 is required.

```bash
git clone https://github.com/hoigreen/credit-scoring-xai-repro.git
cd credit-scoring-xai-repro
python3.12 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m unittest discover -s tests -t .
```

On Windows use `.venv\Scripts\python` instead of `./.venv/bin/python`.

## 2. Quick check (seconds, no retraining)

Extract `ket_qua_thuc_nghiem_v12.zip` (provided separately) into the
repository root. It creates `outputs/` with the per-iteration SHAP rankings,
per-run results and logs. Then rebuild the summary tables:

```bash
./.venv/bin/python scripts/build_controlled_shap_release.py --output-dir outputs/check
```

| Output in `outputs/check/tables/` | Thesis table |
|---|---|
| `homecredit_b_sensitivity.csv` (rows `B = 50`) | 5.8 (official B = 50 values), 5.9 |
| `homecredit_pareto.csv` | 5.10 |
| `homecredit_profiles.csv` | 5.11 |
| `german_pareto.csv` | 5.15 |

The archive also contains `outputs/tables/threshold_baselines_homecredit.csv`:
test-set EC for approve-all and reject-all policies, the unweighted model at the
Bayes threshold 1/6, the class-weighted model at the analytic prior-shift
threshold, and the validation-selected t*.

## 3. Full rerun

Run this in a fresh clone **without** extracting the zip archive, so every
result is recomputed. The Home Credit data needs a Kaggle API token
(`~/.kaggle/kaggle.json`) and acceptance of the competition rules on Kaggle.
German Credit is downloaded from the UCI repository automatically and reuses
the tuned parameters frozen in `configs/german_credit_params.json`. The Home
Credit SHAP bootstrap takes several hours on a CPU.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Home Credit data
./.venv/bin/python scripts/setup_homecredit_data.py --data-dir data/homecredit
./.venv/bin/python scripts/preprocess_homecredit.py --input data/homecredit/application_train.csv

# RQ1: imbalance strategies and predictive performance (Tables 5.3–5.4)
./.venv/bin/python scripts/run_homecredit_4model.py

# RQ2: cost-optimal thresholds and EC (Table 5.6, Figures 5.4–5.5)
./.venv/bin/python scripts/run_cost_sensitive_week5.py --no-paper-copy

# DeLong and McNemar at t*, Holm-adjusted (Table 5.5)
./.venv/bin/python -m scripts.compute_statistical_tests

# Reference decision rules: approve-all, reject-all, Bayes 1/6, prior shift
./.venv/bin/python -m scripts.compute_threshold_baselines

# RQ3: SHAP bootstrap stability, nested prefixes B = 50, 80, 100 (Tables 5.8–5.9)
./.venv/bin/python scripts/run_shap_bootstrap_b_sweep.py \
  --shap-sample-n 5000 --background-n 100 --b-values 50 80 100 --seed 42 \
  --output-dir outputs/shap_protocol_v1/homecredit_full_v12

# German Credit (Tables 5.12–5.15)
./.venv/bin/python scripts/run_german_credit.py \
  --params-json configs/german_credit_params.json \
  --bootstrap-b 50 --seed 42 --output-dir outputs/shap_protocol_v1/german_b50_v12

# RQ4: Pareto ranks and weighted scores W (Tables 5.10, 5.11, 5.15)
./.venv/bin/python scripts/build_controlled_shap_release.py --output-dir outputs/check
```

Compare `outputs/check/tables/*.csv` with the same files under
`outputs/shap_protocol_v1/release_v12/tables/` in the zip archive.

## SHAP bootstrap protocol

Stability is measured on global mean-absolute-SHAP rankings, conditional on a
fixed preprocessing, model configuration and seed. Across all bootstrap
iterations:

- the data split is fixed (Home Credit: sorted by `SK_ID_CURR`, 60/20/20;
  German Credit: stratified 60/20/20, seed 42);
- the explanation background (100 training rows) and the evaluation sample
  (5,000 Home Credit test rows; all 200 German Credit test rows) are drawn once;
- each iteration resamples the training rows with replacement, using the same
  indices for all four models, and refits with seed 42;
- LinearSHAP is used for LR and interventional TreeSHAP for tree models;
- Jaccard@5, Jaccard@10 and Spearman ρ are computed over all pairs of
  iterations (1,225 pairs for B = 50). Pairs share fits, so their standard
  deviations are descriptive.

Home Credit runs one sequence of 100 iterations and summarizes it at the nested
prefixes B = 50, 80 and 100. Interrupted runs resume from the per-iteration cache
when the data, code and environment manifest match.

## Known limitations

- Home Credit preprocessing (imputation, encoding) is fitted before the split;
  German Credit preprocessing is fitted on the full training set before the
  Optuna folds.
- Home Credit models use fixed hyperparameters.
- Scores are not calibrated; t* is a score threshold, not a probability.
