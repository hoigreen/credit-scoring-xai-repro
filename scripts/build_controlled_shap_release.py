#!/usr/bin/env python3
"""Build isolated thesis artifacts from validated controlled SHAP B=50 results.

Run from the repository root. Existing canonical experiment outputs are retained.
Use --global-shap to additionally refit the four original training models and
regenerate their global rankings with the controlled background/evaluation plan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scripts import run_pareto_analysis as pareto
from scripts.shap_bootstrap_protocol import file_sha256, write_json

MODELS = ['LR', 'RF', 'XGBoost', 'LightGBM']
BASE = ROOT / 'outputs/shap_protocol_v1'


def path_switch(df: pd.DataFrame, left: str, right: str) -> float:
    """Intersection on w_auc=w_ec=(1-w_stability)/2; verify winners separately."""
    points = df.set_index('model')
    a, b = points.loc[left], points.loc[right]
    intercept = ((a.norm_auc - a.norm_ec) - (b.norm_auc - b.norm_ec)) / 2
    slope = (a.norm_stab - b.norm_stab) - intercept
    if abs(slope) < 1e-15:
        raise ValueError('No unique switching point.')
    return float(-intercept / slope)


def fmt(value: float) -> str:
    return f'{value:.4f}'.replace('.', '{,}')


def rows_for_table(df: pd.DataFrame, stability: dict) -> tuple[str, str]:
    scores, dispersion = [], []
    for model in MODELS:
        row = df.set_index('model').loc[model]
        cells = [fmt(row[k]) for k in ['roc_auc', 'ec_optimal', 'spearman_mean', 'W']]
        scores.append(model + ' & ' + ' & '.join('$' + c + '$' for c in cells) + f' & F{int(row.nsga2_rank)} ' + r'\\')
        cells = [f"${fmt(stability[model][k + '_mean'])}\\pm{fmt(stability[model][k + '_std'])}$"
                 for k in ['jaccard5', 'jaccard10', 'spearman']]
        dispersion.append(model + ' & ' + ' & '.join(cells) + ' ' + r'\\')
    return '\n'.join(scores) + '\n', '\n'.join(dispersion) + '\n'


def rows_for_b_sensitivity(df: pd.DataFrame) -> str:
    """Render the nested Home Credit B-prefix mean metrics for the thesis."""
    rows = []
    indexed = df.set_index(['B', 'model'])
    for bootstrap_b in [50, 80, 100]:
        if rows:
            rows.append(r'\midrule')
        for model in MODELS:
            row = indexed.loc[(bootstrap_b, model)]
            cells = [fmt(row[key]) for key in
                     ['jaccard@5_mean', 'jaccard@10_mean', 'spearman_mean']]
            rows.append(f'{bootstrap_b} & {model} & ' + ' & '.join(cells) + ' ' + r'\\')
    return '\n'.join(rows) + '\n'


def build_release(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for sub in ['tables', 'figures', 'latex']:
        (out / sub).mkdir(exist_ok=True)
    sources = [ROOT / 'outputs/homecredit_4model_results.json', ROOT / 'outputs/week5_cost_sensitive_homecredit.json',
               BASE / 'homecredit_full_v12/B050/stability.json', BASE / 'german_b50_v12/results.json']
    home_pred, home_cost, home_stab, german = [json.loads(p.read_text()) for p in sources]
    sweep_path = BASE / 'homecredit_full_v12/stability_b_sweep.csv'
    sweep = pd.read_csv(sweep_path, float_precision='round_trip')
    assert set(sweep.B) == {50, 80, 100}
    assert set(sweep.model) == set(MODELS)
    assert len(sweep) == 12
    home_stability = {m: {f'{key}_{stat}': home_stab[m][metric][stat]
                         for key, metric in [('jaccard5', 'jaccard@5'), ('jaccard10', 'jaccard@10'), ('spearman', 'spearman')]
                         for stat in ['mean', 'std']} for m in MODELS}
    german_stability = {m: german['models'][m]['shap_stability'] for m in MODELS}
    costs = {r['model']: r for r in home_cost['table9_threshold_comparison'] if r['threshold_type'] == 'cost_optimal'}
    frames = {
        'homecredit': pd.DataFrame([dict(model=m, roc_auc=home_pred['table8_best_metrics'][m]['roc_auc'],
                                      ec_optimal=costs[m]['expected_cost'], threshold_star=costs[m]['threshold'],
                                      spearman_mean=home_stability[m]['spearman_mean']) for m in MODELS]),
        'german': pd.DataFrame([dict(model=m, roc_auc=german['models'][m]['metrics_default_threshold']['roc_auc'],
                                  ec_optimal=german['models'][m]['ec_test'], threshold_star=german['models'][m]['threshold_star'],
                                  spearman_mean=german_stability[m]['spearman_mean']) for m in MODELS]),
    }
    sweep.to_csv(out / 'tables/homecredit_b_sensitivity.csv', index=False)
    (out / 'latex/homecredit_b_sensitivity_rows.tex').write_text(rows_for_b_sensitivity(sweep))
    sources.append(sweep_path)
    summary = {'protocol_version': 'fixed_background_v1.2', 'source_sha256': {str(p.relative_to(ROOT)): file_sha256(p) for p in sources},
               'rounding': 'Compute on full precision; round only for display.', 'datasets': {}}
    for dataset, raw in frames.items():
        df = pareto.compute_scores(raw)
        df.to_csv(out / 'tables' / f'{dataset}_pareto.csv', index=False)
        profiles = pareto.weight_sensitivity(df)
        profiles.to_csv(out / 'tables' / f'{dataset}_profiles.csv', index=False)
        stability = home_stability if dataset == 'homecredit' else german_stability
        scores_tex, stability_tex = rows_for_table(df, stability)
        (out / 'latex' / f'{dataset}_pareto_rows.tex').write_text(scores_tex)
        (out / 'latex' / f'{dataset}_stability_rows.tex').write_text(stability_tex)
        summary['datasets'][dataset] = {'models': json.loads(df.drop(columns=['crowding_distance']).to_json(orient='records', double_precision=15)),
                                       'auc_stability_rank_correlation': float(spearmanr(df.roc_auc, df.spearman_mean).statistic),
                                       'profile_winners': profiles[profiles.selected].to_dict(orient='records')}
        if dataset == 'homecredit':
            switch = path_switch(df, 'LightGBM', 'RF')
            for w, expected in [(switch - 1e-6, 'LightGBM'), (switch + 1e-6, 'RF')]:
                values = (1-w)/2 * (df.norm_auc-df.norm_ec) + w*df.norm_stab
                assert df.loc[values.idxmax(), 'model'] == expected
            summary['home_switch_w3'] = switch
            summary['home_rf_lgb_spearman_gap'] = float(df.set_index('model').loc['RF', 'spearman_mean'] - df.set_index('model').loc['LightGBM', 'spearman_mean'])
            pareto.plot_pareto(df, out / 'figures/home_pareto_v12.pdf', out / 'figures/home_pareto_v12.png')
    write_json(out / 'release_summary.json', summary)
    return summary


def global_rankings(out: Path) -> None:
    from scripts import run_shap_bootstrap_b_sweep as bootstrap
    from scripts.shap_bootstrap_protocol import BootstrapPlan, mean_abs_shap, ensure_manifest, implementation_metadata
    from scripts.run_homecredit_4model import load_preprocessed, split_by_sort_key, get_features
    input_path = ROOT / 'outputs/homecredit_preprocessed.csv'
    df = load_preprocessed(input_path, None, 42)
    train, _, test = split_by_sort_key(df, 0.6, 0.2)
    X, y = get_features(train)
    Z, _ = get_features(test)
    plan = BootstrapPlan(len(train), len(test), 42, 100, 5000)
    directory = out / 'global_shap'
    ensure_manifest(directory, {'sampling': plan.metadata(), 'input_sha256': file_sha256(input_path),
                               'fit': 'original full training partition; no bootstrap',
                               'implementation': implementation_metadata([Path(__file__), ROOT / 'scripts/shap_bootstrap_protocol.py',
                                   ROOT / 'scripts/run_shap_bootstrap_b_sweep.py', ROOT / 'scripts/run_homecredit_4model.py'])})
    top_five = {}
    for model in MODELS:
        csv = directory / f'{model}_ranking.csv'
        if csv.exists():
            ranked = pd.read_csv(csv, float_precision='round_trip')
        else:
            print('Global SHAP:', model, flush=True)
            _, train_arr, test_arr, explained, _, names = bootstrap._prepare_model_artifacts(model, X, Z, 5000, 42)
            classifier = bootstrap._fit_classifier_on_bootstrap(model, 'class_weight', train_arr, y.to_numpy(), 42)
            values = mean_abs_shap(classifier, model, train_arr[plan.background_indices()], explained)
            ranked = pd.DataFrame({'feature': names, 'mean_abs_shap': values}).sort_values('mean_abs_shap', ascending=False, kind='stable')
            ranked.to_csv(csv, index=False)
            del classifier, train_arr, test_arr, explained
        top_five[model] = ranked.feature.head(5).tolist()
        plot = ranked.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 5.5), layout='constrained')
        ax.barh(plot.feature, plot.mean_abs_shap, color=pareto.COLORS[model])
        ax.set(xlabel='Mean absolute SHAP (native model output)', title=f'{model}: interventional global importance')
        ax.tick_params(axis='y', labelsize=8)
        fig.savefig(out / 'figures' / f'global_{model}_v12.pdf')
        plt.close(fig)
    write_json(directory / 'top5.json', top_five)
    print(json.dumps(top_five, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=BASE / 'release_v12')
    parser.add_argument('--global-shap', action='store_true')
    args = parser.parse_args()
    summary = build_release(args.output_dir)
    print(json.dumps(summary, indent=2), flush=True)
    if args.global_shap:
        global_rankings(args.output_dir)


if __name__ == '__main__':
    main()
