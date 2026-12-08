"""Shared, reproducible sampling and provenance for conditional SHAP stability."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

PROTOCOL_VERSION = "fixed_background_v1.2"


@dataclass(frozen=True)
class BootstrapPlan:
    """Separate streams; prefixes and paired model samples do not depend on B."""

    n_train: int
    n_test: int
    seed: int = 42
    background_n: int = 100
    evaluation_n: int = 200

    def __post_init__(self) -> None:
        if min(self.n_train, self.n_test, self.background_n, self.evaluation_n) < 1:
            raise ValueError("Sample sizes must be positive.")
        if self.seed < 0:
            raise ValueError("Seed must be nonnegative.")

    def _rng(self, stream: int, iteration: int = 0) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, stream, iteration]))

    def background_indices(self) -> np.ndarray:
        return self._rng(1).choice(self.n_train, min(self.background_n, self.n_train), replace=False)

    def evaluation_indices(self) -> np.ndarray:
        return self._rng(2).choice(self.n_test, min(self.evaluation_n, self.n_test), replace=False)

    def bootstrap_indices(self, iteration: int) -> np.ndarray:
        if iteration < 1:
            raise ValueError("Bootstrap iterations start at 1.")
        return self._rng(3, iteration).integers(0, self.n_train, size=self.n_train)

    def metadata(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "seed": self.seed,
            "estimator_seed": self.seed,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "background_indices": self.background_indices().tolist(),
            "evaluation_indices": self.evaluation_indices().tolist(),
            "bootstrap_seed_rule": "SeedSequence([seed, 3, iteration]), iteration starts at 1",
            "paired_across_models": True,
            "b_sweep": "nested prefixes of a single bootstrap sequence",
            "preprocessing": "fitted once on training partition, then frozen",
            "feature_perturbation": "interventional",
            "rf_threshold_adapter": "float32 inputs; floor explainer cutpoints to float32 to preserve sklearn branches",
            "lightgbm_threshold_adapter": "exact per-feature split-bin encoding of numeric trees, background and evaluation",
            "model_output": "native raw output; ranks within each model, not SHAP magnitudes across models",
            "uncertainty_scope": "conditional on preprocessing, hyperparameters, background, evaluation sample and estimator seed",
        }


def _encode_numeric_splits(explainer: Any, background: np.ndarray, evaluation: np.ndarray) -> np.ndarray:
    """Preserve every numeric branch while avoiding SHAP's float32 cutpoints.

    For sorted cutpoints t, bin(x) = count(t < x). Thus x <= t[i] iff
    bin(x) <= i. This also holds for every hybrid of evaluation/background
    feature values, preserving the entire interventional Shapley game.
    """
    tree = explainer.model
    if not np.isfinite(background).all() or not np.isfinite(evaluation).all():
        raise ValueError("Split encoding requires finite, preprocessed inputs.")
    if np.any(tree.threshold_types[tree.children_left >= 0] != 0):
        raise ValueError("Split encoding requires numeric trees (encode categories first).")
    expected = tree.predict(evaluation)
    encoded_bg = np.empty_like(background, dtype=np.float64)
    encoded_eval = np.empty_like(evaluation, dtype=np.float64)
    for feature in range(evaluation.shape[1]):
        nodes = (tree.features == feature) & (tree.children_left >= 0)
        cuts = np.unique(tree.thresholds[nodes])
        if len(cuts) >= 2**24 or not np.isfinite(cuts).all():
            raise ValueError("Cutpoints cannot be encoded exactly in float32.")
        encoded_bg[:, feature] = np.searchsorted(cuts, background[:, feature], side="left")
        encoded_eval[:, feature] = np.searchsorted(cuts, evaluation[:, feature], side="left")
        tree.thresholds[nodes] = np.searchsorted(cuts, tree.thresholds[nodes])
    explainer.data = encoded_bg
    # Missingness is unchanged; all values above are finite.
    np.testing.assert_allclose(tree.predict(encoded_eval), expected, rtol=0, atol=1e-12)
    return encoded_eval


def mean_abs_shap(model: Any, name: str, background: np.ndarray, evaluation: np.ndarray) -> np.ndarray:
    """Explain class 1 using an explicit, fixed empirical background."""
    if name == "RF":
        # sklearn forests predict on float32 inputs. SHAP 0.51's interventional
        # C routine also rounds cutpoints to float32 (Node.thres), unlike its
        # model.predict implementation. Nearest rounding can change branches.
        background = np.asarray(background, dtype=np.float32)
        evaluation = np.asarray(evaluation, dtype=np.float32)
    # Prevent SHAP's Independent masker from silently subsampling backgrounds >100.
    if name == "LR":
        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.LinearExplainer(model, masker)
    else:
        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.TreeExplainer(
            model, data=masker, feature_perturbation="interventional", model_output="raw",
        )
        if name == "RF":
            # For every float32 x, x <= t64 iff x <= floor_float32(t64).
            # Modify only SHAP's copied representation, never the fitted forest.
            thresholds = explainer.model.thresholds
            rounded = thresholds.astype(np.float32)
            rounded = np.where(
                rounded.astype(np.float64) > thresholds,
                np.nextafter(rounded, np.float32(-np.inf)), rounded,
            )
            thresholds[:] = rounded.astype(np.float64)
        elif name == "LightGBM":
            native_output = model.booster_.predict(evaluation, raw_score=True)
            np.testing.assert_allclose(explainer.model.predict(evaluation), native_output, rtol=1e-10, atol=1e-10)
            evaluation = _encode_numeric_splits(explainer, background, evaluation)
    values = np.asarray(explainer.shap_values(evaluation))
    if values.ndim == 3 and values.shape[-1] == 2:
        values = values[:, :, 1]
    if values.shape != evaluation.shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid SHAP values for {name}: {values.shape}; expected {evaluation.shape}.")
    return np.abs(values).mean(axis=0)


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frame_sha256(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    digest.update(json.dumps([(str(c), str(t)) for c, t in frame.dtypes.items()]).encode())
    return digest.hexdigest()


def implementation_metadata(paths: list[Path]) -> dict[str, Any]:
    return {
        "source_sha256": {p.name: file_sha256(p) for p in paths},
        "packages": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "shap", "xgboost", "lightgbm",
        )},
    }


def write_json(path: Path, value: Any) -> None:
    """Replace a complete JSON artifact atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def ensure_manifest(directory: Path, manifest: dict[str, Any]) -> None:
    """Reject legacy/incompatible outputs instead of silently mixing protocols."""
    path = directory / "protocol_manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"Protocol/data/configuration changed in {directory}; choose a new output directory.")
    elif directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Nonempty output directory has no protocol manifest: {directory}. Choose a new directory.")
    else:
        write_json(path, manifest)
