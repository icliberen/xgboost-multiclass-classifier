"""Compare multiple classifiers on the same dataset.

Trains and evaluates XGBoost, LightGBM, Random Forest, and an optional
stacking ensemble. Results are printed as a formatted table and saved to
comparison_results.json.

Usage:
    python compare_models.py
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from xgboost import XGBClassifier

from preprocess import preprocess
from train import make_sample_weights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config() -> dict:
    config_path = Path(__file__).parent / "config.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def _build_models(random_state: int) -> dict:
    """Return a dict of model_name → estimator."""
    models = {
        "XGBoost": XGBClassifier(
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            n_estimators=800, max_depth=8, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.9, min_child_weight=2,
            reg_lambda=2.0, reg_alpha=0.05, random_state=random_state, n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, max_depth=12, min_samples_split=5,
            class_weight="balanced", random_state=random_state, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.9, random_state=random_state,
        ),
    }

    # LightGBM (optional — may not be installed)
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=800,
            max_depth=8, learning_rate=0.03, subsample=0.9,
            colsample_bytree=0.9, min_child_weight=2,
            reg_lambda=2.0, reg_alpha=0.05, class_weight="balanced",
            random_state=random_state, n_jobs=-1, verbose=-1,
        )
    except ImportError:
        logger.warning("LightGBM not installed, skipping")

    return models


def _build_stacking(base_models: dict, random_state: int) -> StackingClassifier:
    """Create a stacking ensemble from the base models."""
    estimators = [(name, model) for name, model in base_models.items()]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(
            max_iter=1000, random_state=random_state, multi_class="multinomial",
        ),
        cv=5,
        n_jobs=-1,
    )


def main() -> None:
    config = load_config()
    random_state = config.get("random_state", 777)
    paths = config.get("paths", {})

    X_raw = pd.read_csv(paths.get("train_features", "X_train.csv"))
    y = pd.read_csv(paths.get("train_labels", "y_train.csv"))["label"].astype(int)
    X = preprocess(X_raw)
    sample_weight = make_sample_weights(y)

    logger.info("Feature shape: %s", X.shape)
    logger.info("Class distribution: %s", dict(y.value_counts().sort_index()))

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=random_state)

    base_models = _build_models(random_state)

    # Add stacking ensemble
    all_models = {**base_models}
    all_models["Stacking Ensemble"] = _build_stacking(base_models, random_state)

    results = []
    for name, model in all_models.items():
        logger.info("Evaluating %s ...", name)
        try:
            fit_params = {}
            # Only XGBoost and LightGBM support sample_weight in cross_validate params
            if hasattr(model, "sample_weight") or "XGBoost" in name or "LightGBM" in name:
                fit_params = {"sample_weight": sample_weight}

            scores = cross_validate(
                model, X, y, cv=cv,
                scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
                n_jobs=1,
                params=fit_params if fit_params else None,
            )

            acc = scores["test_accuracy"].mean()
            acc_std = scores["test_accuracy"].std()
            f1 = scores["test_macro_f1"].mean()
            f1_std = scores["test_macro_f1"].std()
            composite = 0.5 * acc + 0.5 * f1

            results.append({
                "model": name,
                "accuracy": round(acc, 4),
                "accuracy_std": round(acc_std, 4),
                "macro_f1": round(f1, 4),
                "macro_f1_std": round(f1_std, 4),
                "composite": round(composite, 4),
            })
            logger.info("  %s  acc=%.4f  f1=%.4f  composite=%.4f", name, acc, f1, composite)

        except Exception as e:
            logger.error("  %s failed: %s", name, e)

    # Print comparison table
    print("\n" + "=" * 75)
    print(f"{'Model':<25} {'Accuracy':>10} {'Macro F1':>10} {'Composite':>10}")
    print("-" * 75)
    for r in sorted(results, key=lambda x: x["composite"], reverse=True):
        print(f"{r['model']:<25} {r['accuracy']:>10.4f} {r['macro_f1']:>10.4f} {r['composite']:>10.4f}")
    print("=" * 75)

    Path("comparison_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    logger.info("Saved comparison_results.json")


if __name__ == "__main__":
    main()
