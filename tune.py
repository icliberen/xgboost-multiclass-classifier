"""Hyperparameter optimization with Optuna.

Searches the XGBoost hyperparameter space using Bayesian optimization,
evaluating each trial with stratified 5-fold cross-validation. The best
parameters are printed and saved to best_params.json.

Usage:
    python tune.py                  # 100 trials (default)
    python tune.py --n-trials 200   # custom trial count
    python tune.py --timeout 300    # stop after 5 minutes
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from preprocess import preprocess
from train import make_sample_weights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_config() -> dict:
    config_path = Path(__file__).parent / "config.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def objective(trial: optuna.Trial, X: pd.DataFrame, y: pd.Series,
              sample_weight: np.ndarray, random_state: int) -> float:
    """Optuna objective: maximize composite (accuracy + macro-F1) / 2."""
    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.001, 1.0, log=True),
        "random_state": random_state,
        "n_jobs": -1,
    }

    model = XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    acc_scores = cross_val_score(
        model, X, y, cv=cv, scoring="accuracy",
        fit_params={"sample_weight": sample_weight},
    )
    f1_scores = cross_val_score(
        model, X, y, cv=cv, scoring="f1_macro",
        fit_params={"sample_weight": sample_weight},
    )

    composite = 0.5 * acc_scores.mean() + 0.5 * f1_scores.mean()
    return composite


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune XGBoost hyperparameters with Optuna")
    parser.add_argument("--n-trials", type=int, default=None, help="Number of Optuna trials")
    parser.add_argument("--timeout", type=int, default=None, help="Timeout in seconds")
    args = parser.parse_args()

    config = load_config()
    random_state = config.get("random_state", 777)
    tune_cfg = config.get("tuning", {})
    paths = config.get("paths", {})

    n_trials = args.n_trials or tune_cfg.get("n_trials", 100)
    timeout = args.timeout or tune_cfg.get("timeout", 600)

    X_raw = pd.read_csv(paths.get("train_features", "X_train.csv"))
    y = pd.read_csv(paths.get("train_labels", "y_train.csv"))["label"].astype(int)
    X = preprocess(X_raw)
    sample_weight = make_sample_weights(y)

    logger.info("Starting Optuna study: %d trials, %ds timeout", n_trials, timeout)
    logger.info("Feature shape: %s, Classes: %s", X.shape, sorted(y.unique()))

    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: objective(trial, X, y, sample_weight, random_state),
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True,
    )

    best = study.best_trial
    logger.info("Best composite score: %.4f", best.value)
    logger.info("Best parameters:")
    for k, v in best.params.items():
        logger.info("  %-20s = %s", k, v)

    output = {
        "best_composite_score": round(best.value, 4),
        "best_params": best.params,
        "n_trials_completed": len(study.trials),
    }
    Path("best_params.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    logger.info("Saved best_params.json")


if __name__ == "__main__":
    main()
