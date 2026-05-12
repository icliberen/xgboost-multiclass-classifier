"""SHAP-based model explainability.

Generates feature importance plots using SHAP values and saves to plots/.

Usage:
    python explain.py
    python explain.py -m best_model.ubj
"""
import argparse, logging
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap, yaml
from xgboost import XGBClassifier
from preprocess import preprocess

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

def load_config():
    p = Path(__file__).parent / "config.yaml"
    return yaml.safe_load(open(p, encoding="utf-8")) if p.exists() else {}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", default="model.ubj")
    args = parser.parse_args()
    config = load_config()
    paths = config.get("paths", {})
    plots_dir = Path(paths.get("plots_dir", "plots"))
    plots_dir.mkdir(exist_ok=True)

    X = preprocess(pd.read_csv(paths.get("train_features", "X_train.csv")))
    model = XGBClassifier(); model.load_model(args.model)
    logger.info("Computing SHAP values ...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    names = ["Class 0", "Class 1", "Class 2"]

    shap.summary_plot(shap_values, X, class_names=names, show=False)
    plt.tight_layout(); plt.savefig(plots_dir / "shap_summary.png", dpi=150); plt.close()

    shap.summary_plot(shap_values, X, class_names=names, plot_type="bar", show=False)
    plt.tight_layout(); plt.savefig(plots_dir / "shap_bar.png", dpi=150); plt.close()

    for i, n in enumerate(names):
        shap.summary_plot(shap_values[i], X, show=False, title=f"SHAP — {n}")
        plt.tight_layout(); plt.savefig(plots_dir / f"shap_{n.lower().replace(' ','_')}.png", dpi=150); plt.close()

    mean_abs = np.abs(np.array(shap_values)).mean(axis=(0, 1))
    for feat in X.columns[np.argsort(mean_abs)[::-1][:4]]:
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(feat, shap_values[0], X, show=False, ax=ax)
        ax.set_title(f"SHAP Dependence — {feat} (Class 0)")
        plt.tight_layout(); plt.savefig(plots_dir / f"shap_dep_{feat}.png", dpi=150); plt.close()

    logger.info("All SHAP plots saved to %s/", plots_dir)

if __name__ == "__main__":
    main()
