"""Exploratory Data Analysis — generates distribution, correlation, and class-balance plots.

Usage:
    python eda.py
"""
import logging
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

def load_config():
    p = Path(__file__).parent / "config.yaml"
    return yaml.safe_load(open(p, encoding="utf-8")) if p.exists() else {}

def main():
    config = load_config()
    paths = config.get("paths", {})
    plots_dir = Path(paths.get("plots_dir", "plots"))
    plots_dir.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    X = pd.read_csv(paths.get("train_features", "X_train.csv"))
    y = pd.read_csv(paths.get("train_labels", "y_train.csv"))["label"].astype(int)
    df = X.copy(); df["label"] = y

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = y.value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color=sns.color_palette()[:3])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 20, str(v), ha="center", fontweight="bold")
    ax.set_xlabel("Class"); ax.set_ylabel("Count"); ax.set_title("Class Distribution")
    plt.tight_layout(); plt.savefig(plots_dir / "class_distribution.png", dpi=150); plt.close()
    logger.info("Saved class_distribution.png")

    # 2. Feature distributions per class
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, col in zip(axes.flat, ["x1", "x2", "x3", "x4"]):
        for cls in sorted(y.unique()):
            ax.hist(df.loc[df["label"] == cls, col], bins=40, alpha=0.5, label=f"Class {cls}")
        ax.set_title(f"{col} Distribution by Class"); ax.legend()
    plt.tight_layout(); plt.savefig(plots_dir / "feature_distributions.png", dpi=150); plt.close()
    logger.info("Saved feature_distributions.png")

    # 3. Correlation heatmap
    fig, ax = plt.subplots(figsize=(7, 6))
    corr = df[["x1", "x2", "x3", "x4", "label"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout(); plt.savefig(plots_dir / "correlation_heatmap.png", dpi=150); plt.close()
    logger.info("Saved correlation_heatmap.png")

    # 4. Pair plot (subsample for speed)
    logger.info("Generating pair plot (subsampled to 500) ...")
    sample = df.sample(n=min(500, len(df)), random_state=42)
    sample["label"] = sample["label"].astype(str)
    g = sns.pairplot(sample, hue="label", diag_kind="kde", corner=True, plot_kws={"alpha": 0.5, "s": 15})
    g.figure.suptitle("Feature Pair Plot", y=1.02)
    g.savefig(plots_dir / "pair_plot.png", dpi=120)
    plt.close()
    logger.info("Saved pair_plot.png")

    # 5. Box plots
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, col in zip(axes, ["x1", "x2", "x3", "x4"]):
        sns.boxplot(data=df, x="label", y=col, ax=ax, palette="muted")
        ax.set_title(f"{col} by Class")
    plt.tight_layout(); plt.savefig(plots_dir / "box_plots.png", dpi=150); plt.close()
    logger.info("Saved box_plots.png")

    # 6. Summary statistics
    stats = X.describe().T
    stats["missing"] = X.isnull().sum()
    stats["skew"] = X.skew()
    stats["kurtosis"] = X.kurtosis()
    stats.to_csv(plots_dir / "summary_statistics.csv")
    logger.info("Saved summary_statistics.csv")
    print("\nSummary Statistics:")
    print(stats.to_string())
    logger.info("All EDA outputs saved to %s/", plots_dir)

if __name__ == "__main__":
    main()
