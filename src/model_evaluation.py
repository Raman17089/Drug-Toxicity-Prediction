"""
model_evaluation.py
Generates all evaluation plots:
  - ROC curves (per model)
  - Confusion matrix
  - Feature importance bar chart
  - SHAP summary and waterfall plots
  - Molecular property distribution vs toxicity
Saves all figures to visualizations/
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for file saving
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.model_selection import train_test_split

VIZ_DIR = "visualizations"
os.makedirs(VIZ_DIR, exist_ok=True)

# ── Consistent styling ───────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f9f9f9",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.family": "DejaVu Sans",
    "font.size": 12,
})
PALETTE = ["#5B8DF5", "#F06543", "#43A66C", "#F5C842", "#9B59B6"]


def plot_roc_curves(
    pipelines: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_path: str = None,
):
    """Plot ROC curves for multiple fitted pipelines."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random classifier")

    for i, (name, pipeline) in enumerate(pipelines.items()):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], lw=2,
                label=f"{name}  (AUC = {roc_auc:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Toxicity Prediction Models")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    plt.tight_layout()

    path = save_path or os.path.join(VIZ_DIR, "roc_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] ROC curve saved → {path}")
    return path


def plot_confusion_matrix(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
    save_path: str = None,
):
    """Plot a styled confusion matrix."""
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Non-toxic", "Toxic"],
        yticklabels=["Non-toxic", "Toxic"],
        ax=ax, linewidths=0.5,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()

    path = save_path or os.path.join(VIZ_DIR, "confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Confusion matrix saved → {path}")
    return path


def plot_feature_importance(
    fi_df: pd.DataFrame,
    top_n: int = 20,
    model_name: str = "Model",
    save_path: str = None,
):
    """Bar chart of top-N most important features."""
    top = fi_df.head(top_n)
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(top["Feature"][::-1], top["Importance"][::-1],
                   color=PALETTE[0], alpha=0.85, edgecolor="white")
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Top {top_n} Molecular Descriptors — {model_name}")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    path = save_path or os.path.join(VIZ_DIR, "feature_importance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Feature importance plot saved → {path}")
    return path


def plot_descriptor_distributions(
    X: pd.DataFrame,
    y: pd.Series,
    descriptors: list = None,
    save_path: str = None,
):
    """
    KDE / boxplot of key descriptors split by toxic vs non-toxic.
    """
    if descriptors is None:
        # Pick the first few numeric RDKit descriptors
        descriptors = [c for c in X.columns if not c.startswith("Morgan_")][:9]

    n = len(descriptors)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 3.5))
    axes = axes.flatten()

    for i, desc in enumerate(descriptors):
        ax = axes[i]
        for label, color, name in [(0, PALETTE[0], "Non-toxic"),
                                   (1, PALETTE[1], "Toxic")]:
            data = X.loc[y == label, desc].dropna()
            if len(data) > 1:
                data.plot.kde(ax=ax, color=color, label=name, linewidth=2)
        ax.set_title(desc, fontsize=10)
        ax.set_xlabel("")
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Molecular Descriptor Distributions: Toxic vs Non-toxic",
                 fontsize=13, y=1.01)
    plt.tight_layout()

    path = save_path or os.path.join(VIZ_DIR, "descriptor_distributions.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Descriptor distributions saved → {path}")
    return path


def plot_shap_summary(
    pipeline,
    X_test: pd.DataFrame,
    model_name: str = "Model",
    max_display: int = 20,
    save_path: str = None,
):
    """SHAP beeswarm summary plot for the best model."""
    try:
        import shap
    except ImportError:
        print("[WARNING] SHAP not installed. pip install shap")
        return None

    clf = pipeline.named_steps["clf"]
    scaler = pipeline.named_steps["scaler"]
    X_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
    )

    # Use TreeExplainer for tree models
    try:
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_scaled)

        # For binary classifiers shap_values is a list [neg, pos]
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values
    except Exception:
        try:
            explainer = shap.Explainer(clf, X_scaled)
            shap_values = explainer(X_scaled)
            sv = shap_values.values
        except Exception as e:
            print(f"[WARNING] SHAP explainer failed: {e}")
            return None

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        sv, X_scaled,
        max_display=max_display,
        show=False,
        plot_type="dot",
    )
    plt.title(f"SHAP Feature Impact — {model_name}", fontsize=13, pad=12)
    plt.tight_layout()

    path = save_path or os.path.join(VIZ_DIR, "shap_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] SHAP summary saved → {path}")
    return path


def plot_correlation_heatmap(
    X: pd.DataFrame,
    top_n: int = 20,
    save_path: str = None,
):
    """Correlation heatmap of the top_n most-variance features."""
    # Select top features by variance
    variances = X.var().sort_values(ascending=False)
    top_cols = variances.head(top_n).index.tolist()
    corr = X[top_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, cmap="RdBu_r", center=0,
        annot=False, linewidths=0.3, ax=ax,
        vmin=-1, vmax=1,
    )
    ax.set_title(f"Descriptor Correlation Heatmap (top {top_n} features)", fontsize=13)
    plt.tight_layout()

    path = save_path or os.path.join(VIZ_DIR, "correlation_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Correlation heatmap saved → {path}")
    return path


def run_full_evaluation(pipeline, best_name, X, y, X_test, y_test, fi_df):
    """Run all plots in sequence."""
    print("\n[INFO] Generating evaluation visualizations ...")
    paths = {}
    paths["roc"] = plot_roc_curves({best_name: pipeline}, X_test, y_test)
    paths["cm"] = plot_confusion_matrix(pipeline, X_test, y_test, best_name)
    paths["fi"] = plot_feature_importance(fi_df, model_name=best_name)
    paths["dist"] = plot_descriptor_distributions(X, y)
    paths["shap"] = plot_shap_summary(pipeline, X_test, best_name)
    paths["corr"] = plot_correlation_heatmap(X)
    return paths


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from data_processing import load_tox21_via_deepchem, build_feature_matrix
    from model_training import build_models, cross_validate_models, train_best_model, get_feature_importances

    df = load_tox21_via_deepchem()
    X, y, feature_cols = build_feature_matrix(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    models = build_models(y_train)
    cv = cross_validate_models(models, X_train, y_train, cv_folds=3)
    best_name, pipeline = train_best_model(models, cv, X_train, y_train)
    fi_df = get_feature_importances(pipeline, list(X.columns))

    run_full_evaluation(pipeline, best_name, X, y, X_test, y_test, fi_df)
    print("\n✅ All visualizations saved to visualizations/")
