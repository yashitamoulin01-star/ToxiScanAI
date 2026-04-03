"""
Visualizations: SHAP feature importance, ROC curves, property distributions.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from .feature_engineering import DESCRIPTOR_NAMES, get_feature_names
from .utils import TOX21_TASKS, TASK_DESCRIPTIONS

PLOT_DIR = "outputs/plots"


def _save(fig, name: str):
    os.makedirs(PLOT_DIR, exist_ok=True)
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


# ── 1. ROC Curve ──────────────────────────────────────────────────────────────
def plot_roc_curves(all_task_results: dict, task_data_map: dict):
    from sklearn.metrics import roc_curve, auc

    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    axes = axes.flatten()
    tasks = list(all_task_results.keys())

    for i, task in enumerate(tasks):
        ax = axes[i]
        res = all_task_results[task]
        y_test = task_data_map[task]["y_test"]

        for model_name, color in [("RandomForest","#2196F3"), ("XGBoost","#FF5722"), ("MLP","#4CAF50")]:
            if model_name not in res:
                continue
            y_prob = res[model_name]["y_prob"]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc_val = res[model_name].get("roc_auc", 0)
            ax.plot(fpr, tpr, color=color, lw=1.5, label=f"{model_name} ({auc_val:.2f})")

        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(task, fontsize=9, fontweight="bold")
        ax.set_xlabel("FPR", fontsize=7)
        ax.set_ylabel("TPR", fontsize=7)
        ax.legend(fontsize=6)
        ax.tick_params(labelsize=7)

    for j in range(len(tasks), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("ROC Curves — All Tox21 Tasks", fontsize=14, fontweight="bold")
    plt.tight_layout()
    return _save(fig, "roc_curves.png")


# ── 2. Summary Heatmap ────────────────────────────────────────────────────────
def plot_auc_heatmap(summary_df: pd.DataFrame):
    pivot = summary_df.pivot(index="task", columns="model", values="roc_auc")

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(
        pivot, annot=True, fmt=".3f", cmap="YlOrRd",
        vmin=0.5, vmax=1.0, linewidths=0.5, ax=ax,
    )
    ax.set_title("ROC-AUC Heatmap — Tox21 Tasks × Models", fontsize=13, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Toxicity Endpoint")
    plt.tight_layout()
    return _save(fig, "auc_heatmap.png")


# ── 3. SHAP Feature Importance ────────────────────────────────────────────────
def plot_shap_importance(model, X_train: np.ndarray, task: str, top_n: int = 20, morgan_bits: int = 2048):
    if not SHAP_AVAILABLE:
        print("SHAP not available — skipping.")
        return None

    feature_names = get_feature_names(morgan_bits)

    # Use TreeExplainer for RF/XGB, KernelExplainer otherwise
    try:
        explainer = shap.TreeExplainer(model)
        # Sample for speed
        sample = X_train[:500] if len(X_train) > 500 else X_train
        shap_values = explainer.shap_values(sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # class 1 (toxic)
    except Exception:
        try:
            background = shap.sample(X_train, 100)
            explainer = shap.KernelExplainer(model.predict_proba, background)
            sample = X_train[:50]
            shap_values = explainer.shap_values(sample)[1]
        except Exception as e:
            print(f"SHAP failed for {task}: {e}")
            return None

    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:top_n]
    top_names = [feature_names[i] if i < len(feature_names) else f"feat_{i}" for i in top_idx]
    top_vals = mean_abs[top_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#E53935" if "Morgan" not in n else "#1E88E5" for n in top_names]
    ax.barh(range(top_n), top_vals[::-1], color=colors[::-1])
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_names[::-1], fontsize=8)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Top {top_n} Features — {task}\n(red=descriptor, blue=fingerprint bit)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    path = _save(fig, f"shap_{task.replace('-', '_')}.png")

    # Summary beeswarm
    try:
        shap.summary_plot(
            shap_values[:, top_idx], sample[:, top_idx],
            feature_names=top_names, show=False, max_display=top_n,
        )
        _save(plt.gcf(), f"shap_beeswarm_{task.replace('-', '_')}.png")
    except Exception:
        pass

    return path


# ── 4. Class Imbalance Bar Chart ──────────────────────────────────────────────
def plot_class_distribution(task_data_map: dict):
    tasks, positives, negatives = [], [], []
    for task, data in task_data_map.items():
        tasks.append(task)
        positives.append(data["n_positive"])
        negatives.append(data["n_negative"])

    x = np.arange(len(tasks))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - 0.2, negatives, 0.4, label="Non-toxic (0)", color="#42A5F5")
    ax.bar(x + 0.2, positives, 0.4, label="Toxic (1)", color="#EF5350")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Number of compounds")
    ax.set_title("Class Distribution per Tox21 Endpoint", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    return _save(fig, "class_distribution.png")


# ── 5. Descriptor Correlation Heatmap ─────────────────────────────────────────
def plot_descriptor_correlation(df_valid: pd.DataFrame):
    key_descriptors = [
        "MolWt", "MolLogP", "TPSA", "NumHAcceptors", "NumHDonors",
        "NumRotatableBonds", "NumAromaticRings", "RingCount",
        "FractionCSP3", "NumHeteroatoms",
    ]
    cols = [c for c in key_descriptors if c in df_valid.columns]
    if len(cols) < 3:
        return None

    corr = df_valid[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                linewidths=0.5, ax=ax)
    ax.set_title("Molecular Descriptor Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _save(fig, "descriptor_correlation.png")


# ── 6. Molecular Property Distributions ───────────────────────────────────────
def plot_property_distributions(df_valid: pd.DataFrame, task: str = "NR-AhR"):
    """Box plots of key molecular properties split by toxic/non-toxic."""
    props = ["MolWt", "MolLogP", "TPSA", "NumAromaticRings", "NumHDonors", "NumHAcceptors"]
    available = [p for p in props if p in df_valid.columns and task in df_valid.columns]
    if not available:
        return None

    df_plot = df_valid[available + [task]].dropna(subset=[task])
    df_plot[task] = df_plot[task].astype(int).map({0: "Non-toxic", 1: "Toxic"})

    n_props = len(available)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    palette = {"Non-toxic": "#42A5F5", "Toxic": "#EF5350"}
    for i, prop in enumerate(available[:6]):
        sns.boxplot(data=df_plot, x=task, y=prop, palette=palette, ax=axes[i])
        axes[i].set_title(prop, fontweight="bold")
        axes[i].set_xlabel("")

    for j in range(n_props, 6):
        axes[j].set_visible(False)

    fig.suptitle(f"Molecular Properties vs Toxicity ({task})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return _save(fig, f"property_distribution_{task.replace('-', '_')}.png")
