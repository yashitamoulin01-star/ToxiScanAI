"""
main.py — Full pipeline: load data → featurize → train → evaluate → visualize.
Uses Tox21 (primary) + ZINC250k (secondary for feature augmentation & visualization).
Run: python main.py
"""
import os
import numpy as np
import pandas as pd

from src.data_processing import load_tox21, build_feature_matrix, prepare_task_data, get_available_tasks
from src.models import train_all_models, build_summary_df
from src.visualization import (
    plot_roc_curves, plot_auc_heatmap, plot_class_distribution,
    plot_shap_importance, plot_descriptor_correlation, plot_property_distributions,
)
from src.zinc_integration import (
    load_zinc250k, augment_tox21_with_zinc_properties, plot_zinc_vs_tox21_distributions,
)
from src.utils import save_model, TOX21_TASKS, TASK_DESCRIPTIONS
from src.feature_engineering import DESCRIPTOR_NAMES

OUTPUT_DIR = "outputs"
MODEL_DIR  = os.path.join(OUTPUT_DIR, "models")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── 1. Load datasets ──────────────────────────────────────────────────────
    print("\n[1/6] Loading Tox21 dataset (primary)...")
    df = load_tox21("data")
    available_tasks = get_available_tasks(df)
    print(f"Tasks found: {available_tasks}")

    print("\n[2/6] Loading ZINC250k dataset (secondary)...")
    zinc_df = None
    try:
        zinc_df = load_zinc250k("data")
        # Augment Tox21 with QED/SAS from ZINC computation
        df = augment_tox21_with_zinc_properties(df, zinc_df)
        print(f"  ZINC250k loaded: {len(zinc_df)} molecules")
    except FileNotFoundError as e:
        print(f"  WARNING: {e}")
        print("  Continuing without ZINC250k...")

    # Attach RDKit descriptors to df for visualization
    from rdkit import Chem
    from rdkit.ML.Descriptors import MoleculeDescriptors
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(DESCRIPTOR_NAMES)

    def compute_desc(smi):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol:
                return pd.Series(calc.CalcDescriptors(mol), index=DESCRIPTOR_NAMES)
        except Exception:
            pass
        return pd.Series([np.nan] * len(DESCRIPTOR_NAMES), index=DESCRIPTOR_NAMES)

    print("\nComputing RDKit descriptors for visualization...")
    desc_df = df["smiles"].apply(compute_desc)
    df_enriched = pd.concat([df, desc_df], axis=1)

    # ── 3. Featurize ──────────────────────────────────────────────────────────
    print("\n[3/6] Featurizing molecules (Morgan fingerprints + RDKit descriptors)...")
    X, df_valid, valid_idx = build_feature_matrix(df, cache_path="data/features.npz")
    print(f"Feature matrix shape: {X.shape}  ({X.shape[1]} features per molecule)")

    # ── 4. Per-task train/test splits ─────────────────────────────────────────
    print("\n[4/6] Preparing per-task train/test splits...")
    task_data_map = {}
    for task in available_tasks:
        try:
            task_data_map[task] = prepare_task_data(X, df_valid, task)
            d = task_data_map[task]
            print(
                f"  {task:20s} {d['n_total']:5d} samples | "
                f"{d['n_positive']:4d} toxic ({100*d['n_positive']/d['n_total']:.1f}%)"
            )
        except Exception as e:
            print(f"  Skipping {task}: {e}")

    # ── 5. Train models ───────────────────────────────────────────────────────
    print("\n[5/6] Training models (RF + XGBoost + MLP) per task...")
    all_task_results = {}
    for task in task_data_map:
        print(f"\n--- {task} | {TASK_DESCRIPTIONS.get(task, '')} ---")
        try:
            results = train_all_models(task_data_map[task], task_name=task)
            all_task_results[task] = results

            best_name  = results["best"]
            best_model = results[best_name]["model_obj"]
            model_path = os.path.join(MODEL_DIR, f"{task.replace('-', '_')}_{best_name}.pkl")
            save_model(best_model, model_path)
        except Exception as e:
            print(f"  ERROR: {e}")

    summary_df = build_summary_df(all_task_results)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "model_summary.csv"), index=False)
    print(f"\nROC-AUC Summary:\n{summary_df.pivot(index='task', columns='model', values='roc_auc').to_string()}")

    # ── 6. Visualizations ─────────────────────────────────────────────────────
    print("\n[6/6] Generating visualizations...")

    plot_class_distribution(task_data_map)
    plot_roc_curves(all_task_results, task_data_map)
    plot_auc_heatmap(summary_df)

    primary_task = "NR-AhR" if "NR-AhR" in task_data_map else list(task_data_map.keys())[0]

    desc_cols = [c for c in DESCRIPTOR_NAMES if c in df_enriched.columns]
    if desc_cols and primary_task in df_enriched.columns:
        plot_property_distributions(df_enriched, task=primary_task)
        plot_descriptor_correlation(df_enriched)

    # SHAP feature importance (best model for primary task)
    if primary_task in all_task_results:
        res        = all_task_results[primary_task]
        best_name  = res["best"]
        best_model = res[best_name]["model_obj"]
        shap_model = best_model
        if hasattr(best_model, "named_steps"):
            shap_model = best_model.named_steps.get("mlp", best_model)
        plot_shap_importance(shap_model, task_data_map[primary_task]["X_train"], primary_task)

    # ZINC250k vs Tox21 chemical space comparison
    if zinc_df is not None:
        print("Plotting ZINC250k vs Tox21 chemical space comparison...")
        plot_zinc_vs_tox21_distributions(zinc_df, df_enriched)

    print("\n✓ Done!")
    print(f"  Models saved to:  {MODEL_DIR}/")
    print(f"  Plots saved to:   {OUTPUT_DIR}/plots/")
    print(f"  Summary CSV:      {OUTPUT_DIR}/model_summary.csv")
    print("\n  Launch UI: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
