"""Utility functions shared across the project."""
import os
import json
import joblib
import numpy as np


TOX21_TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]

TASK_DESCRIPTIONS = {
    "NR-AR":        "Androgen Receptor (Nuclear Receptor)",
    "NR-AR-LBD":    "Androgen Receptor Ligand-Binding Domain",
    "NR-AhR":       "Aryl Hydrocarbon Receptor",
    "NR-Aromatase": "Aromatase Inhibition",
    "NR-ER":        "Estrogen Receptor Alpha",
    "NR-ER-LBD":    "Estrogen Receptor LBD",
    "NR-PPAR-gamma":"PPAR-gamma (Nuclear Receptor)",
    "SR-ARE":       "Antioxidant Response Element",
    "SR-ATAD5":     "ATAD5 (Genotoxicity)",
    "SR-HSE":       "Heat Shock Factor Response Element",
    "SR-MMP":       "Mitochondrial Membrane Potential",
    "SR-p53":       "p53 Tumor Suppressor Pathway",
}


def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)


def save_json(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def safe_roc_auc(y_true, y_score):
    """ROC-AUC that handles single-class edge case."""
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return roc_auc_score(y_true, y_score)
