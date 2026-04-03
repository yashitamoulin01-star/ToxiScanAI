"""
Train and evaluate ML models for each Tox21 toxicity task.
Models: Random Forest, XGBoost, MLP (Neural Network).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight  # kept for potential future use
import xgboost as xgb

from .utils import safe_roc_auc


def get_class_weight(y_train: np.ndarray) -> float:
    """Compute scale_pos_weight for XGBoost (ratio of negatives to positives)."""
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    return n_neg / max(n_pos, 1)


def train_random_forest(X_train, y_train, n_estimators: int = 200, random_state: int = 42):
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        max_features="sqrt",
        n_jobs=-1,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)
    return clf


def train_xgboost(X_train, y_train, random_state: int = 42):
    spw = get_class_weight(y_train)
    clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
        verbosity=0,
    )
    clf.fit(X_train, y_train)
    return clf


def train_mlp(X_train, y_train, random_state: int = 42):
    from imblearn.over_sampling import SMOTE
    try:
        sm = SMOTE(random_state=random_state, k_neighbors=min(5, (y_train == 1).sum() - 1))
        X_res, y_res = sm.fit_resample(X_train, y_train)
    except Exception:
        X_res, y_res = X_train, y_train

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(512, 256, 128),
            activation="relu",
            solver="adam",
            max_iter=100,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=random_state,
        )),
    ])
    pipe.fit(X_res, y_res)
    return pipe


def evaluate_model(model, X_test, y_test, model_name: str = "") -> dict:
    """Return dict of evaluation metrics."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    auc = safe_roc_auc(y_test, y_prob)
    ap  = average_precision_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else float("nan")

    return {
        "model": model_name,
        "roc_auc": round(auc, 4) if not np.isnan(auc) else None,
        "avg_precision": round(ap, 4) if not np.isnan(ap) else None,
        "report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


def train_all_models(task_data: dict, task_name: str = "") -> dict:
    """
    Train RF, XGBoost, MLP on a single task. Return best model + all results.
    """
    X_train = task_data["X_train"]
    X_test  = task_data["X_test"]
    y_train = task_data["y_train"]
    y_test  = task_data["y_test"]

    results = {}

    print(f"  Training Random Forest...")
    rf = train_random_forest(X_train, y_train)
    results["RandomForest"] = evaluate_model(rf, X_test, y_test, "RandomForest")
    results["RandomForest"]["model_obj"] = rf

    print(f"  Training XGBoost...")
    xgb_model = train_xgboost(X_train, y_train)
    results["XGBoost"] = evaluate_model(xgb_model, X_test, y_test, "XGBoost")
    results["XGBoost"]["model_obj"] = xgb_model

    print(f"  Training MLP...")
    try:
        mlp = train_mlp(X_train, y_train)
        results["MLP"] = evaluate_model(mlp, X_test, y_test, "MLP")
        results["MLP"]["model_obj"] = mlp
    except Exception as e:
        print(f"  MLP failed: {e}")

    # Pick best by ROC-AUC
    best_name = max(
        (k for k in results if results[k].get("roc_auc") is not None),
        key=lambda k: results[k]["roc_auc"],
        default="XGBoost",
    )
    results["best"] = best_name

    aucs = {k: results[k].get("roc_auc") for k in results if k != "best" and "roc_auc" in results[k]}
    print(f"  ROC-AUCs: {aucs}  → best: {best_name}")

    return results


def build_summary_df(all_task_results: dict) -> pd.DataFrame:
    """Summarize ROC-AUC scores across tasks and models."""
    rows = []
    for task, res in all_task_results.items():
        for model_name in ["RandomForest", "XGBoost", "MLP"]:
            if model_name in res:
                rows.append({
                    "task": task,
                    "model": model_name,
                    "roc_auc": res[model_name].get("roc_auc"),
                    "avg_precision": res[model_name].get("avg_precision"),
                    "best": res.get("best") == model_name,
                })
    return pd.DataFrame(rows)
