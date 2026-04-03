"""Load and preprocess the Tox21 dataset."""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .utils import TOX21_TASKS
from .feature_engineering import featurize_smiles_list


def load_tox21(data_dir: str = "data") -> pd.DataFrame:
    """
    Load Tox21 CSV. Accepts common filename variants.
    Expected columns: 'smiles' + 12 toxicity task columns.
    """
    candidates = [
        "tox21.csv", "tox21_10k_data_all.csv",
        "train.csv", "tox21_train.csv",
    ]
    for name in candidates:
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"Loaded {len(df)} rows from {path}")
            return _normalize_columns(df)

    # Refuse unknown CSVs to avoid accidentally loading ZINC or other datasets
    raise FileNotFoundError(
        f"No Tox21 CSV found in '{data_dir}'. "
        "Expected one of: tox21.csv, tox21_10k_data_all.csv, train.csv, tox21_train.csv. "
        "Download from https://www.kaggle.com/datasets/epicskills/tox21-dataset "
        "and place it in the data/ folder."
    )


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names."""
    df.columns = [c.strip() for c in df.columns]
    # Rename SMILES column variants
    for alias in ["Smiles", "SMILES", "canonical_smiles", "mol"]:
        if alias in df.columns:
            df = df.rename(columns={alias: "smiles"})
            break
    return df


def get_available_tasks(df: pd.DataFrame) -> list[str]:
    """Return Tox21 task columns present in the dataframe."""
    return [t for t in TOX21_TASKS if t in df.columns]


def build_feature_matrix(
    df: pd.DataFrame,
    morgan_radius: int = 2,
    morgan_bits: int = 2048,
    cache_path: str = "data/features.npz",
) -> tuple[np.ndarray, pd.DataFrame, list[int]]:
    """
    Featurize all valid SMILES in df.

    Returns
    -------
    X          : feature matrix (N_valid, n_features)
    df_valid   : rows of df that had parseable SMILES
    valid_idx  : original row indices
    """
    if os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}")
        npz = np.load(cache_path, allow_pickle=True)
        X = npz["X"]
        valid_idx = npz["valid_idx"].tolist()
        return X, df.iloc[valid_idx].reset_index(drop=True), valid_idx

    smiles = df["smiles"].tolist()
    X, valid_idx = featurize_smiles_list(
        smiles, morgan_radius=morgan_radius, morgan_bits=morgan_bits
    )
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.savez_compressed(cache_path, X=X, valid_idx=np.array(valid_idx))
    print(f"Saved features to {cache_path}")
    return X, df.iloc[valid_idx].reset_index(drop=True), valid_idx


def prepare_task_data(
    X: np.ndarray,
    df_valid: pd.DataFrame,
    task: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    For a single task: drop NaN labels, split train/test.

    Returns dict with X_train, X_test, y_train, y_test, n_positive, n_negative.
    """
    if task not in df_valid.columns:
        raise ValueError(f"Task '{task}' not in dataframe.")

    labels = df_valid[task].values
    mask = ~np.isnan(labels.astype(float))
    X_task = X[mask]
    y_task = labels[mask].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_task, y_task, test_size=test_size, random_state=random_state, stratify=y_task
    )
    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "n_positive": int(y_task.sum()),
        "n_negative": int((y_task == 0).sum()),
        "n_total": len(y_task),
    }
