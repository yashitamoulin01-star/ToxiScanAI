"""
ZINC250k integration: use ZINC molecular properties (logP, QED, SAS)
to enrich Tox21 molecules via similarity-based lookup or direct computation.

Since ZINC250k has no toxicity labels, it is used for:
1. Feature augmentation — compute logP/QED/SAS for Tox21 molecules directly
2. Chemical space visualization — compare Tox21 vs ZINC property distributions
3. Scaler fitting — fit StandardScaler on larger ZINC dataset for better normalization
"""
import os
import numpy as np
import pandas as pd
from tqdm import tqdm


ZINC_COLUMNS_MAP = {
    # common column name variants in ZINC250k CSVs
    "smiles":  ["smiles", "SMILES", "Smiles"],
    "logP":    ["logP", "logp", "MolLogP", "log_p"],
    "qed":     ["qed", "QED", "drug_likeness"],
    "SAS":     ["SAS", "sas", "sa_score", "sascore", "synthetic_accessibility"],
}


def load_zinc250k(data_dir: str = "data") -> pd.DataFrame:
    """Load ZINC250k CSV. Accepts common filename variants."""
    candidates = [
        "zinc250k.csv", "250k_rndm_zinc_drugs_clean_3.csv",
        "zinc_250k.csv", "ZINC250k.csv", "zinc.csv",
    ]
    for name in candidates:
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"Loaded ZINC250k: {len(df)} rows from {path}")
            return _normalize_zinc_columns(df)

    # Try any CSV that isn't tox21
    csvs = [
        f for f in os.listdir(data_dir)
        if f.endswith(".csv") and "tox21" not in f.lower()
    ]
    if csvs:
        path = os.path.join(data_dir, csvs[0])
        df = pd.read_csv(path)
        print(f"Loaded ZINC250k: {len(df)} rows from {path}")
        return _normalize_zinc_columns(df)

    raise FileNotFoundError(
        f"No ZINC250k CSV found in '{data_dir}'. "
        "Download from https://www.kaggle.com/datasets/basu369victor/zinc250k "
        "and place the CSV in data/"
    )


def _normalize_zinc_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to: smiles, logP, qed, SAS."""
    df.columns = [c.strip() for c in df.columns]
    for std_name, aliases in ZINC_COLUMNS_MAP.items():
        for alias in aliases:
            if alias in df.columns and std_name not in df.columns:
                df = df.rename(columns={alias: std_name})
                break
    return df


def compute_qed_sas_for_smiles(smiles_list: list) -> pd.DataFrame:
    """
    Compute QED and SAS directly for a list of SMILES (e.g. Tox21 molecules).
    This bypasses the need to look up ZINC250k.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import QED
        from rdkit.Chem.Descriptors import MolLogP
        try:
            from rdkit.Chem import RDConfig
            import sys, os
            sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
            import sascorer
            HAS_SAS = True
        except Exception:
            HAS_SAS = False
    except ImportError:
        print("RDKit not available — skipping QED/SAS computation.")
        return pd.DataFrame()

    results = []
    for smi in tqdm(smiles_list, desc="Computing QED/SAS"):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                results.append({"smiles": smi, "qed": np.nan, "SAS": np.nan})
                continue
            qed_val = QED.qed(mol)
            sas_val = sascorer.calculateScore(mol) if HAS_SAS else np.nan
            results.append({"smiles": smi, "qed": qed_val, "SAS": sas_val})
        except Exception:
            results.append({"smiles": smi, "qed": np.nan, "SAS": np.nan})

    return pd.DataFrame(results)


def get_zinc_property_features(zinc_df: pd.DataFrame) -> pd.DataFrame:
    """Extract the three key ZINC features: logP, QED, SAS."""
    cols = [c for c in ["logP", "qed", "SAS"] if c in zinc_df.columns]
    if not cols:
        print("WARNING: logP/qed/SAS columns not found in ZINC dataset.")
        return pd.DataFrame()
    return zinc_df[["smiles"] + cols].dropna(subset=cols)


def augment_tox21_with_zinc_properties(
    tox21_df: pd.DataFrame,
    zinc_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add logP, QED, SAS columns to Tox21 dataframe by:
    1. Direct computation via RDKit (preferred — always works)
    2. Fallback: ZINC lookup by exact SMILES match
    """
    print("Augmenting Tox21 with ZINC-style properties (logP, QED, SAS)...")

    smiles_list = tox21_df["smiles"].tolist()

    # Try direct RDKit computation first
    computed = compute_qed_sas_for_smiles(smiles_list)
    if not computed.empty and computed["qed"].notna().sum() > 0:
        # logP is already in RDKit descriptors, but add qed & SAS
        tox21_df = tox21_df.copy()
        tox21_df["qed_zinc"] = computed["qed"].values
        tox21_df["SAS_zinc"] = computed["SAS"].values
        n_valid = computed["qed"].notna().sum()
        print(f"  Computed QED for {n_valid}/{len(smiles_list)} molecules.")
        return tox21_df

    # Fallback: SMILES lookup from ZINC
    zinc_props = get_zinc_property_features(zinc_df)
    if zinc_props.empty:
        return tox21_df

    zinc_lookup = zinc_props.set_index("smiles")
    for col in ["logP", "qed", "SAS"]:
        if col in zinc_lookup.columns:
            tox21_df[f"{col}_zinc"] = tox21_df["smiles"].map(zinc_lookup[col])

    matched = tox21_df["qed_zinc"].notna().sum() if "qed_zinc" in tox21_df.columns else 0
    print(f"  Matched {matched}/{len(tox21_df)} Tox21 molecules in ZINC250k.")
    return tox21_df


def plot_zinc_vs_tox21_distributions(
    zinc_df: pd.DataFrame,
    tox21_df: pd.DataFrame,
    output_dir: str = "outputs/plots",
):
    """Compare chemical space: ZINC250k vs Tox21."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    os.makedirs(output_dir, exist_ok=True)

    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors

        def get_props(smiles_series, label, n=2000):
            rows = []
            for smi in smiles_series.dropna().sample(min(n, len(smiles_series)), random_state=42):
                try:
                    mol = Chem.MolFromSmiles(smi)
                    if mol:
                        rows.append({
                            "Dataset": label,
                            "MolWt": Descriptors.MolWt(mol),
                            "LogP": Descriptors.MolLogP(mol),
                            "TPSA": Descriptors.TPSA(mol),
                            "NumHDonors": Descriptors.NumHDonors(mol),
                            "NumHAcceptors": Descriptors.NumHAcceptors(mol),
                        })
                except Exception:
                    pass
            return pd.DataFrame(rows)

        df_zinc_props  = get_props(zinc_df["smiles"],  "ZINC250k")
        df_tox21_props = get_props(tox21_df["smiles"], "Tox21")
        combined = pd.concat([df_zinc_props, df_tox21_props], ignore_index=True)

        props = ["MolWt", "LogP", "TPSA", "NumHDonors", "NumHAcceptors"]
        fig, axes = plt.subplots(1, len(props), figsize=(20, 4))
        palette = {"ZINC250k": "#42A5F5", "Tox21": "#EF5350"}

        for ax, prop in zip(axes, props):
            sns.kdeplot(data=combined, x=prop, hue="Dataset", ax=ax,
                        fill=True, alpha=0.4, palette=palette)
            ax.set_title(prop, fontweight="bold")
            ax.set_xlabel("")

        fig.suptitle("Chemical Space: ZINC250k vs Tox21", fontsize=14, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(output_dir, "zinc_vs_tox21_distribution.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")
        return path

    except Exception as e:
        print(f"ZINC distribution plot failed: {e}")
        return None
