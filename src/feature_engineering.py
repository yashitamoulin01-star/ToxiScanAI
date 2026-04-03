"""
Molecular featurization: Morgan fingerprints + RDKit 2D descriptors.
"""
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    from rdkit.ML.Descriptors import MoleculeDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("WARNING: RDKit not available. Install with: pip install rdkit-pypi")


# ── Curated descriptor list (avoids NaN-prone exotic ones) ────────────────────
DESCRIPTOR_NAMES = [
    "MolWt", "ExactMolWt", "HeavyAtomMolWt",
    "NumHAcceptors", "NumHDonors", "NumRotatableBonds",
    "NumAromaticRings", "NumAliphaticRings", "NumSaturatedRings",
    "NumHeteroatoms", "NumRadicalElectrons", "NumValenceElectrons",
    "RingCount", "FractionCSP3",
    "MolLogP", "MolMR", "TPSA",
    "MaxPartialCharge", "MinPartialCharge",
    "MaxAbsPartialCharge", "MinAbsPartialCharge",
    "LabuteASA",
    "BalabanJ", "BertzCT", "Chi0", "Chi0n", "Chi0v",
    "Chi1", "Chi1n", "Chi1v", "Chi2n", "Chi2v",
    "Chi3n", "Chi3v", "Chi4n", "Chi4v",
    "HallKierAlpha", "Kappa1", "Kappa2", "Kappa3",
    "Ipc",
    "PEOE_VSA1","PEOE_VSA2","PEOE_VSA3","PEOE_VSA4","PEOE_VSA5",
    "PEOE_VSA6","PEOE_VSA7","PEOE_VSA8","PEOE_VSA9","PEOE_VSA10",
    "SMR_VSA1","SMR_VSA2","SMR_VSA3","SMR_VSA4","SMR_VSA5",
    "SMR_VSA6","SMR_VSA7","SMR_VSA8","SMR_VSA9","SMR_VSA10",
    "SlogP_VSA1","SlogP_VSA2","SlogP_VSA3","SlogP_VSA4","SlogP_VSA5",
    "SlogP_VSA6","SlogP_VSA7","SlogP_VSA8","SlogP_VSA9","SlogP_VSA10",
    "EState_VSA1","EState_VSA2","EState_VSA3","EState_VSA4","EState_VSA5",
    "EState_VSA6","EState_VSA7","EState_VSA8","EState_VSA9","EState_VSA10",
    "VSA_EState1","VSA_EState2","VSA_EState3","VSA_EState4","VSA_EState5",
    "VSA_EState6","VSA_EState7","VSA_EState8","VSA_EState9","VSA_EState10",
    "NHOHCount", "NOCount",
    "NumAromaticCarbocycles","NumAromaticHeterocycles",
    "NumAliphaticCarbocycles","NumAliphaticHeterocycles",
    "NumSaturatedCarbocycles","NumSaturatedHeterocycles",
    "qed",
]

# Filter to only descriptors actually defined in rdkit
if RDKIT_AVAILABLE:
    _all_desc = {name for name, _ in Descriptors.descList}
    DESCRIPTOR_NAMES = [n for n in DESCRIPTOR_NAMES if n in _all_desc]


def smiles_to_mol(smiles: str):
    """Parse SMILES → RDKit Mol, return None on failure."""
    if not RDKIT_AVAILABLE or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    return mol


def mol_to_morgan_fp(mol, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Compute Morgan (ECFP) fingerprint as bit vector."""
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    return np.array(fp, dtype=np.float32)


def mol_to_descriptors(mol) -> np.ndarray:
    """Compute curated RDKit 2D molecular descriptors."""
    if mol is None:
        return np.full(len(DESCRIPTOR_NAMES), np.nan, dtype=np.float32)
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(DESCRIPTOR_NAMES)
    values = calc.CalcDescriptors(mol)
    return np.array(values, dtype=np.float32)


def featurize_smiles_list(
    smiles_list,
    morgan_radius: int = 2,
    morgan_bits: int = 2048,
    include_descriptors: bool = True,
    verbose: bool = True,
) -> tuple[np.ndarray, list[int]]:
    """
    Convert a list of SMILES strings into a feature matrix.

    Returns
    -------
    X : np.ndarray  shape (N, n_features)
    valid_idx : list[int]  indices where SMILES parsed successfully
    """
    fps, descs, valid_idx = [], [], []

    iterator = tqdm(smiles_list, desc="Featurizing molecules") if verbose else smiles_list

    for i, smi in enumerate(iterator):
        mol = smiles_to_mol(smi)
        if mol is None:
            continue
        fps.append(mol_to_morgan_fp(mol, radius=morgan_radius, n_bits=morgan_bits))
        if include_descriptors:
            descs.append(mol_to_descriptors(mol))
        valid_idx.append(i)

    if not fps:
        raise ValueError("No valid molecules found in input.")

    X_fp = np.vstack(fps)

    if include_descriptors and descs:
        X_desc = np.vstack(descs)
        # Replace NaN/Inf with 0
        X_desc = np.nan_to_num(X_desc, nan=0.0, posinf=0.0, neginf=0.0)
        X = np.hstack([X_fp, X_desc])
    else:
        X = X_fp

    return X, valid_idx


def get_feature_names(morgan_bits: int = 2048) -> list[str]:
    """Return feature names matching featurize_smiles_list output."""
    fp_names = [f"Morgan_{i}" for i in range(morgan_bits)]
    desc_names = list(DESCRIPTOR_NAMES)
    return fp_names + desc_names


def featurize_single(smiles: str, morgan_radius: int = 2, morgan_bits: int = 2048) -> np.ndarray:
    """Featurize a single SMILES string. Returns 1-D array."""
    mol = smiles_to_mol(smiles)
    fp = mol_to_morgan_fp(mol, radius=morgan_radius, n_bits=morgan_bits)
    desc = mol_to_descriptors(mol)
    desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate([fp, desc])
