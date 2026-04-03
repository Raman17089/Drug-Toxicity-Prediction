"""
data_processing.py
Loads the Tox21 dataset (via DeepChem) and computes RDKit molecular descriptors.
Saves processed features to data/processed/tox21_features.csv
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

# RDKit imports
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
    from rdkit.ML.Descriptors import MoleculeDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    print("[WARNING] RDKit not installed. Run: conda install -c conda-forge rdkit")
    RDKIT_AVAILABLE = False


# ── Tox21 target columns ────────────────────────────────────────────────────
TOX21_TARGETS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER",
    "NR-ER-LBD", "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5",
    "SR-HSE", "SR-MMP", "SR-p53"
]


# ── Descriptor names we will compute ────────────────────────────────────────
DESCRIPTOR_NAMES = [
    "MolWt", "HeavyAtomCount", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "NumAromaticRings", "NumSaturatedRings",
    "NumAliphaticRings", "RingCount", "TPSA",
    "MolLogP", "MolMR", "FractionCSP3",
    "NumHeteroatoms", "NumValenceElectrons",
    "MaxAbsPartialCharge", "MinAbsPartialCharge",
    "NHOHCount", "NOCount",
    "BalabanJ", "BertzCT", "Chi0", "Chi0n", "Chi0v",
    "Chi1", "Chi1n", "Chi1v", "Chi2n", "Chi2v",
    "HallKierAlpha", "Ipc", "Kappa1", "Kappa2", "Kappa3",
    "LabuteASA", "PEOE_VSA1", "PEOE_VSA2", "PEOE_VSA3",
    "SMR_VSA1", "SMR_VSA2", "SlogP_VSA1",
    "EState_VSA1", "EState_VSA2",
]


def compute_descriptors(smiles: str) -> dict | None:
    """Compute RDKit descriptors for a single SMILES string."""
    if not RDKIT_AVAILABLE:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    desc = {}
    # Compute each descriptor safely
    for name in DESCRIPTOR_NAMES:
        try:
            fn = getattr(Descriptors, name, None)
            if fn is not None:
                val = fn(mol)
                desc[name] = float(val) if val is not None else np.nan
            else:
                desc[name] = np.nan
        except Exception:
            desc[name] = np.nan

    # Morgan fingerprint bits (radius=2, 128 bits) as extra features
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=128)
        for i, bit in enumerate(fp):
            desc[f"Morgan_{i}"] = int(bit)
    except Exception:
        for i in range(128):
            desc[f"Morgan_{i}"] = np.nan

    return desc


def load_tox21_data(data_path: str = "data/raw/tox21.csv") -> pd.DataFrame:
    """Load Tox21 directly from raw CSV."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Tox21 data not found at {data_path}")
    print(f"[INFO] Loading Tox21 from {data_path} ...")
    df = pd.read_csv(data_path)
    print(f"[INFO] Loaded {len(df)} rows from Tox21.")
    return df


def load_zinc_data(data_path: str = "data/raw/250k_rndm_zinc_drugs_clean_3.csv", sample_size: int = 5000) -> pd.DataFrame:
    """Load a subset of ZINC250k for feature augmentation and prediction."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"ZINC data not found at {data_path}")
    print(f"[INFO] Loading {sample_size} samples from ZINC ...")
    # Read just what we need to speed up
    df = pd.read_csv(data_path)
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    print(f"[INFO] Loaded {len(df)} rows from ZINC.")
    return df


def build_feature_matrix(
    df: pd.DataFrame,
    save_path: str = "data/processed/tox21_features.csv",
    target_col: str = "SR-ARE",
) -> tuple[pd.DataFrame, pd.Series, list]:
    """
    Compute descriptors for all molecules, return (X, y).
    Also saves the full feature matrix to CSV.
    """
    if not RDKIT_AVAILABLE:
        raise RuntimeError("RDKit is required. Install with: conda install -c conda-forge rdkit")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print(f"[INFO] Computing descriptors for {len(df)} molecules ...")
    records = []
    valid_indices = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Descriptors"):
        desc = compute_descriptors(row["smiles"])
        if desc is not None:
            records.append(desc)
            valid_indices.append(idx)

    feat_df = pd.DataFrame(records, index=valid_indices)

    # Attach labels
    for task in TOX21_TARGETS:
        if task in df.columns:
            feat_df[task] = df.loc[valid_indices, task].values

    feat_df["smiles"] = df.loc[valid_indices, "smiles"].values
    feat_df.to_csv(save_path, index=False)
    print(f"[INFO] Feature matrix saved → {save_path}  shape={feat_df.shape}")

    # Prepare X, y for the chosen target
    descriptor_cols = [c for c in feat_df.columns
                       if c not in TOX21_TARGETS + ["smiles"]]
    X = feat_df[descriptor_cols].copy()
    y = feat_df[target_col].copy() if target_col in feat_df.columns else None

    if y is not None:
        # Drop rows where label is NaN
        valid_mask = ~y.isna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask].astype(int)

    # Convert infinite values to NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # Fill remaining NaNs in X with column median
    X = X.fillna(X.median())
    
    # If any column was fully NaN, median is NaN, so fill those with 0
    X = X.fillna(0)

    print(f"[INFO] Final dataset: X={X.shape}, y={y.shape if y is not None else 'N/A'}")
    print(f"[INFO] Class balance: {dict(y.value_counts())}" if y is not None else "")
    return X, y, descriptor_cols


if __name__ == "__main__":
    df_tox = load_tox21_data()
    X_tox, y_tox, cols_tox = build_feature_matrix(df_tox, save_path="data/processed/tox21_features.csv", target_col="SR-ARE")

    df_zinc = load_zinc_data()
    # ZINC doesn't have Tox21 target col
    X_zinc, _, __ = build_feature_matrix(df_zinc, save_path="data/processed/zinc_features.csv", target_col="SR-ARE")

    print("\n✅ Data processing complete.")
    print(f"   Tox21 Features : {X_tox.shape[1]}")
    print(f"   Tox21 Samples  : {X_tox.shape[0]}")
    print(f"   ZINC Samples   : {X_zinc.shape[0]}")
