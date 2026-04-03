"""
predictor.py
Loads the best saved model and predicts toxicity for a new SMILES string.
Also returns which descriptors pushed the prediction most (SHAP).
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib


MODELS_DIR = "models"
BEST_MODEL_NAME = "randomforest"   # updated by main.py after training


def load_best_model(model_name: str = BEST_MODEL_NAME):
    """Load the saved pipeline from disk."""
    candidates = [
        os.path.join(MODELS_DIR, f"{model_name}_model.pkl"),
        os.path.join(MODELS_DIR, "randomforest_model.pkl"),
        os.path.join(MODELS_DIR, "xgboost_model.pkl"),
        os.path.join(MODELS_DIR, "gradientboosting_model.pkl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            print(f"[INFO] Loading model from: {path}")
            return joblib.load(path), os.path.basename(path).replace("_model.pkl", "")
    raise FileNotFoundError(
        f"No saved model found in {MODELS_DIR}/. Run main.py first."
    )


def smiles_to_features(smiles: str) -> pd.DataFrame | None:
    """Convert a SMILES string to a feature row (same as training pipeline)."""
    sys.path.insert(0, os.path.dirname(__file__))
    from data_processing import compute_descriptors, DESCRIPTOR_NAMES

    desc = compute_descriptors(smiles)
    if desc is None:
        return None
    row = pd.DataFrame([desc])
    return row.fillna(row.median())


def predict_toxicity(smiles: str, pipeline=None, model_name: str = None) -> dict:
    """
    Predict whether a compound is toxic.

    Returns a dict with:
      smiles       : input SMILES
      toxic        : 1 (toxic) or 0 (non-toxic)
      probability  : float [0, 1]  — probability of toxicity
      confidence   : 'High' / 'Medium' / 'Low'
      model        : model name used
      top_features : list of (feature, value) tuples for most influential features
    """
    if pipeline is None:
        pipeline, model_name = load_best_model()

    features = smiles_to_features(smiles)
    if features is None:
        return {
            "smiles": smiles,
            "toxic": None,
            "probability": None,
            "confidence": None,
            "model": model_name,
            "error": "Invalid SMILES string — could not parse molecule.",
        }

    # Align columns to what the model expects
    try:
        prob = pipeline.predict_proba(features)[0, 1]
    except Exception as e:
        # Column mismatch — try reordering
        try:
            scaler = pipeline.named_steps["scaler"]
            expected_cols = getattr(scaler, "feature_names_in_", None)
            if expected_cols is not None:
                features = features.reindex(columns=expected_cols, fill_value=0)
            prob = pipeline.predict_proba(features)[0, 1]
        except Exception as e2:
            return {"smiles": smiles, "error": str(e2)}

    label = int(prob >= 0.5)

    if prob >= 0.75 or prob <= 0.25:
        confidence = "High"
    elif prob >= 0.6 or prob <= 0.4:
        confidence = "Medium"
    else:
        confidence = "Low"

    # Top contributing features (feature importances, not SHAP for speed)
    top_features = []
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        fi = pd.Series(clf.feature_importances_, index=features.columns)
        top = fi.sort_values(ascending=False).head(5)
        top_features = [
            {"feature": feat, "importance": round(float(imp), 4),
             "value": round(float(features[feat].values[0]), 4)}
            for feat, imp in top.items()
        ]

    return {
        "smiles": smiles,
        "toxic": label,
        "probability": round(float(prob), 4),
        "confidence": confidence,
        "model": model_name,
        "top_features": top_features,
    }


def batch_predict(smiles_list: list, pipeline=None, model_name: str = None) -> pd.DataFrame:
    """Predict toxicity for a list of SMILES strings. Returns a DataFrame."""
    if pipeline is None:
        pipeline, model_name = load_best_model()
    results = [predict_toxicity(s, pipeline, model_name) for s in smiles_list]
    return pd.DataFrame(results)


# ── Example molecules for quick testing ─────────────────────────────────────
EXAMPLE_SMILES = {
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "Paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "Benzene": "c1ccccc1",
    "DDT": "Clc1ccc(cc1Cl)C(c2ccc(Cl)cc2Cl)C(Cl)(Cl)Cl",
    "Ethanol": "CCO",
    "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "Cisplatin (complex)": "[Pt](Cl)(Cl)(N)N",
    "Formaldehyde": "C=O",
    "Glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
}


if __name__ == "__main__":
    pipeline, mname = load_best_model()
    print(f"\nUsing model: {mname}\n")
    print(f"{'Compound':<20} {'Toxic':<8} {'Prob':<8} {'Confidence'}")
    print("-" * 55)
    for name, smi in EXAMPLE_SMILES.items():
        result = predict_toxicity(smi, pipeline, mname)
        if "error" not in result:
            label = "⚠️  YES" if result["toxic"] else "✅  NO"
            print(f"{name:<20} {label:<12} {result['probability']:<8.3f} {result['confidence']}")
        else:
            print(f"{name:<20} ERROR: {result['error']}")
