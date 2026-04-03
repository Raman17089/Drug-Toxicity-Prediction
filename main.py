"""
main.py
─────────────────────────────────────────────────────────────────
Drug Toxicity Prediction — Full Pipeline Runner
Run this file to execute the complete pipeline:

  python main.py

Steps:
  1. Download / load Tox21 data
  2. Compute molecular descriptors
  3. Train + cross-validate models
  4. Evaluate and generate visualizations
  5. Save models
  6. Run quick batch prediction on example compounds
─────────────────────────────────────────────────────────────────
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

# Make src/ importable
SRC_DIR = os.path.join(os.path.dirname(__file__), "src")
sys.path.insert(0, SRC_DIR)

from sklearn.model_selection import train_test_split

from data_processing import load_tox21_data, load_zinc_data, build_feature_matrix
from model_training import (
    build_models, cross_validate_models,
    train_best_model, evaluate_model,
    save_all_models, get_feature_importances,
)
from model_evaluation import run_full_evaluation
from predictor import batch_predict, EXAMPLE_SMILES


# ── Configuration ────────────────────────────────────────────────────────────
TARGET_COL = "SR-ARE"    # Tox21 endpoint to predict (change as needed)
TEST_SPLIT = 0.20
CV_FOLDS   = 5
RANDOM_STATE = 42


def banner(msg: str):
    print("\n" + "=" * 60)
    print(f"  {msg}")
    print("=" * 60)


def main():
    start = time.time()
    banner("STEP 1 — Load Tox21 Dataset")
    df = load_tox21_data("data/raw/tox21.csv")
    print(f"  Loaded {len(df)} molecules with {df.shape[1]-1} target columns")

    banner("STEP 2 — Compute Molecular Descriptors")
    X, y, feature_cols = build_feature_matrix(
        df,
        save_path="data/processed/tox21_features.csv",
        target_col=TARGET_COL,
    )

    banner("STEP 3 — Train / Test Split")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, stratify=y, random_state=RANDOM_STATE
    )
    print(f"  Train : {X_train.shape[0]} samples")
    print(f"  Test  : {X_test.shape[0]} samples")
    print(f"  Class balance (train): {dict(y_train.value_counts())}")

    banner("STEP 4 — Cross-Validate Models")
    models = build_models(y_train)
    cv_summary = cross_validate_models(models, X_train, y_train, cv_folds=CV_FOLDS)
    print("\n  Cross-Validation Summary:")
    print(cv_summary.to_string(index=False))

    banner("STEP 5 — Train Best Model on Full Training Set")
    best_name, best_pipeline = train_best_model(models, cv_summary, X_train, y_train)

    banner("STEP 6 — Evaluate on Held-Out Test Set")
    metrics = evaluate_model(best_name, best_pipeline, X_test, y_test)

    banner("STEP 7 — Feature Importance")
    fi_df = get_feature_importances(best_pipeline, list(X.columns))
    if not fi_df.empty:
        print("\n  Top 15 Molecular Descriptors:")
        print(fi_df.head(15).to_string(index=False))
        fi_df.to_csv("data/processed/feature_importances.csv", index=False)

    banner("STEP 8 — Generate Visualizations")
    viz_paths = run_full_evaluation(
        best_pipeline, best_name, X, y, X_test, y_test, fi_df
    )
    for k, p in viz_paths.items():
        if p:
            print(f"  [{k}] → {p}")

    banner("STEP 9 — Save Models")
    # Save best model
    save_all_models({best_name: best_pipeline}, directory="models")
    # Also save all models (already fitted by CV)
    for name, pipe in models.items():
        if name != best_name:
            try:
                pipe.fit(X_train, y_train)
                save_all_models({name: pipe}, directory="models")
            except Exception:
                pass

    banner("STEP 10 — Quick Prediction Demo")
    smiles_list = list(EXAMPLE_SMILES.values())
    names_list = list(EXAMPLE_SMILES.keys())
    demo_df = batch_predict(smiles_list, best_pipeline, best_name)
    demo_df["name"] = names_list
    print(f"\n  {'Compound':<22} {'Toxic':<8} {'Prob':<8} Confidence")
    print("  " + "-" * 52)
    for _, row in demo_df.iterrows():
        if "error" not in row or row.get("error") is None:
            label = "YES ⚠️ " if row["toxic"] else "NO  ✅"
            print(f"  {row['name']:<22} {label:<12} {row['probability']:.3f}    {row['confidence']}")
    demo_df.to_csv("data/processed/demo_predictions.csv", index=False)
    
    banner("STEP 11 — Augmentation & Mass Prediction on ZINC250k")
    zinc_df = load_zinc_data("data/raw/250k_rndm_zinc_drugs_clean_3.csv", sample_size=5000)
    print("  Computing descriptors and predicting toxicity on ZINC subset...")
    
    # We could use `build_feature_matrix` on the ZINC set first for saving:
    X_zinc, _, __ = build_feature_matrix(zinc_df, save_path="data/processed/zinc250k_features.csv", target_col="SR-ARE")
    
    # Use batch predict to predict risk
    zinc_smiles = zinc_df["smiles"].tolist()
    zinc_results_df = batch_predict(zinc_smiles, best_pipeline, best_name)
    
    n_toxic = (zinc_results_df["toxic"] == 1).sum()
    print(f"  Predicted {n_toxic} potential toxic compounds out of {len(zinc_results_df)} ZINC samples.")
    zinc_results_df.to_csv("data/processed/zinc_predictions.csv", index=False)
    print("  ZINC predictions saved → data/processed/zinc_predictions.csv")

    elapsed = time.time() - start
    banner(f"✅  Pipeline Complete  ({elapsed:.1f}s)")
    print(f"\n  Model       : {best_name}")
    print(f"  ROC-AUC     : {metrics['ROC-AUC']:.4f}")
    print(f"  F1 Score    : {metrics['F1']:.4f}")
    print(f"  Accuracy    : {metrics['Accuracy']:.4f}")
    print(f"  Saved to    : models/")
    print(f"  Plots in    : visualizations/")
    print(f"\n  ▶  To launch the interactive app, run:")
    print(f"     streamlit run app/app.py")


if __name__ == "__main__":
    main()
