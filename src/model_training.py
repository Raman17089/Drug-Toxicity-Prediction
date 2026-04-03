"""
model_training.py
Trains Random Forest and XGBoost classifiers on the Tox21 feature matrix.
Handles class imbalance with class_weight / scale_pos_weight.
Saves trained models to models/
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score,
    classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("[WARNING] XGBoost not installed. pip install xgboost")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False


MODELS_DIR = "models"


def get_class_weight_ratio(y: pd.Series) -> float:
    """Return ratio of negatives to positives (for scale_pos_weight in XGB)."""
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    return n_neg / max(n_pos, 1)


def build_models(y: pd.Series) -> dict:
    """Return a dict of model pipelines to train."""
    ratio = get_class_weight_ratio(y)
    models = {}

    # Random Forest
    models["RandomForest"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ))
    ])

    # Gradient Boosting (sklearn)
    models["GradientBoosting"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        ))
    ])

    # XGBoost
    if XGB_AVAILABLE:
        models["XGBoost"] = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", xgb.XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=ratio,
                eval_metric="logloss",
                random_state=42,
                verbosity=0,
            ))
        ])

    # LightGBM
    if LGB_AVAILABLE:
        models["LightGBM"] = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                scale_pos_weight=ratio,
                random_state=42,
                verbose=-1,
            ))
        ])

    return models


def cross_validate_models(
    models: dict,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = 5,
) -> pd.DataFrame:
    """Run stratified k-fold CV, return summary DataFrame."""
    print(f"\n[INFO] Running {cv_folds}-fold cross-validation ...")
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = []

    for name, pipeline in models.items():
        print(f"  → {name} ...", end=" ", flush=True)
        try:
            auc_scores = cross_val_score(
                pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=-1, error_score="raise"
            )
            f1_scores = cross_val_score(
                pipeline, X, y, cv=cv, scoring="f1", n_jobs=-1, error_score="raise"
            )
            acc_scores = cross_val_score(
                pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1, error_score="raise"
            )
            results.append({
                "Model": name,
                "ROC-AUC (mean)": auc_scores.mean(),
                "ROC-AUC (std)": auc_scores.std(),
                "F1 (mean)": f1_scores.mean(),
                "Accuracy (mean)": acc_scores.mean(),
            })
            print(f"AUC={auc_scores.mean():.3f} ± {auc_scores.std():.3f}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"FAILED: {e}")

    summary = pd.DataFrame(results).sort_values("ROC-AUC (mean)", ascending=False)
    return summary


def train_best_model(
    models: dict,
    cv_summary: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple:
    """Train the best model on full training data, return (name, fitted_pipeline)."""
    best_name = cv_summary.iloc[0]["Model"]
    best_pipeline = models[best_name]
    print(f"\n[INFO] Training best model on full training set: {best_name}")
    best_pipeline.fit(X_train, y_train)
    return best_name, best_pipeline


def evaluate_model(
    name: str,
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Evaluate a fitted pipeline on a held-out test set."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "F1": f1_score(y_test, y_pred),
        "Accuracy": accuracy_score(y_test, y_pred),
    }

    print(f"\n[RESULTS] {name} on test set:")
    print(f"  ROC-AUC  : {metrics['ROC-AUC']:.4f}")
    print(f"  F1 Score : {metrics['F1']:.4f}")
    print(f"  Accuracy : {metrics['Accuracy']:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Non-toxic", "Toxic"]))
    return metrics


def save_all_models(models: dict, directory: str = MODELS_DIR):
    """Fit and save all models."""
    os.makedirs(directory, exist_ok=True)
    for name, pipeline in models.items():
        path = os.path.join(directory, f"{name.lower()}_model.pkl")
        joblib.dump(pipeline, path)
        print(f"[INFO] Saved {name} → {path}")


def load_model(model_name: str, directory: str = MODELS_DIR):
    """Load a saved model from disk."""
    path = os.path.join(directory, f"{model_name.lower()}_model.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)


def get_feature_importances(pipeline, feature_names: list) -> pd.DataFrame:
    """Extract feature importances from the classifier inside the pipeline."""
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        return pd.DataFrame()

    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
    }).sort_values("Importance", ascending=False)
    return fi_df


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from data_processing import load_tox21_via_deepchem, build_feature_matrix

    df = load_tox21_via_deepchem()
    X, y, feature_cols = build_feature_matrix(df, target_col="SR-ARE")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nTrain: {X_train.shape}  Test: {X_test.shape}")

    models = build_models(y_train)
    cv_summary = cross_validate_models(models, X_train, y_train)
    print("\nCV Summary:\n", cv_summary.to_string(index=False))

    best_name, best_pipeline = train_best_model(models, cv_summary, X_train, y_train)
    metrics = evaluate_model(best_name, best_pipeline, X_test, y_test)

    save_all_models({best_name: best_pipeline})
    fi = get_feature_importances(best_pipeline, list(X.columns))
    print("\nTop 10 Features:\n", fi.head(10).to_string(index=False))
    print("\n✅ Model training complete.")
