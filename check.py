import logging
import traceback
from src.data_processing import build_feature_matrix, load_tox21_via_deepchem
from src.model_training import build_models, cross_validate_models
from sklearn.model_selection import StratifiedKFold, cross_val_score

if __name__ == "__main__":
    df = load_tox21_via_deepchem().head(200)
    X, y, cols = build_feature_matrix(df)
    models = build_models(y)
    for name, pipe in models.items():
        print(f"Testing {name}...")
        try:
            cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
            cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", error_score="raise")
        except Exception as e:
            traceback.print_exc()
