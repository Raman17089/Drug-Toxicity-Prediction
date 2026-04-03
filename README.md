# 🧬 Drug Toxicity Prediction (Pharmacology + AI)

Predict whether a drug compound is toxic using molecular descriptors and machine learning — trained on the **Tox21 dataset** with an interactive Streamlit interface.

---

## 📁 Project Structure

```
D:/drug_toxicity_prediction/
│
├── data/
│   ├── raw/                    ← Tox21 raw CSV (auto-downloaded)
│   └── processed/              ← Feature matrix, importances, demo predictions
│
├── src/
│   ├── data_processing.py      ← Load Tox21, compute RDKit descriptors
│   ├── model_training.py       ← Train RF / XGBoost / LightGBM
│   ├── model_evaluation.py     ← ROC, confusion matrix, SHAP, plots
│   └── predictor.py            ← Predict toxicity for a new SMILES
│
├── models/                     ← Saved .pkl model files
├── visualizations/             ← All generated plots (PNG)
├── app/
│   └── app.py                  ← Streamlit web interface
│
├── main.py                     ← ▶ Run the full pipeline
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup (Step-by-Step)

### 1. Create conda environment (recommended)
```bash
conda create -n toxpred python=3.10 -y
conda activate toxpred
```

### 2. Install RDKit (must use conda, not pip)
```bash
conda install -c conda-forge rdkit -y
```

### 3. Install remaining packages
```bash
pip install -r requirements.txt
```

### 4. Run the full pipeline
```bash
cd D:/drug_toxicity_prediction
python main.py
```

This will:
- Download the Tox21 dataset via DeepChem (~8,000 compounds)
- Compute 200+ molecular descriptors with RDKit
- Train Random Forest, XGBoost, LightGBM models
- Run 5-fold cross-validation
- Generate all evaluation plots
- Save models to `models/`

### 5. Launch the Streamlit app
```bash
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser.

---

## 🔬 Key Features

| Feature | Detail |
|---|---|
| **Dataset** | Tox21 (8,014 compounds, 12 endpoints) |
| **Descriptors** | 200+ RDKit physicochemical + 128-bit Morgan fingerprints |
| **Models** | Random Forest, XGBoost, LightGBM |
| **Imbalance** | class_weight='balanced' + scale_pos_weight |
| **Evaluation** | 5-fold Stratified CV, ROC-AUC, F1, Accuracy |
| **Explainability** | SHAP TreeExplainer (beeswarm + waterfall plots) |
| **Interface** | Streamlit app — single + batch prediction |

---

## 📊 Tox21 Endpoints

| Endpoint | Type | Description |
|---|---|---|
| NR-AR | Nuclear receptor | Androgen receptor binding |
| NR-AR-LBD | Nuclear receptor | Androgen receptor ligand binding domain |
| NR-AhR | Nuclear receptor | Aryl hydrocarbon receptor |
| NR-Aromatase | Nuclear receptor | Aromatase inhibition |
| NR-ER | Nuclear receptor | Estrogen receptor |
| NR-ER-LBD | Nuclear receptor | Estrogen receptor LBD |
| NR-PPAR-gamma | Nuclear receptor | PPAR-gamma activation |
| SR-ARE | Stress response | Antioxidant response element |
| SR-ATAD5 | Stress response | DNA damage / genotoxicity |
| SR-HSE | Stress response | Heat shock response |
| SR-MMP | Stress response | Mitochondrial membrane potential |
| SR-p53 | Stress response | p53 pathway (DNA damage) |

---

## 🧪 Example Predictions

| Compound | SMILES | Predicted |
|---|---|---|
| Aspirin | `CC(=O)Oc1ccccc1C(=O)O` | Non-toxic |
| Caffeine | `CN1C=NC2=C1C(=O)N(C(=O)N2C)C` | Non-toxic |
| DDT | `Clc1ccc(cc1Cl)C(...)...` | **Toxic** |
| Benzene | `c1ccccc1` | **Toxic** |
| Formaldehyde | `C=O` | **Toxic** |

---

## 📈 Key Molecular Descriptors

- **MolLogP** — Lipophilicity (hydrophobicity)
- **TPSA** — Topological polar surface area
- **HBD / HBA** — Hydrogen bond donors/acceptors
- **MolWt** — Molecular weight
- **NumAromaticRings** — Aromaticity (linked to toxicity)
- **Morgan Fingerprints** — Structural similarity encoding

---

## 🚀 Usage via Python API

```python
from src.predictor import predict_toxicity, load_best_model

pipeline, name = load_best_model()
result = predict_toxicity("c1ccccc1", pipeline, name)
print(result)
# {
#   'smiles': 'c1ccccc1',
#   'toxic': 1,
#   'probability': 0.72,
#   'confidence': 'High',
#   'model': 'randomforest',
#   'top_features': [...]
# }
```

---

## 📌 References

- Tox21 Dataset: https://tripod.nih.gov/tox21/
- RDKit: https://www.rdkit.org/
- DeepChem: https://deepchem.io/
- SHAP: https://shap.readthedocs.io/
