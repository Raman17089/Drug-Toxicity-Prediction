"""
app.py — Drug Toxicity Prediction Interface
Run with:  streamlit run app/app.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Make src/ importable when launched from project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC  = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Drug Toxicity Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #2c3e50; }
    .sub-header  { font-size: 1rem; color: #7f8c8d; margin-bottom: 1.5rem; }
    .toxic-box   { background: #fdecea; border-left: 5px solid #e74c3c;
                   padding: 1rem 1.5rem; border-radius: 6px; }
    .safe-box    { background: #eafaf1; border-left: 5px solid #27ae60;
                   padding: 1rem 1.5rem; border-radius: 6px; }
    .warn-box    { background: #fef9e7; border-left: 5px solid #f39c12;
                   padding: 1rem 1.5rem; border-radius: 6px; }
    .metric-card { background: #f8f9fa; border-radius: 8px;
                   padding: 1rem; text-align: center; }
    .stProgress > div > div > div { background: linear-gradient(90deg, #27ae60, #e74c3c); }
</style>
""", unsafe_allow_html=True)


# ── Load model (cached) ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading ML model ...")
def load_pipeline():
    try:
        from predictor import load_best_model
        pipeline, name = load_best_model()
        return pipeline, name
    except FileNotFoundError:
        return None, None


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/e/e2/Caffeine_structure.svg/200px-Caffeine_structure.svg.png",
             caption="Caffeine structure", width=140)
    st.markdown("## 🧬 Drug Toxicity Predictor")
    st.markdown("---")
    st.markdown("""
**About this tool**
Uses machine learning trained on the **Tox21 dataset** to predict
potential drug toxicity from molecular structure (SMILES).

**Endpoints modelled:**
- SR-ARE (stress response)
- NR-AR (androgen receptor)
- SR-p53 (DNA damage)
- … and 9 more

**Models used:**
Random Forest · XGBoost · LightGBM
    """)
    st.markdown("---")
    st.markdown("📂 [Project GitHub](#)  |  📄 [Tox21 Dataset](https://www.kaggle.com/datasets/epicskills/tox21-dataset)")


# ── Main layout ──────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🧬 Drug Toxicity Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Enter a SMILES string to predict toxicity risk using molecular descriptors + ML</div>', unsafe_allow_html=True)

pipeline, model_name = load_pipeline()

if pipeline is None:
    st.error("""
⚠️  No trained model found!

Please run the training pipeline first:
```
python main.py
```
This will download the Tox21 dataset, compute descriptors, train models, and save them to `models/`.
    """)
    st.stop()

st.success(f"✅ Model loaded: **{model_name.title()}**")


# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_single, tab_batch, tab_explore, tab_about = st.tabs([
    "🔬 Single Prediction", "📋 Batch Prediction",
    "📊 Model Insights", "ℹ️ About"
])


# ════════════════════════════════════════════════════════════════
# TAB 1 — Single Prediction
# ════════════════════════════════════════════════════════════════
with tab_single:
    col_input, col_result = st.columns([1, 1], gap="large")

    with col_input:
        st.subheader("🧪 Input Compound")
        example_options = {
            "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
            "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            "Paracetamol": "CC(=O)Nc1ccc(O)cc1",
            "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
            "Benzene": "c1ccccc1",
            "DDT (known toxic)": "Clc1ccc(cc1Cl)C(c2ccc(Cl)cc2Cl)C(Cl)(Cl)Cl",
            "Ethanol": "CCO",
            "Formaldehyde": "C=O",
            "Custom": "",
        }
        chosen = st.selectbox("Quick-load an example compound:", list(example_options.keys()))
        default_smi = example_options[chosen]

        smiles_input = st.text_input(
            "SMILES String:",
            value=default_smi,
            placeholder="Enter SMILES, e.g.  CCO  or  c1ccccc1",
            help="Simplified Molecular Input Line Entry System (SMILES) notation",
        )

        predict_btn = st.button("🔍 Predict Toxicity", type="primary", use_container_width=True)

    with col_result:
        st.subheader("📈 Prediction Result")
        if predict_btn and smiles_input.strip():
            from predictor import predict_toxicity
            with st.spinner("Analysing molecule ..."):
                result = predict_toxicity(smiles_input.strip(), pipeline, model_name)

            if "error" in result and result["error"]:
                st.error(f"❌ {result['error']}")
            else:
                prob = result["probability"]
                is_toxic = result["toxic"] == 1
                conf = result["confidence"]

                # Result card
                box_class = "toxic-box" if is_toxic else "safe-box"
                verdict = "⚠️ POTENTIALLY TOXIC" if is_toxic else "✅ LIKELY NON-TOXIC"
                st.markdown(
                    f'<div class="{box_class}"><h3>{verdict}</h3>'
                    f'<p>Toxicity probability: <strong>{prob:.1%}</strong> '
                    f'&nbsp;|&nbsp; Confidence: <strong>{conf}</strong></p></div>',
                    unsafe_allow_html=True,
                )
                st.markdown("<br>", unsafe_allow_html=True)

                # Probability gauge
                st.markdown("**Toxicity Score**")
                st.progress(prob)
                cols = st.columns(3)
                cols[0].metric("Probability", f"{prob:.3f}")
                cols[1].metric("Verdict", "Toxic" if is_toxic else "Non-toxic")
                cols[2].metric("Confidence", conf)

                # Top features
                if result.get("top_features"):
                    st.markdown("**Top Contributing Molecular Features:**")
                    fi_data = result["top_features"]
                    fig, ax = plt.subplots(figsize=(6, 3))
                    feats = [f["feature"] for f in fi_data]
                    imps  = [f["importance"] for f in fi_data]
                    colors = ["#e74c3c" if is_toxic else "#27ae60"] * len(feats)
                    ax.barh(feats[::-1], imps[::-1], color=colors, alpha=0.8)
                    ax.set_xlabel("Importance")
                    ax.set_title("Feature Contributions")
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# TAB 2 — Batch Prediction
# ════════════════════════════════════════════════════════════════
with tab_batch:
    st.subheader("📋 Batch Compound Screening")
    st.markdown("Paste SMILES strings (one per line) or upload a CSV file.")

    upload_method = st.radio("Input method:", ["Paste SMILES", "Upload CSV"], horizontal=True)

    smiles_batch = []
    if upload_method == "Paste SMILES":
        raw_text = st.text_area(
            "SMILES (one per line):",
            value="CCO\nCC(=O)O\nc1ccccc1\nCC(=O)Oc1ccccc1C(=O)O",
            height=150,
        )
        smiles_batch = [s.strip() for s in raw_text.strip().split("\n") if s.strip()]
    else:
        uploaded = st.file_uploader("Upload CSV with a 'smiles' column:", type=["csv"])
        if uploaded:
            csv_df = pd.read_csv(uploaded)
            if "smiles" in csv_df.columns:
                smiles_batch = csv_df["smiles"].dropna().tolist()
            else:
                st.error("CSV must have a column named 'smiles'")

    if smiles_batch and st.button("🔍 Run Batch Prediction", type="primary"):
        from predictor import batch_predict
        with st.spinner(f"Predicting {len(smiles_batch)} compounds ..."):
            results_df = batch_predict(smiles_batch, pipeline, model_name)

        st.success(f"✅ Processed {len(results_df)} compounds")

        # Summary stats
        valid = results_df[results_df["toxic"].notna()]
        n_toxic = (valid["toxic"] == 1).sum()
        n_safe  = (valid["toxic"] == 0).sum()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Processed", len(valid))
        c2.metric("Toxic", f"{n_toxic} ({n_toxic/len(valid):.0%})")
        c3.metric("Non-toxic", f"{n_safe} ({n_safe/len(valid):.0%})")

        # Pie chart
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie([n_toxic, n_safe], labels=["Toxic", "Non-toxic"],
               colors=["#e74c3c", "#27ae60"], autopct="%1.1f%%",
               startangle=90, wedgeprops=dict(edgecolor="white"))
        ax.set_title("Toxicity Distribution")
        st.pyplot(fig)
        plt.close(fig)

        # Results table
        display_cols = ["smiles", "toxic", "probability", "confidence"]
        avail = [c for c in display_cols if c in results_df.columns]
        st.dataframe(
            results_df[avail].rename(columns={
                "smiles": "SMILES", "toxic": "Toxic",
                "probability": "Probability", "confidence": "Confidence"
            }),
            use_container_width=True,
        )

        # Download
        csv_out = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download Results CSV", csv_out,
            file_name="toxicity_predictions.csv", mime="text/csv",
        )


# ════════════════════════════════════════════════════════════════
# TAB 3 — Model Insights
# ════════════════════════════════════════════════════════════════
with tab_explore:
    st.subheader("📊 Model Performance & Insights")

    VIZ_DIR = os.path.join(ROOT, "visualizations")
    plots = {
        "roc_curves.png":             "ROC Curves",
        "confusion_matrix.png":       "Confusion Matrix",
        "feature_importance.png":     "Feature Importance",
        "shap_summary.png":           "SHAP Feature Impact",
        "descriptor_distributions.png": "Descriptor Distributions",
        "correlation_heatmap.png":    "Correlation Heatmap",
    }

    available = {k: v for k, v in plots.items()
                 if os.path.exists(os.path.join(VIZ_DIR, k))}

    if not available:
        st.info("No visualizations found. Run `python main.py` first to generate them.")
    else:
        for fname, title in available.items():
            fpath = os.path.join(VIZ_DIR, fname)
            st.markdown(f"#### {title}")
            st.image(fpath, use_container_width=True)
            st.markdown("---")


# ════════════════════════════════════════════════════════════════
# TAB 4 — About
# ════════════════════════════════════════════════════════════════
with tab_about:
    st.subheader("ℹ️ About This Project")
    st.markdown("""
### Drug Toxicity Prediction (Pharmacology + AI)

**Problem:** Drug development frequently fails due to unexpected toxicity. Early prediction of
toxic compounds can significantly reduce development costs and improve patient safety.

**Approach:**
1. Molecular descriptors computed with **RDKit** (200+ features per compound)
2. Morgan fingerprints (radius=2, 128 bits) for structural similarity
3. Models: **Random Forest**, **XGBoost**, **LightGBM**
4. Class imbalance handled via `class_weight='balanced'`
5. Feature importance via **SHAP** TreeExplainer

**Dataset:** Tox21 (~8,000 compounds, 12 toxicity endpoints)

**Key Tox21 Endpoints:**

| Endpoint | Description |
|---|---|
| NR-AR | Androgen receptor — nuclear receptor |
| NR-ER | Estrogen receptor — nuclear receptor |
| SR-ARE | Antioxidant response element — stress response |
| SR-p53 | DNA damage pathway — genotoxicity |
| SR-MMP | Mitochondrial membrane — cytotoxicity |

**Tech Stack:** Python · RDKit · Scikit-learn · XGBoost · SHAP · Streamlit

---
*Built as part of a Pharmacology + AI Hackathon*
    """)
