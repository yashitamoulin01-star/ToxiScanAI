# ToxiScan AI — Drug Toxicity Prediction
### CODECURE AI Hackathon · Track A

Predicts molecular toxicity across 12 biological pathways using machine learning trained on the Tox21 dataset (~12,000 compounds). Supports single-molecule analysis, batch CSV upload, and an interactive model dashboard.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download datasets (place CSVs in data/)
#    Tox21:    https://www.kaggle.com/datasets/epicskills/tox21-dataset
#    ZINC250k: https://www.kaggle.com/datasets/basu369victor/zinc250k  (optional)

# 3. Train models + generate visualizations
python main.py

# 4. Launch prediction UI
streamlit run app/streamlit_app.py
```

> **Windows users:** Run commands in **PowerShell or CMD**, not Git Bash (known fork() issue).

---

## Project Structure

```
drug-toxicity-prediction/
├── data/
│   ├── tox21.csv                        Primary dataset (~12,000 compounds)
│   ├── 250k_rndm_zinc_drugs_clean_3.csv ZINC250k (optional)
│   └── features.npz                     Cached feature matrix (auto-generated)
├── src/
│   ├── data_processing.py               Load, normalize, split Tox21
│   ├── feature_engineering.py           Morgan fingerprints + RDKit 2D descriptors
│   ├── models.py                        RF, XGBoost, MLP training & evaluation
│   ├── visualization.py                 SHAP, ROC curves, heatmaps, property plots
│   ├── zinc_integration.py              ZINC250k loading & chemical space comparison
│   └── utils.py                         Shared utilities (TOX21_TASKS, save/load model)
├── app/
│   └── streamlit_app.py                 ToxiScan AI prediction interface
├── outputs/
│   ├── models/                          Best trained model per task (.pkl)
│   └── plots/                           All generated visualizations (.png)
├── main.py                              Full training pipeline (6 stages)
├── setup.py                             Dependency checker/installer
└── requirements.txt
```

---

## Datasets

### Primary — Tox21
| Property | Value |
|----------|-------|
| Source | [Kaggle — epicskills/tox21-dataset](https://www.kaggle.com/datasets/epicskills/tox21-dataset) |
| Compounds | ~12,000 |
| Endpoints | 12 toxicity assays |
| Format | CSV with `smiles` column + 12 binary label columns |
| Class balance | Highly imbalanced (5–30% toxic per endpoint) |

### Secondary — ZINC250k (optional)
| Property | Value |
|----------|-------|
| Source | [Kaggle — basu369victor/zinc250k](https://www.kaggle.com/datasets/basu369victor/zinc250k) |
| Compounds | 250,000 drug-like molecules |
| Usage | QED/SAS augmentation for Tox21 + chemical space comparison plots |
| Required | No — pipeline continues without it |

---

## Pipeline (6 Stages)

```
[1/6] Load Tox21 CSV
        ↓
[2/6] Load ZINC250k (optional) → augment Tox21 with QED, SAS
        ↓
[3/6] Featurize all SMILES
        Morgan Fingerprints (ECFP4, radius=2, 2048 bits)
      + RDKit 2D Descriptors (~80 descriptors)
        → Feature matrix cached to data/features.npz
        ↓
[4/6] Per-task train/test split (80/20, stratified)
        Drop rows with NaN labels per task
        ↓
[5/6] Train 3 models per task (36 total)
        Random Forest → XGBoost → MLP
        Best model selected by ROC-AUC → saved as .pkl
        ↓
[6/6] Generate visualizations
        ROC curves · AUC heatmap · SHAP importance
        Class distribution · Descriptor correlation
        Property distributions · ZINC vs Tox21 comparison
```

---

## Feature Engineering

### Morgan Fingerprints (2048 features)
- Algorithm: ECFP4 (Extended Connectivity Fingerprint, radius=2)
- Bit vector: 2048-bit binary encoding of circular atom environments
- Captures: local chemical substructures, functional groups

### RDKit 2D Descriptors (~80 features)
| Category | Descriptors |
|----------|-------------|
| Physicochemical | MolWt, ExactMolWt, MolLogP, MolMR, TPSA |
| Topology | BalabanJ, BertzCT, Chi0–Chi4 (n/v), HallKierAlpha, Kappa1–3 |
| Structure | RingCount, FractionCSP3, NumAromaticRings, NumHeteroatoms |
| H-bonding | NumHAcceptors, NumHDonors, NHOHCount, NOCount |
| Charges | MaxPartialCharge, MinPartialCharge, MaxAbsPartialCharge |
| Surface area | LabuteASA, PEOE_VSA1–10, SMR_VSA1–10, SlogP_VSA1–10 |
| E-state | EState_VSA1–10, VSA_EState1–10 |
| Drug-likeness | qed (Quantitative Estimate of Drug-likeness) |

Total feature vector: **2048 + ~80 = ~2128 features per molecule**

---

## Models

### Random Forest
- `n_estimators=200`, `max_features="sqrt"`, `n_jobs=-1`
- Class imbalance: `class_weight="balanced"`
- No preprocessing required

### XGBoost
- `n_estimators=300`, `max_depth=6`, `learning_rate=0.05`
- `subsample=0.8`, `colsample_bytree=0.8`
- Class imbalance: `scale_pos_weight = n_negative / n_positive`

### MLP Neural Network
- Architecture: `512 → 256 → 128`, ReLU activation, Adam optimizer
- `max_iter=100`, early stopping (`validation_fraction=0.1`)
- Class imbalance: SMOTE oversampling before training
- Wrapped in `StandardScaler → MLPClassifier` Pipeline

### Model Selection
For each of the 12 endpoints, all 3 models are trained and evaluated. The best model by ROC-AUC is saved as `outputs/models/{TASK}_{ModelName}.pkl`.

---

## Results (ROC-AUC)

| Endpoint | Random Forest | XGBoost | MLP | Best |
|----------|:---:|:---:|:---:|:---:|
| NR-AR | 0.753 | 0.721 | 0.692 | RF |
| NR-AR-LBD | 0.801 | **0.805** | 0.720 | XGB |
| NR-AhR | **0.905** | 0.899 | 0.838 | RF |
| NR-Aromatase | **0.904** | 0.872 | 0.718 | RF |
| NR-ER | **0.720** | 0.718 | 0.630 | RF |
| NR-ER-LBD | **0.812** | 0.811 | 0.751 | RF |
| NR-PPAR-gamma | **0.862** | 0.824 | 0.647 | RF |
| SR-ARE | 0.853 | **0.865** | 0.781 | XGB |
| SR-ATAD5 | 0.893 | **0.895** | 0.804 | XGB |
| SR-HSE | **0.829** | 0.768 | 0.637 | RF |
| SR-MMP | 0.934 | **0.942** | 0.838 | XGB |
| SR-p53 | 0.867 | **0.890** | 0.707 | XGB |

---

## Tox21 Endpoints

| Endpoint | Full Name | Pathway |
|----------|-----------|---------|
| NR-AR | Androgen Receptor | Nuclear Receptor |
| NR-AR-LBD | Androgen Receptor Ligand-Binding Domain | Nuclear Receptor |
| NR-AhR | Aryl Hydrocarbon Receptor | Nuclear Receptor |
| NR-Aromatase | Aromatase Inhibition | Nuclear Receptor |
| NR-ER | Estrogen Receptor Alpha | Nuclear Receptor |
| NR-ER-LBD | Estrogen Receptor Alpha LBD | Nuclear Receptor |
| NR-PPAR-gamma | PPAR-gamma | Nuclear Receptor |
| SR-ARE | Antioxidant Response Element | Stress Response |
| SR-ATAD5 | ATAD5 (Genotoxicity marker) | Stress Response |
| SR-HSE | Heat Shock Factor Response Element | Stress Response |
| SR-MMP | Mitochondrial Membrane Potential | Stress Response |
| SR-p53 | p53 Tumor Suppressor Pathway | Stress Response |

---

## Outputs

| File | Description |
|------|-------------|
| `outputs/models/*.pkl` | Best model per endpoint (joblib) |
| `outputs/model_summary.csv` | ROC-AUC & Avg Precision for all tasks × models |
| `outputs/plots/roc_curves.png` | ROC curves for all 12 endpoints × 3 models |
| `outputs/plots/auc_heatmap.png` | ROC-AUC heatmap (task × model) |
| `outputs/plots/class_distribution.png` | Toxic vs non-toxic counts per endpoint |
| `outputs/plots/descriptor_correlation.png` | Pearson correlation of key 2D descriptors |
| `outputs/plots/property_distribution_*.png` | Molecular properties split by toxicity label |
| `outputs/plots/shap_*.png` | Top-20 SHAP feature importances |
| `outputs/plots/shap_beeswarm_*.png` | SHAP beeswarm summary plot |
| `outputs/plots/zinc_vs_tox21_distribution.png` | Chemical space: ZINC250k vs Tox21 |

---

## Streamlit App — ToxiScan AI

```bash
streamlit run app/streamlit_app.py
# Opens at http://localhost:8501
```

### Tabs
| Tab | Features |
|-----|----------|
| **Single Molecule** | SMILES input, 2D structure render, Lipinski Ro5 check, toxicity probabilities, bar chart, radar chart, risk gauge, per-endpoint cards, CSV + HTML report download |
| **Batch Analysis** | Upload CSV with `smiles` column, predict all compounds, summary stats, risk bar chart, downloadable results |
| **Model Dashboard** | Interactive AUC heatmap, model comparison bar chart, plots gallery |

### Example Compounds
Aspirin, Caffeine, Bisphenol A, Aflatoxin B1, Paracetamol, Ibuprofen, Tamoxifen

---

## Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| `rdkit-pypi` | ≥2022.9.5 | Molecular parsing, fingerprints, 2D descriptors |
| `scikit-learn` | ≥1.2.0 | Random Forest, MLP, StandardScaler, train/test split |
| `xgboost` | ≥1.7.0 | Gradient boosted trees |
| `imbalanced-learn` | ≥0.10.0 | SMOTE oversampling for MLP |
| `shap` | ≥0.41.0 | Model explainability / feature importance |
| `streamlit` | ≥1.17.0 | Prediction web interface |
| `plotly` | ≥5.11.0 | Interactive charts in Streamlit |
| `seaborn` / `matplotlib` | ≥0.12 / ≥3.6 | Static training visualizations |
| `pandas` / `numpy` | ≥1.5 / ≥1.23 | Data handling |
| `joblib` | ≥1.2.0 | Model serialization (.pkl) |
| `tqdm` | ≥4.64.0 | Progress bars during featurization |
| `scipy` | ≥1.9.0 | Statistical utilities |
| `Pillow` | ≥9.0.0 | Molecular structure image rendering |
