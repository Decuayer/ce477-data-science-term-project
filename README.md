# AFAD Seismic Activity Analysis and Data Science Pipeline

**Course:** CE 477 – Data Science  
**Institution:** Izmir University of Economics  
**Department:** Department of Computer Engineering  

---

## 1. Project Overview

This repository contains the end-to-end data science project developed for the CE 477 Data Science course at Izmir University of Economics. The project investigates seismic activity records across Turkey and adjacent regions provided by the Republic of Turkey Ministry of Interior Disaster and Emergency Management Authority (AFAD). 

The primary objective is to build a reproducible, robust data pipeline that ingests raw seismic records, performs comprehensive exploratory data analysis (EDA), executes preprocessing and feature engineering workflows, and prepares balanced representations for downstream predictive modeling.

---

## 2. Repository Structure

```text
.
├── data/
│   ├── afad_earthquake_data_raw.csv           # Raw seismic dataset retrieved from AFAD
│   └── afad_earthquake_data_preprocessed.csv  # Cleaned, encoded, and preprocessed dataset
├── figures/                                   # Exported visualizations and analytical plots
│   ├── fig1_magnitude_type_distribution.png
│   ├── fig2_numeric_boxplots.png
│   ├── fig3_depth_mag_boxplot.png
│   ├── fig4_histograms.png
│   ├── fig5_spatial_scatter.png
│   ├── fig6_depth_vs_magnitude.png
│   ├── fig7_temporal_lineplot.png
│   ├── fig8_correlation_matrix.png
│   ├── fig9_outlier_filtered_boxplots.png
│   ├── fig10_discretized_magnitude_classes.png
│   ├── fig11_pca_2d_projection.png
│   ├── fig12_pca_3d_projection.png
│   ├── fig13_data_augmentation_smote.png
│   ├── fig14_decision_tree_visualization.png
│   ├── fig15_feature_importance_and_spatial_map.png
│   ├── fig16_confusion_matrices_comparison.png
│   ├── fig17_classification_metrics_comparison.png
│   ├── fig_ens_adaboost_tuning.png            # Assignment #3 Part 3: AdaBoost validation tuning
│   ├── fig_ens_boosting_curve.png             # Train/validation boosting curves
│   ├── fig_ens_rf_trees_curve.png             # Random Forest: validation macro F1 vs. number of trees
│   ├── fig_ens_confusion_matrices.png         # Test confusion matrices (DT, AdaBoost, RF)
│   ├── fig_ens_metrics_comparison.png         # Weighted vs. macro test metrics
│   ├── fig_ens_class_balance.png              # Cost-sensitive ensembles, Light+ precision-recall
│   ├── fig_ens_boundary_error.png             # Error rate by distance to the magnitude class boundary
│   ├── fig_xai_pdp_ice_magnitude.png          # Assignment #3 Part 4: PDP + ICE (magnitude regression)
│   ├── fig_xai_pdp_ice_depth.png              # PDP + ICE (depth regression)
│   ├── fig_xai_pdp_type_effects.png           # Categorical PDP of the magnitude type
│   ├── fig_xai_pdp_2d_location.png            # 2D PDP latitude x longitude
│   ├── fig_xai_ale_vs_pdp.png                 # ALE vs. PDP
│   ├── fig_xai_rf_importance.png              # Random Forest MDI vs. permutation importance
│   └── fig_xai_rf_grouped_importance.png      # Grouped permutation importance
├── notebooks/
│   ├── 00_afad_earthquake_data_collection.ipynb  # Data retrieval pipeline (API and cloud fallback)
│   ├── 01_dataset_analysis.ipynb                 # EDA, statistical analysis, and preprocessing
│   ├── 02_classification_analysis.ipynb          # Assignment #2: Multi-class seismic severity classification
│   ├── 07_ensemble_learning.ipynb                # Assignment #3 Part 3: AdaBoost vs. Random Forest
│   └── 08_interpretable_ai.ipynb                 # Assignment #3 Part 4: PDP/ICE/ALE and Random Forest importance
├── run_classification.py                      # Standalone classification training & evaluation script
├── requirements.txt                           # Python package dependencies
├── .gitignore                                 # System and environment exclusions
└── README.md                                  # Project documentation
```

---

## 3. Methodological Workflow

### 3.1. Data Ingestion and Pipeline Architecture
The collection stage (`notebooks/00_afad_earthquake_data_collection.ipynb`) connects to the AFAD Earthquake Department API with automated date-chunking to bypass query payload constraints. It incorporates fallback mechanisms to ensure complete retrieval of historical seismic observations.

### 3.2. Exploratory Data Analysis (EDA)
The statistical and descriptive inspection (`notebooks/01_dataset_analysis.ipynb`) covers:
- **Dimensionality and Metadata Inspection:** Structural checks and type verification across spatial, temporal, and magnitude attributes.
- **Missing Value Auditing:** Quantitative analysis of completeness across features.
- **Categorical and Ordinal Distributions:** Evaluation of magnitude measurement types (e.g., $M_w$, $M_l$) and geographical event classifications.
- **Dispersion and Dispersion Analytics:** Interquartile range (IQR) boxplots and continuous frequency histograms evaluating earthquake depth and magnitude.
- **Bivariate and Spatial Relationships:** Depth-magnitude interaction scatter plots and geographical coordinate mappings.
- **Temporal Trends:** Longitudinal event frequencies and seasonal variance tracking.

### 3.3. Data Preprocessing and Feature Engineering
- **Multicollinearity Assessment:** Feature correlation matrix estimation via heatmaps.
- **Outlier Mitigation:** Domain-informed boundary filtering to remove corrupted and unphysical instrument readings.
- **Attribute Discretization:** Transformation of continuous magnitude values into standardized earthquake severity intervals.
- **Scaling and Encoding:** Implementation of Min-Max normalization, Z-score standardization, and One-Hot Encoding for categorical variables.
- **Dimensionality Reduction:** 2D and 3D Principal Component Analysis (PCA) to evaluate variance explained and feature separability.
- **Class Balancing:** Application of Synthetic Minority Over-sampling Technique (SMOTE) to address severe frequency imbalances across high-magnitude classes.

### 3.4. Supervised Classification (`notebooks/02_classification_analysis.ipynb`)
- **Discretized Target Selection:** Multi-class classification of seismic severity tiers (`Micro (<3.0)`, `Minor (3.0-3.9)`, and `Light+ (>=4.0)`) with strict exclusion of target-leaking attributes.
- **Stratified Partitioning:** Split into **60% Training** ($92,063$ events), **20% Validation** ($30,688$ events), and **20% Testing** ($30,688$ events) sets, fitting all feature encoders and `StandardScaler` transformations strictly on the Training set.
- **Classification Algorithms:** Training, validation hyperparameter tuning, and testing evaluation of four classifiers: **Decision Tree Classifier**, **Random Forest Classifier**, **Logistic Regression**, and **Gradient Boosting (`HistGradientBoostingClassifier`)**.
- **Model Visualization and Evaluation:** Decision Tree rule structure plotting (`fig14`), Gini feature importance and spatial tectonic prediction mapping (`fig15`), normalized confusion matrices (`fig16`), and comparative evaluation across **Accuracy, Precision, Recall, and F1-Score** (`fig17`).

### 3.5. Ensemble Learning (`notebooks/07_ensemble_learning.ipynb`)
- **Setup:** Re-uses the Assignment #2 classification split (60/20/20, 19 leakage-free features) with assertions that reproduce the Assignment #2 numbers; the Decision Tree is the common base learner.
- **Ensembles:** **AdaBoost (SAMME)** and **Random Forest**, both tuned on the validation set with macro F1 (`staged_predict` for the number of boosting rounds, out-of-bag score for the forest).
- **Evaluation:** Test-set comparison against the single Decision Tree and a majority-class baseline (per-class metrics, ROC-AUC, Light+ PR-AUC, training cost), paired bootstrap confidence intervals, cost-sensitive variants, an error analysis near the magnitude class boundaries and a bias–variance view (`fig_ens_*`, `results/ens_*`).

### 3.6. Interpretable AI (`notebooks/08_interpretable_ai.ipynb`)
- **Feature effects:** Partial dependence with centred ICE curves, categorical PDP of the magnitude type, 2D latitude × longitude PDP and first-order ALE for the Assignment #2 magnitude and depth regression models.
- **Feature importance:** MDI (Gini) importance, permutation importance and grouped permutation importance of the Part 3 Random Forest (`fig_xai_*`, `results/xai_*`).
- **Summary:** Headline numbers of both notebooks are exported to `results/ens_xai_summary.json`.

---

## 4. Environment and Setup

### Prerequisites
- Python 3.10 or higher
- Jupyter Notebook / JupyterLab environment

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Decuayer/ce477-data-science-term-project.git
   cd ce477-data-science-term-project
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install required dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn requests
   ```

---

## 5. Execution

The analysis and preprocessing stages can be reproduced sequentially:

1. **Data Ingestion:**
   Open and execute `notebooks/00_afad_earthquake_data_collection.ipynb` to regenerate or verify the raw dataset.
2. **Analysis and Preprocessing:**
   Execute `notebooks/01_dataset_analysis.ipynb` to reproduce the statistical figures in `figures/` and export `data/afad_earthquake_data_preprocessed.csv`.
3. **Classification Modeling:**
   Execute `notebooks/02_classification_analysis.ipynb` to train and evaluate the classification models and export `fig14`–`fig17` to `figures/`.
4. **Ensemble Learning:**
   Execute `notebooks/07_ensemble_learning.ipynb` (about 8 minutes on a laptop CPU) to tune and compare AdaBoost and Random Forest and export `fig_ens_*` and `results/ens_*`.
5. **Interpretable AI:**
   Execute `notebooks/08_interpretable_ai.ipynb` after step 4 (it reads the selected Random Forest parameters from `results/ens_xai_summary.json`) to export `fig_xai_*` and `results/xai_*`.
