# AFAD Seismic Activity Analysis and Data Science Pipeline

**Course:** CE 477 – Data Science  
**Institution:** Izmir University of Economics  
**Department:** Department of Computer Engineering  

---

## 1. Project Overview

This repository contains the end-to-end data science project developed for the CE 477 Data Science course at Izmir University of Economics. The project investigates seismic activity records across Turkey and adjacent regions provided by the Republic of Turkey Ministry of Interior Disaster and Emergency Management Authority (AFAD). 

The project follows the course assignments as one reproducible pipeline on the same catalogue:
- **Assignment #1 – Data collection, EDA and preprocessing:** ingestion of the raw AFAD records, exploratory data analysis, cleaning, encoding, discretization and feature engineering, producing the preprocessed dataset used by all later stages.
- **Assignment #2 – Supervised learning:** multi-class classification of the earthquake severity class (`Micro`, `Minor`, `Light+`) and regression of two numeric targets (magnitude and focal depth).
- **Assignment #3 – Unsupervised and advanced methods:** association rule mining (Apriori), clustering, ensemble learning (AdaBoost vs. Random Forest) and interpretable AI (partial dependence, ALE and feature importance).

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
│   ├── fig18_regression_magnitude_actual_vs_predicted.png
│   ├── fig19_regression_depth_actual_vs_predicted.png
│   ├── fig20_simple_linear_regression_lines.png
│   ├── fig21_regression_metrics_comparison.png
│   ├── fig22_regression_coefficients_and_importance.png
│   ├── fig23_compact_decision_tree.png
│   ├── fig24_class_balance_experiment.png
│   ├── fig25_permutation_importance.png
│   ├── fig26_feature_ablation.png
│   ├── fig27_regression_residuals.png
│   ├── fig_assoc_item_support.png             # Assignment #3: association rule mining
│   ├── fig_assoc_lightplus_rules_type_ablation.png
│   ├── fig_assoc_rules_support_confidence.png
│   ├── fig_assoc_single_item_lift_heatmap.png
│   ├── fig_assoc_tectonic_zones_map.png
│   ├── fig_clust_kmeans_k_selection.png       # Assignment #3 Part 2: K-Means elbow, silhouette and Davies–Bouldin vs. k
│   ├── fig_clust_kmeans_map.png               # K-Means (k = 5) clusters on the map
│   ├── fig_clust_kmeans_depth_magnitude.png   # K-Means clusters in the magnitude–depth plane
│   ├── fig_clust_kmeans_location_only.png     # Location-only K-Means with the simplified fault traces
│   ├── fig_clust_hier_dendrogram_single.png   # Hierarchical single-linkage dendrogram
│   ├── fig_clust_hier_dendrogram_complete.png # Hierarchical complete-linkage dendrogram
│   ├── fig_clust_hier_pca_and_metrics.png     # Silhouette vs. k and 2D PCA cluster projections
│   ├── fig_clust_dbscan_kdistance.png         # Haversine k-distance curves (N = 153,439)
│   ├── fig_clust_dbscan_map.png               # Geographic map of the Haversine DBSCAN clusters
│   ├── fig_clust_dbscan_sizes_and_sensitivity.png # DBSCAN cluster sizes, noise ratio and eps sensitivity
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
│   ├── 03_regression_analysis.ipynb              # Assignment #2: Magnitude and depth regression
│   ├── 04_association_mining.ipynb               # Assignment #3: Apriori association rule mining
│   ├── 05_kmeans_clustering.ipynb                # Assignment #3: K-Means clustering and comparison of the three clustering methods
│   ├── 06_hierarchical_dbscan_clustering.ipynb   # Assignment #3: Hierarchical & Haversine DBSCAN clustering
│   ├── 07_ensemble_learning.ipynb                # Assignment #3 Part 3: AdaBoost vs. Random Forest
│   └── 08_interpretable_ai.ipynb                 # Assignment #3 Part 4: PDP/ICE/ALE and Random Forest importance
├── results/                                   # Result tables exported by the notebooks
│   ├── cls_*.csv                              # Classification (02): metrics, tuning, class balance, ablation, CIs
│   ├── reg_*.csv                              # Regression (03): test summary, data facts, ablation, bootstrap, timing
│   ├── assoc_*.csv                            # Association mining (04): rule tables and single-item lift
│   ├── clust_kmeans_*.csv                     # Clustering (05): k selection, cluster profiles, zone tables, comparison with hierarchical and DBSCAN
│   ├── clust_hier_*.csv, clust_dbscan_*.csv   # Clustering (06): hierarchical metrics/profiles, DBSCAN cluster summary and sensitivity
│   ├── clust_method_comparison.csv            # Clustering (05): side-by-side comparison of the three methods
│   ├── clust_kmeans_summary.json              # Headline numbers of notebook 05
│   ├── clust_hier_dbscan_summary.json         # Headline numbers of notebook 06
│   ├── ens_*.csv                              # Ensemble learning (07): grids, test metrics, timing, experiments
│   ├── xai_*.csv                              # Interpretable AI (08): permutation importance, PDP/ALE values, RF importance
│   └── ens_xai_summary.json                   # Headline numbers of notebooks 07 and 08
├── report/assignment3/                        # IEEE LaTeX report of Assignment #3
│   ├── main.tex, sections/, refs.bib          # Report sources
│   ├── scripts/build_tables.py                # Writes generated/numbers.tex and generated/tab_*.tex from results/
│   ├── scripts/make_report_figures.py         # Re-draws the 04/05/06 figures at print size (figures/*.pdf)
│   └── build.sh, Makefile, latexmkrc          # Build: tables, then latexmk
├── run_classification.py                      # Standalone classification training & evaluation script
├── run_regression.py                          # Standalone regression training & evaluation script
├── requirements.txt                           # Pinned Python package dependencies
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
- **Dispersion Analytics:** Interquartile range (IQR) boxplots and continuous frequency histograms evaluating earthquake depth and magnitude.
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
- **Additional Experiments:** Per-class metrics with a majority-class baseline, validation-set tuning of the remaining classifiers, cost-sensitive (class-balanced) training (`fig24`), a compact depth-3 decision tree (`fig23`), feature-group ablation (`fig26`), permutation importance (`fig25`), bootstrap 95% confidence intervals on the testing set, and an out-of-fold target-encoding sensitivity check (`results/cls_*`).

### 3.5. Regression (`notebooks/03_regression_analysis.ipynb`)
- **Targets:** Two numeric targets modelled independently – `magnitude` and focal `depth` (km). Each target uses the other one as an additional predictor, next to the coordinates, `rms`, `year`, cyclic month/hour features and the `type_*` columns; all target-derived columns are excluded.
- **Depth Filter:** For the depth target, events with the fixed default depth of exactly 7.00 km and events shallower than 1 km are removed ($123,903$ events remain).
- **Partitioning:** **70% Training / 30% Testing** split (`random_state=42`), with province frequency / mean-target encodings and the `StandardScaler` fitted on the training split only.
- **Regression Algorithms:** **Linear Regression**, **Random Forest Regressor**, and **Gradient Boosting (`HistGradientBoostingRegressor`)**, compared against a mean predictor using **RMSE, MAPE and Pearson r** (MAE and $R^2$ reported additionally).
- **Visualization and Diagnostics:** Actual vs. predicted plots (`fig18`, `fig19`), simple linear regression lines (`fig20`), metric comparison (`fig21`), coefficients and feature importances (`fig22`), and additional experiments – data facts, univariate correlations, ablation, residual analysis (`fig27`) and paired bootstrap of RMSE differences (`results/reg_*`).

### 3.6. Association Rule Mining (`notebooks/04_association_mining.ipynb`)
- **Transactions:** Each earthquake is one transaction of six items – magnitude class, depth range (with the AFAD default depth of 7.00 km as its own item), approximate tectonic zone (distance to simplified NAFZ/EAFZ traces and coordinate boxes), season, time of day and magnitude type – one-hot encoded with `TransactionEncoder`.
- **Frequent Itemsets:** **Apriori** (`mlxtend`) with `min_support = 0.01`, plus a targeted run with `min_support = 0.002` for the rare `Light+` class.
- **Rule Evaluation:** Rules with lift > 1 are described by **support, confidence, lift, leverage and conviction**, redundant rules are pruned, and the rules with a magnitude-class consequent are analysed, including how much of them is explained by catalogue metadata (`fig_assoc_*`, `results/assoc_*`).

### 3.7. K-Means Clustering (`notebooks/05_kmeans_clustering.ipynb`)
- **Partitioning:** K-Means on standardised `latitude`, `longitude`, `depth` and `magnitude` of all $153,439$ events; $k = 5$ is chosen with the elbow, the sampled silhouette coefficient and the Davies–Bouldin index (`fig_clust_kmeans_k_selection`).
- **Clusters:** Size and centroid (original units) of every cluster, maps and the magnitude–depth plane (`fig_clust_kmeans_map`, `fig_clust_kmeans_depth_magnitude`), and a comparison with the tectonic zones of notebook 04, including $k = 6$ and location-only K-Means (`fig_clust_kmeans_location_only`).
- **Comparison:** K-Means vs. single and complete linkage on the same stratified $n = 4,000$ sample (internal indices), and vs. Haversine DBSCAN on the full catalogue (ARI, NMI), summarised in `results/clust_method_comparison.csv`.

### 3.8. Hierarchical & Haversine DBSCAN Clustering (`notebooks/06_hierarchical_dbscan_clustering.ipynb`)
- **Hierarchical Agglomerative Clustering:** Because an exact pairwise distance matrix over all $153,439$ records would require $87.71\text{ GB}$ (condensed) / $175.41\text{ GB}$ (dense), a stratified random sample of **$n = 4,000$ events** across severity tiers (`Micro`, `Minor`, `Light+`) is standardized across `latitude`, `longitude`, `depth`, `magnitude`, and `rms`. **Single** and **Complete** linkage are compared via separate dendrograms (`fig_clust_hier_dendrogram_single`, `fig_clust_hier_dendrogram_complete`), cophenetic correlation, Silhouette/Davies–Bouldin/Calinski–Harabasz indices across $k = 2..8$, and 2D PCA projections (`fig_clust_hier_pca_and_metrics`).
- **Spatial Haversine DBSCAN:** Executed across the **full catalog ($N = 153,439$)** on radian `(latitude, longitude)` coordinates using a spherical `BallTree` with `metric='haversine'` ($\varepsilon_{\text{rad}} = \text{eps}_{\text{km}} / 6371.0$). Selecting `eps = 12.0 km` and `min_samples = 100` from the $k$-distance curve (`fig_clust_dbscan_kdistance`) together with a sensitivity sweep (at $15$ km the western clusters merge) yields **$70$ seismic clusters** and **$22.59\%$ noise**, mapped geographically across Anatolia (`fig_clust_dbscan_map`, `fig_clust_dbscan_sizes_and_sensitivity`, `results/clust_*`).

### 3.9. Ensemble Learning (`notebooks/07_ensemble_learning.ipynb`)
- **Setup:** Re-uses the Assignment #2 classification split (60/20/20, 19 leakage-free features) with assertions that reproduce the Assignment #2 numbers; the Decision Tree is the common base learner.
- **Ensembles:** **AdaBoost (SAMME)** and **Random Forest**, both tuned on the validation set with macro F1 (`staged_predict` for the number of boosting rounds, out-of-bag score for the forest).
- **Evaluation:** Test-set comparison against the single Decision Tree and a majority-class baseline (per-class metrics, ROC-AUC, Light+ PR-AUC, training cost), paired bootstrap confidence intervals, cost-sensitive variants, an error analysis near the magnitude class boundaries and a bias–variance view (`fig_ens_*`, `results/ens_*`).

### 3.10. Interpretable AI (`notebooks/08_interpretable_ai.ipynb`)
- **Feature effects:** Partial dependence with centred ICE curves, categorical PDP of the magnitude type, 2D latitude × longitude PDP and first-order ALE for the Assignment #2 magnitude and depth regression models.
- **Feature importance:** MDI (Gini) importance, permutation importance and grouped permutation importance of the Part 3 Random Forest (`fig_xai_*`, `results/xai_*`).
- **Summary:** Headline numbers of both notebooks are exported to `results/ens_xai_summary.json`.

---

## 4. Environment and Setup

### Prerequisites
- Python 3.10–3.12 (tested on Python 3.12; the pinned package versions do not install on Python 3.14)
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
   pip install -r requirements.txt
   ```

---

## 5. Execution

The analysis and preprocessing stages can be reproduced sequentially:

1. **Data Ingestion:**
   Open and execute `notebooks/00_afad_earthquake_data_collection.ipynb` to regenerate or verify the raw dataset.
2. **Analysis and Preprocessing:**
   Execute `notebooks/01_dataset_analysis.ipynb` to reproduce the statistical figures in `figures/` and export `data/afad_earthquake_data_preprocessed.csv`.
3. **Classification Modeling:**
   Execute `notebooks/02_classification_analysis.ipynb` to train and evaluate the classification models and export `fig14`–`fig17`, `fig23`–`fig26` and `results/cls_*`.
4. **Regression Modeling:**
   Execute `notebooks/03_regression_analysis.ipynb` to train and evaluate the regression models and export `fig18`–`fig22`, `fig27` and `results/reg_*`.
5. **Association Rule Mining:**
   Execute `notebooks/04_association_mining.ipynb` to mine the association rules and export `fig_assoc_*` and `results/assoc_*`.
6. **K-Means Clustering:**
   Execute `notebooks/05_kmeans_clustering.ipynb` to run K-Means and the cross-method comparison and export `fig_clust_kmeans_*`, `results/clust_kmeans_*` and `results/clust_method_comparison.csv`.
7. **Hierarchical & Haversine DBSCAN Clustering:**
   Execute `notebooks/06_hierarchical_dbscan_clustering.ipynb` to run stratified hierarchical clustering and full-catalog Haversine DBSCAN and export `fig_clust_hier_*`, `fig_clust_dbscan_*`, `results/clust_hier_*` and `results/clust_dbscan_*`.
8. **Ensemble Learning:**
   Execute `notebooks/07_ensemble_learning.ipynb` (about 10 minutes on a laptop CPU) to tune and compare AdaBoost and Random Forest and export `fig_ens_*` and `results/ens_*`.
9. **Interpretable AI:**
   Execute `notebooks/08_interpretable_ai.ipynb` after step 8 (it reads the selected Random Forest parameters from `results/ens_xai_summary.json`) to export `fig_xai_*` and `results/xai_*`.

Any notebook can also be run headless from the repository root: `jupyter nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb`.

### Building the Assignment #3 report

The report in `report/assignment3/` takes every number from `results/` (no number is typed by hand) and needs the
project venv and a TeX Live installation with `latexmk`:

```bash
cd report/assignment3
./build.sh              # python scripts/build_tables.py && latexmk -pdf main.tex
./build.sh --figures    # additionally re-draws figures/*.pdf (asserts that the recomputed numbers match results/)
```

`main.pdf` is not committed; the submitted copy is `CE477_Group9_Assignment3.pdf`.
