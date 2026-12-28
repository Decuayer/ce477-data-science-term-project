# Earthquakes and Aftershocks in Turkey: Physical Laws vs. Machine Learning

An analysis of 31 years of Turkish seismicity that tests what machine learning adds to the empirical laws of seismology, using the public earthquake catalogue of the Disaster and Emergency Management Authority (AFAD).

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![scikit-learn 1.6.1](https://img.shields.io/badge/scikit--learn-1.6.1-orange)

Term project for CE 477 Data Science, Izmir University of Economics. The complete study is described in the [final report](reports/final-report.pdf).

## Overview

Empirical laws have described earthquake sequences for more than a century: Gutenberg–Richter for magnitudes, Omori–Utsu for aftershock decay and Båth for the largest aftershock. This project asks **what machine learning adds to these laws when the only input is an ordinary national catalogue**. Three research questions guide the work:

1. Can clustering recover the fault geometry from epicentres alone?
2. Can supervised models separate aftershocks from background seismicity?
3. Can regression models forecast aftershock decay better than the Omori–Utsu law?

The course assignments extend the study to magnitude and depth prediction, association rules, ensemble learning and interpretable AI on the same data.

## Key findings

Events are grouped into three magnitude classes: Micro (M < 3), Minor (3 ≤ M < 4) and Light+ (M ≥ 4). Macro F1 weights the three classes equally.

| Analysis | Main result | Reference point |
| --- | --- | --- |
| Data analysis | 66.9% of events are Micro and 3.1% are Light+; 19.2% have a depth of exactly 7.00 km | – |
| Classification | Gradient boosting: accuracy 0.754, macro F1 0.583 | Majority class: 0.669, 0.267 |
| Regression, magnitude | Gradient boosting: RMSE 0.294, R² 0.502 | Linear regression: 0.340, 0.335 |
| Regression, depth | Gradient boosting: RMSE 7.51 km, R² 0.297 | Linear regression: 8.36 km, 0.131 |
| Association rules | Strongest Light+ rule: lift 20.42 | 3.88 without the magnitude type |
| Clustering | DBSCAN: 70 dense zones, 22.6% noise | K-Means: 5 broad groups |
| Ensemble learning | Random forest: macro F1 0.588; AdaBoost: 0.582 | Single decision tree: 0.559 |
| Interpretability | Shuffling the magnitude type lowers macro F1 by 0.176, the largest drop of any feature group | Time: 0.092 |
| Temporal test ¹ | Macro F1 falls from 0.583 to 0.334 on the latest 20% of events | 0.439 after merging two spellings of one label |
| Aftershock forecast ¹ | Random forest: error 0.438 | Omori–Utsu, regional parameters: 0.407 (lower is better) |

¹ From Section XI of the [final report](reports/final-report.pdf); see [Limitations](#limitations).

- **Most of the predictive skill comes from a label, not from physics.** AFAD reports moment magnitude mainly for larger events, so the magnitude type reveals the size. Rules, feature ablation, permutation importance and partial dependence all point to it.
- **Rare large events remain hard to detect.** The best classifier finds 30% of the Light+ events. Class weighting raises recall to 72–79% across the four classifiers, at the cost of many more false alarms.
- **Clusters show recent sequences rather than faults.** Only 15.5% of the clustered events lie within 20 km of the two main fault traces.
- **The physical laws remain the stronger baseline.** A random forest did not forecast aftershock counts better than an Omori–Utsu law with regional parameters. Machine learning was most useful for exposing how the catalogue was produced.

![Map of the epicentres in Turkey coloured by focal depth](figures/fig5_spatial_scatter.png)

*Epicentres coloured by depth. Deep events concentrate in the south-west, along the Hellenic and Cyprus arcs.*

![Map of the DBSCAN clusters with the ten largest clusters highlighted](figures/fig_clust_dbscan_map.png)

*DBSCAN clusters (radius 12 km, at least 100 events). The largest mark known sequences such as Kahramanmaraş and Van.*

![Bar chart of classification scores after removing feature groups](figures/fig26_feature_ablation.png)

*Without the magnitude type, Light+ recall falls from 0.269 to 0.030 (gradient boosting, validation set).*

<img src="figures/fig_xai_rf_grouped_importance.png" alt="Bar chart of grouped permutation importance of the random forest" width="560">

*Grouped permutation importance of the random forest: the magnitude type matters most.*

## Reports

| Report | What was done |
| --- | --- |
| **[Final report](reports/final-report.pdf)** | Complete study: data audit, all models, a test on later years and a comparison with the physical laws |
| [Assignment&nbsp;0](reports/assignment-0-proposal.pdf) | Project proposal, research question and data source |
| [Assignment&nbsp;1](reports/assignment-1-eda-preprocessing.pdf) | Exploratory data analysis and preprocessing |
| [Assignment&nbsp;2](reports/assignment-2-classification-regression.pdf) | Classification of magnitude classes; regression of magnitude and depth |
| [Assignment&nbsp;3](reports/assignment-3-clustering-ensembles.pdf) | Association rules, clustering, ensemble learning and interpretable AI |

Where the reports differ, the final report applies: it recomputed the descriptive statistics of Assignment 1 from the raw data. Summaries are in [reports/README.md](reports/README.md).

## Dataset

| Property | Value |
| --- | --- |
| Source | [AFAD earthquake catalogue](https://deprem.afad.gov.tr/event-catalog) |
| Period | 1 January 1995 to 5 October 2026 |
| Coverage | Turkey and surrounding region, M ≥ 2.5 |
| Raw data | 164,940 events, 15 columns |
| Analysis set | 153,439 events, 36 columns |

Both files are included in the repository. See [data/README.md](data/README.md) for the collection method, the data dictionary and known quality issues.

The data belong to AFAD and may be used if AFAD is named as the source. See [NOTICE.md](NOTICE.md) for the exact terms.

## Repository structure

```text
.
├── data/                   Raw and preprocessed catalogue, data dictionary
├── figures/                Figures exported by the notebooks
├── notebooks/              Analysis notebooks, numbered in execution order
├── reports/                Submitted reports (PDF) with summaries
├── results/                Metrics and tables exported by the notebooks
├── run_classification.py   Script version of the base classification pipeline
├── run_regression.py       Script version of the base regression pipeline
└── requirements.txt        Pinned dependencies
```

## Getting started

**Prerequisites:** Python 3.12 and Git. The pinned versions do not install on Python 3.14.

```bash
git clone https://github.com/Decuayer/ce477-data-science-term-project.git
cd ce477-data-science-term-project
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Quick start:** the data files are included, so any notebook from 01 to 08 can be opened directly.

```bash
jupyter lab notebooks/02_classification_analysis.ipynb
```

## Reproducing the analysis

To reproduce the reported results, run notebooks 02 to 08 in numerical order on the included preprocessed file. Notebook 08 reads the model parameters that notebook 07 writes to `results/`. Some classification scores can differ in the third decimal place between runs.

> [!NOTE]
> Re-running notebook 01 replaces the preprocessed file with a slightly different one (154,240 instead of 153,439 events): the current code assigns the median position to 801 events with unrecoverable coordinates, which the included file leaves out. Later results then change, and notebooks 07 and 08 stop at their consistency checks. Restore the file with `git restore data/`.

Notebook 00 can be skipped. It looks for `./data` relative to the working directory, so it only finds the file when that is the repository root.

| Notebook | Purpose | Outputs |
| --- | --- | --- |
| [00](notebooks/00_afad_earthquake_data_collection.ipynb) | Load the raw catalogue (optional; the file is included) | – |
| [01](notebooks/01_dataset_analysis.ipynb) | Exploratory analysis and preprocessing | `fig1`–`fig13`, preprocessed CSV |
| [02](notebooks/02_classification_analysis.ipynb) | Magnitude class prediction | `fig14`–`fig17`, `fig23`–`fig26`, `cls_*` |
| [03](notebooks/03_regression_analysis.ipynb) | Magnitude and depth regression | `fig18`–`fig22`, `fig27`, `reg_*` |
| [04](notebooks/04_association_mining.ipynb) | Association rules (Apriori) | `fig_assoc_*`, `assoc_*` |
| [05](notebooks/05_kmeans_clustering.ipynb) | K-Means and comparison of clustering methods | `fig_clust_kmeans_*`, `clust_kmeans_*`, `clust_method_comparison` |
| [06](notebooks/06_hierarchical_dbscan_clustering.ipynb) | Hierarchical clustering and DBSCAN | `fig_clust_hier_*`, `fig_clust_dbscan_*`, `clust_hier_*`, `clust_dbscan_*` |
| [07](notebooks/07_ensemble_learning.ipynb) | AdaBoost and random forest (about 10 minutes) | `fig_ens_*`, `ens_*` |
| [08](notebooks/08_interpretable_ai.ipynb) | Interpretable AI: partial dependence, ALE, feature importance | `fig_xai_*`, `xai_*` |

Figures are written to `figures/` and tables to `results/`, replacing the existing files. To run a notebook without the browser:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_classification_analysis.ipynb
```

## Methodology

- **Preprocessing:** misplaced decimal separators in the coordinates are restored, and records outside the study area or with implausible values are removed.
- **Classification:** four models on a stratified 60/20/20 split, tuned on the validation set. Columns derived from the magnitude are excluded.
- **Regression:** three models on a 70/30 split. The depth model excludes events at the default depth of 7.00 km and those shallower than 1 km.
- **Association rules:** Apriori on six discretised attributes per event, with and without the magnitude type.
- **Clustering:** K-Means and DBSCAN (great-circle distance) on all events; hierarchical clustering on a stratified sample of 4,000.
- **Ensembles and interpretability:** AdaBoost and random forest compared with paired bootstrap intervals, then explained with partial dependence, ALE and permutation importance.

All experiments use a fixed random seed of 42. Details are in the notebooks and the [final report](reports/final-report.pdf).

## Limitations

- **Random splits.** The scores of notebooks 02, 03, 07 and 08 come from random splits and overstate performance on future events, as the temporal test shows.
- **Mixed magnitude scales.** Local, duration and moment magnitudes were not converted to one scale.
- **Damaged residuals.** The `rms` filter removed 9,892 events that were probably valid. In the final report, repairing them changed no main score by more than 0.01.
- **Inferred explanations.** The default depth and the lost decimal separators are inferred from the data and not confirmed by AFAD.
- **Final report experiments.** The code for the repaired data set, the temporal test and the aftershock experiments (Section XI) is not included in this repository.

## Team and contributions

| Member | Contributions |
| --- | --- |
| Demir Cücü | Data collection, exploratory analysis and preprocessing; ensemble learning; interpretable AI; report integration; repository maintenance |
| Ali Emre Açıkkol | Regression analysis; association rule mining |
| Efe Kaan Çağlayan | Additional classification and regression experiments; K-Means; comparison of clustering methods |
| Görke Göynügür | Classification; hierarchical clustering; DBSCAN |

This project was developed by the team members listed above, with support from AI agents in coding, running additional experiments, and drafting the reports and documentation. The team is responsible for all content and results.

## References and acknowledgements

Earthquake data: Disaster and Emergency Management Authority (AFAD), [Earthquake Catalogue](https://deprem.afad.gov.tr/event-catalog). The data remain subject to AFAD's terms of use, quoted in [NOTICE.md](NOTICE.md). The analysis relies on [scikit-learn](https://scikit-learn.org), [mlxtend](https://rasbt.github.io/mlxtend/), pandas, Matplotlib and seaborn.

- B. Gutenberg and C. F. Richter, "Frequency of earthquakes in California," *Bulletin of the Seismological Society of America*, 34(4), 185–188, 1944.
- T. Utsu, Y. Ogata and R. S. Matsu'ura, "The centenary of the Omori formula for a decay law of aftershock activity," *Journal of Physics of the Earth*, 43(1), 1–33, 1995.
- M. Båth, "Lateral inhomogeneities of the upper mantle," *Tectonophysics*, 2(6), 483–514, 1965.

The [final report](reports/final-report.pdf) contains the full bibliography. To cite this project, use [CITATION.cff](CITATION.cff).

## License

The team's own code, reports and figures are under the [MIT License](LICENSE). The license does **not** cover the AFAD earthquake data in `data/`, course material or other third-party content. See [NOTICE.md](NOTICE.md).
