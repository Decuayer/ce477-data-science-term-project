# Reports

The five reports submitted for CE 477 Data Science, unchanged. Each assignment builds on the previous one; the final report covers the whole project.

## Final report

[final-report.pdf](final-report.pdf) · Notebooks [00](../notebooks/00_afad_earthquake_data_collection.ipynb)–[08](../notebooks/08_interpretable_ai.ipynb)

Combines all assignments and adds a data audit, a test on later years and a direct comparison with the physical laws. Gradient boosting reaches a macro F1 of 0.583 on a random split but 0.334 on the latest 20% of events, mainly because AFAD renamed one magnitude type. For 27 aftershock sequences, a random forest did not forecast better than an Omori–Utsu law with regional parameters. Where earlier reports differ, the values in this report apply.

## Assignment 0: Project proposal

[assignment-0-proposal.pdf](assignment-0-proposal.pdf) · Notebook [00](../notebooks/00_afad_earthquake_data_collection.ipynb)

Introduces the research question, the AFAD catalogue and the planned clustering, classification and regression tasks. A first look at the data shows a magnitude distribution consistent with the Gutenberg–Richter law, and names mixed magnitude scales and catalogue completeness as the main challenges.

## Assignment 1: Exploratory analysis and preprocessing

[assignment-1-eda-preprocessing.pdf](assignment-1-eda-preprocessing.pdf) · Notebook [01](../notebooks/01_dataset_analysis.ipynb)

Explores the 164,940 raw records and builds the analysis set of 153,439 events through cleaning, discretisation, scaling, encoding, PCA and a SMOTE experiment. The first three principal components explain 68.46% of the variance, so the attributes are nearly independent. Several descriptive statistics in this report were later corrected in the final report.

## Assignment 2: Classification and regression

[assignment-2-classification-regression.pdf](assignment-2-classification-regression.pdf) · Notebooks [02](../notebooks/02_classification_analysis.ipynb), [03](../notebooks/03_regression_analysis.ipynb)

Compares four classifiers for the magnitude class and three regressors for magnitude and focal depth. Gradient boosting is the best classifier (accuracy 0.754), and tree ensembles explain about 50% of the variance of magnitude and 30% of that of depth. Much of this skill comes from the reported magnitude type: without it, recall on events with M ≥ 4 falls from 0.269 to 0.030 on the validation set.

## Assignment 3: Association rules, clustering, ensembles and interpretable AI

[assignment-3-clustering-ensembles.pdf](assignment-3-clustering-ensembles.pdf) · Notebooks [04](../notebooks/04_association_mining.ipynb), [05](../notebooks/05_kmeans_clustering.ipynb), [06](../notebooks/06_hierarchical_dbscan_clustering.ipynb), [07](../notebooks/07_ensemble_learning.ipynb), [08](../notebooks/08_interpretable_ai.ipynb)

Applies Apriori, three clustering methods, AdaBoost and a random forest, and explains the models with partial dependence, ALE and permutation importance. DBSCAN isolates 70 aftershock and swarm zones. The random forest raises the macro F1 of a single decision tree from 0.559 to 0.588. The strongest patterns describe how the catalogue was produced rather than the earthquakes themselves.
