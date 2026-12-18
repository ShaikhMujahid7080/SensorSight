# SensorSight Phase 1 Report - Days 01 to 07

## Project and phase objective

SensorSight is a predictive-maintenance learning project using the AI4I 2020 synthetic machine dataset. Phase 1 covered Python foundations, numerical computing, data handling, cleaning, visualization, and introductory statistics in preparation for machine-learning workflows.

## Daily progress

| Day | Topic | Work completed and evidence |
| --- | --- | --- |
| 01 | AI/ML orientation and setup | Created the project environment, repository structure, and initial test notebook. |
| 02 | Core Python | Built a modular standard-library CSV reader, `SensorReading` model, metrics, and summary report. The 10,000-row source produced 348 any-flag failures (3.48%). |
| 03 | NumPy and linear algebra | Implemented matrix and distance operations from scratch, checked results against NumPy, computed covariance, and compared healthy-centroid anomaly scores. Nine of the top ten anomalies were source-labeled failures. |
| 04 | Pandas manipulation | Split data into readings, failures, synthetic equipment, and maintenance tables; validated joins retained all 10,000 rows; created grouped summaries and pivots. |
| 05 | Cleaning and preprocessing | Generated reproducibly corrupted data, documented imputations/outlier choices, removed 100 duplicates and 19 overly incomplete rows, and produced a cleaned dataset with zero missing values. Unchanged sensor cells matched the source exactly. |
| 06 | Visualization and EDA | Created nine charts and numeric interpretations. Failure rates were 4.05% for L, 2.70% for M, and 2.39% for H; torque-speed correlation was -0.875. Plant/line fields were explicitly marked synthetic. |
| 07 | Statistics and probability | Computed NumPy-based sensor profiles overall and by source failure label, correlation matrix, a fitted normal reference, and Bayes posterior examples. |

## Phase 1 statistical findings

- The full-source reference failure rate is 3.48% when failure means any positive TWF/HDF/PWF/OSF/RNF flag. Day 05 removed 19 records with at least three gaps; the cleaned data therefore gives a slightly different 3.49% any-flag rate. The raw `Machine failure` column is a separate label and is retained for the requested healthy/failed statistical split.
- Air and process temperatures are strongly positively correlated (r=+0.88); torque and rotational speed are strongly negatively correlated (r=-0.88), consistent with the Day 03 covariance and Day 06 heatmap.
- Failed machines have higher median torque (53.6 vs. 39.9 Nm) and tool wear (165.5 vs. 107.0 min) in the Day 06 EDA. Failure rate above 200 minutes of wear was 15.49%, compared with 2.49% at or below 200 minutes.
- Day 07's conditional probabilities are: failure given tool wear >200 min **15.26%**, failure given torque >60 Nm **41.53%**, and failure given product type L **3.99%**. These probabilities show association and are not causal guarantees.
- Air temperature has fitted reference mean 300.014 K, sample SD 1.978 K, and skewness +0.125; the observed histogram is not perfectly normal and shows local peaks.

## Learning outcomes and next phase

Phase 1 established a reproducible data path from CSV ingestion through cleaning, grouped analysis, visualization, and statistical reasoning. The dataset is highly imbalanced, so later models should use stratified splits and report recall, precision, F1, balanced accuracy, and PR-AUC rather than accuracy alone. Candidate features include torque, rotational speed, and tool wear; model evaluation must avoid treating correlations as causes or synthetic plant/line assignments as real operational information.

## Supporting outputs

- Day 02 summary: `reports/day02_summary.txt`
- Day 03 summary: `reports/day03_summary.txt`
- Day 04 summary: `reports/day04_summary.txt`
- Day 05 summary and cleaning log: `reports/day05_summary.txt`, `reports/day05_cleaning_log.md`
- Day 06 findings and figures: `reports/day06_insights.md`, `reports/figures/day06/`
- Day 07 summary and figures: `reports/day07_summary.txt`, `reports/figures/day07/`
