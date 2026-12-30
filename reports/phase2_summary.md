# SensorSight Phase 2 Report

## Objective

Phase 2 covered preparation, regression, classification and unsupervised
learning using the cleaned AI4I 2020 sensor dataset. The work used the saved
Day 08 split of 6,987 training, 1,497 validation and 1,497 test rows.
The failure target is any positive TWF, HDF, PWF, OSF or RNF flag. It
contains 244 training failures and 52 failures in each remaining split.

## Daily work

| Day | Work and findings |
| --- | --- |
| 08 | Built a reusable preprocessing pipeline with median imputation, standard scaling and one-hot encoding. Training-only fitting protects validation and test data from leakage. |
| 09 | Implemented gradient descent and compared linear, polynomial and multiple regression. Quadratic speed-to-torque regression reached validation R² of 0.7616 versus 0.6876 for a straight line. Tool-wear regression reached R² of 0.0017. |
| 10 | Compared Linear, Ridge and Lasso across alpha values. Full-data degree-eight torque fits changed only slightly with regularization. A fixed 80-row experiment exposed severe high-degree extrapolation, which Ridge reduced. |
| 11 | Compared weighted and unweighted logistic regression. Balanced logistic at threshold 0.5 reached recall of 88.46% and F1 of 0.2396. A lower threshold caught 47 of 52 validation failures with 335 false alarms. |
| 12 | Selected KNN with k=3 by validation F1 of 0.4615. Gaussian Naive Bayes reached F1 of 0.2025 and predicted faster in the recorded benchmark. Balanced logistic regression caught more failures than either. |
| 13 | Swept tree depth and impurity and trained linear and RBF SVMs. The entropy tree with no depth limit reached validation F1 of 0.5490. RBF SVM reached recall of 92.31% with 160 false alarms. |
| 14 | Clustered five scaled sensors without failure labels. The elbow heuristic suggested k=5 and the nearby silhouette rule selected k=4. Two PCA components retained 73.42% of training variance. |

## Model evaluation

On validation data, the selected tree caught 28 of 52 failures with 22 false
alarms. Its training F1 was 1.0, which signals overfitting risk. The tree
was locked before the one-time test check. It caught 33 of 52 test failures,
with 16 false alarms, precision of 67.35%, recall of 63.46% and F1 of
0.6535. Test F1 exceeded validation F1 by 0.1044. Each split contains
only 52 failures, so the gap is subject to sampling variation.

The test split has been used for this check. Future model selection should
use validation data and a new independent evaluation set for final assessment.
The tree and RBF SVM serve different inspection tradeoffs, with RBF catching
more validation failures and generating more false alarms.

## Unsupervised findings

The highest silhouette in the k=2–10 sweep was 0.2578 at k=3. The
normalized inertia elbow was k=5. Choosing k=4 balanced the elbow with
the best silhouette within one of it, at 0.2288. This is modest separation.
The Ward dendrogram used 300 training readings. The four K-Means clusters
had observed failure rates of 4.18%, 2.70%, 1.87% and 5.83%, compared
with 3.49% across training rows. Failure flags were used after fitting to
interpret these groups. The rates describe associations in this sample.

## Evidence and next steps

- Day 08–13 summaries and figures are in `reports/` and `reports/figures/`.
- Day 13 test evidence is in `reports/day13_held_out.json`.
- Day 14 results are in `reports/day14_summary.txt`, the Day 14 CSV files,
  and `reports/figures/day14/`.
- The worked notebooks are in `notebooks/`.
- Evaluate inspection costs and missed-failure costs when choosing an
  alert threshold. Collect independent equipment data before assessing
  operational performance.
