# Day 06 EDA Findings

Data source: Day 04 merged AI4I table, 10,000 rows. Plant and line assignments are synthetic (seed 202604). Failure status here uses any positive TWF/HDF/PWF/OSF/RNF flag, matching Day 02.

## Findings

- **Class imbalance:** 348/10,000 machines fail (3.48%); always predicting healthy would score 96.52% accuracy while detecting no failures. Accuracy alone is therefore misleading.
- **Torque and speed:** Pearson correlation is -0.875, a strong negative linear association; this is not evidence that one sensor causes the other or failure.
- **Failure-group sensor differences:** failed versus healthy median torque is 53.6 vs 39.9 Nm; median tool wear is 165.5 vs 107.0 min; median speed is 1365 vs 1507 rpm.
- **Tool wear:** the >200 min band has 15.49% failure rate (762 records), versus 2.49% at <=200 min. This pattern is associative, not causal.
- **Product type:** L=4.05%, M=2.70%, H=2.39%; these match the Day 02 rates (4.05%, 2.70%, 2.39%). L is highest.
- **Failure modes:** HDF is most frequent (115 records); flags can overlap. Sensor correlations with the any-flag label, strongest first: Torque [Nm] +0.192, Tool wear [min] +0.105, Air temperature [K] +0.084, Rotational speed [rpm] -0.045, Process temperature [K] +0.040.
- **Synthetic site chart:** Plant-B/Line-01 is highest at 4.95% in this generated assignment. Do not interpret plant/line variation as a real operational finding.

## What this means for modelling

- Use a stratified train/validation split because only 3.48% of labels are positive.
- Report precision, recall, F1, balanced accuracy, and PR-AUC; do not use accuracy as the only score.
- Start feature review with torque, rotational speed, and tool wear, and test interactions/nonlinear thresholds. Their associations do not establish causality.
- Treat plant and line as synthetic teaching fields and exclude them from real-world conclusions.

## Figures

- [Sensor histograms](figures/day06/01_histograms.png)
- [Sensor boxplots by failure](figures/day06/02_sensor_boxplots.png)
- [Torque vs. speed](figures/day06/03_torque_speed_scatter.png)
- [Correlation heatmap](figures/day06/04_correlation_heatmap.png)
- [Sensor pairplot](figures/day06/05_sensor_pairplot.png)
- [Failure rate by product type](figures/day06/06_failure_by_type.png)
- [Failure-mode counts](figures/day06/07_failure_mode_counts.png)
- [Failure rate by tool wear](figures/day06/08_failure_by_tool_wear.png)
- [Synthetic plant/line rates](figures/day06/09_synthetic_plant_line.png)
