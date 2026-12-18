# SensorSight
AI-Powered Predictive Maintenance & Equipment Failure Detection System

## Tech Stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib · FastAPI · React.js · MongoDB

## Setup
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## How to run

From the project root, run the Day 02 core Python CSV summary:

```powershell
python main.py
```

The script reads `data/raw/ai4i2020.csv` with Python's built-in `csv` module,
prints the summary, and writes `reports/day02_summary.txt`. You can override
the input or output paths with `--input` and `--output`.

## Day 03: NumPy and linear algebra

Run the from-scratch matrix operations, distance checks, vectorization demo,
covariance calculation, and healthy-centroid anomaly analysis with:

```powershell
.venv\Scripts\python.exe main_day03.py
```

This writes `reports/day03_summary.txt`. The worked explanations and smaller
demos are in `notebooks/Day03_numpy_linear_algebra.ipynb`.

## Day 04: Pandas data manipulation

Run the multi-table Pandas workflow with:

```powershell
.venv\Scripts\python.exe main_day04.py
```

It creates `readings.csv`, `failures.csv`, `equipment.csv`, and
`maintenance.csv` under `data/processed/`, then writes the joined dataset to
`data/processed/merged_equipment_data.csv` and the analysis to
`reports/day04_summary.txt`. Plant, line, installation date, and maintenance
details are synthetic and reproducible with seed `202604`; the sensor data and
failure labels come from AI4I. The notebook is
`notebooks/Day04_pandas_manipulation.ipynb`.

## Day 05: Data cleaning and preprocessing

Run the reproducible corruption and cleaning workflow with:

```powershell
.venv\Scripts\python.exe main_day05.py
```

It creates `data/raw/ai4i2020_messy.csv` and its injection manifest, then saves
the cleaned data to `data/processed/ai4i2020_clean.csv`. See
`reports/day05_summary.txt` and `reports/day05_cleaning_log.md` for the before /
after checks and each cleaning decision. Sensor boxplots are saved in
`reports/figures/`; the worked notebook is
`notebooks/Day05_data_cleaning.ipynb`.

## Day 06: Exploratory data analysis

Generate nine labeled EDA figures and a written interpretation with:

```powershell
.venv\Scripts\python.exe main_day06.py
```

The notebook is `notebooks/Day06_eda_visualization.ipynb`; charts are saved in
`reports/figures/day06/` and findings are in `reports/day06_insights.md`. The
plant and line fields are synthetic demonstration data, not operational facts.

## Day 07: Statistics and probability

Run the sensor profiles, correlation heatmap, fitted-normal plot, Bayes examples,
and Phase 1 report with:

```powershell
.venv\Scripts\python.exe main_day07.py
```

The Day 07 notebook is `notebooks/Day07_statistics_probability.ipynb`; the
summary is `reports/day07_summary.txt`, and the Phase 1 Days 01-07 submission is
`reports/phase1_report.md`. The statistical profile uses the original
`Machine failure` column; Bayes examples use any positive failure-mode flag to
match the Day 02 failure-rate definition.

## Progress
- [x] Day 01: Environment setup, Git repo, test notebook
- [x] Day 02: Core Python, modular CSV reader, sensor metrics, summary report
- [x] Day 03: NumPy arrays, linear algebra, Euclidean distance, anomaly score
- [x] Day 04: Pandas tables, validated merges, grouped summaries, pivot tables
- [x] Day 05: Data cleaning, missing values, duplicates, type conversion, outlier review
- [x] Day 06: EDA notebook, labeled charts, and written findings
- [x] Day 07: Statistical profiles, correlation analysis, Bayes examples, Phase 1 report
