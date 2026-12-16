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

## Progress
- [x] Day 01: Environment setup, Git repo, test notebook
- [x] Day 02: Core Python, modular CSV reader, sensor metrics, summary report
- [x] Day 03: NumPy arrays, linear algebra, Euclidean distance, anomaly score
