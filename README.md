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

## Progress
- [x] Day 01: Environment setup, Git repo, test notebook
- [x] Day 02: Core Python, modular CSV reader, sensor metrics, summary report
