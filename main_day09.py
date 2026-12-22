"""Train and evaluate Day 09 regression models on the saved validation split."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from sensorsight.pipeline import build_preprocessing_pipeline
from sensorsight.regression import gradient_descent, mse

SPEED = "Rotational speed [rpm]"
TORQUE = "Torque [Nm]"
WEAR = "Tool wear [min]"
WEAR_FEATURES = ["Air temperature [K]", "Process temperature [K]", SPEED, TORQUE]


def load_splits():
    """Load and validate the saved Day 08 identifiers."""
    data = pd.read_csv(ROOT / "data/processed/ai4i2020_clean.csv").set_index("UDI")
    ids = {name: pd.read_csv(ROOT / f"data/processed/splits/{name}.csv")["UDI"]
           for name in ("train", "validation", "test")}
    combined = pd.concat(ids.values(), ignore_index=True)
    if not data.index.is_unique or len(combined) != len(data) or combined.nunique() != len(data) or set(combined) != set(data.index):
        raise ValueError("Saved split IDs must cover the dataset exactly once.")
    return data.loc[ids["train"]], data.loc[ids["validation"]]


def scaled_features(train, validation, columns):
    """Fit the Day 08 numeric preprocessing branch on training features only."""
    transformer = build_preprocessing_pipeline(columns, [])
    return (transformer.fit_transform(train[columns]),
            transformer.transform(validation[columns]))


def evaluate(name, target, truth, prediction):
    """Calculate validation regression metrics."""
    squared = mean_squared_error(truth, prediction)
    if not np.isclose(squared, mse(truth, prediction)):
        raise ValueError("NumPy and sklearn MSE disagree.")
    return {"Model": name, "Target": target, "MAE": mean_absolute_error(truth, prediction),
            "MSE": squared, "RMSE": np.sqrt(squared), "R2": r2_score(truth, prediction)}


def save_figure(fig, directory, name):
    """Save a labeled figure."""
    fig.tight_layout()
    fig.savefig(directory / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    train, val = load_splits()
    figures = ROOT / "reports/figures/day09"
    figures.mkdir(parents=True, exist_ok=True)
    x, xv = scaled_features(train, val, [SPEED])
    y = train[TORQUE].to_numpy(dtype=float)
    yv = val[TORQUE].to_numpy(dtype=float)
    w, b, costs = gradient_descent(x[:, 0], y)
    if np.any(np.diff(costs) > 1e-9):
        raise ValueError("Gradient descent cost increased; check the learning rate.")
    gd = w * xv[:, 0] + b
    linear = LinearRegression().fit(x, y).predict(xv)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    xp = poly.fit_transform(x)
    xpv = poly.transform(xv)
    quadratic = LinearRegression().fit(xp, y).predict(xpv)

    xm, xmv = scaled_features(train, val, WEAR_FEATURES)
    wear = val[WEAR].to_numpy(dtype=float)
    multiple = LinearRegression().fit(xm, train[WEAR]).predict(xmv)
    rows = [
        evaluate("Simple linear (gradient descent)", TORQUE, yv, gd),
        evaluate("Simple linear (sklearn)", TORQUE, yv, linear),
        evaluate("Polynomial degree 2", TORQUE, yv, quadratic),
        evaluate("Multiple linear", WEAR, wear, multiple),
    ]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(ROOT / "reports/day09_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    order = np.argsort(val[SPEED].to_numpy())
    ax.scatter(val[SPEED], yv, s=9, alpha=0.25, label="Validation readings")
    ax.plot(val[SPEED].to_numpy()[order], linear[order], label="Linear fit", color="darkorange")
    ax.plot(val[SPEED].to_numpy()[order], quadratic[order], label="Degree 2 fit", color="seagreen")
    ax.set(xlabel=SPEED, ylabel=TORQUE, title="Speed and torque with training fits")
    ax.legend()
    save_figure(fig, figures, "speed_torque.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(len(costs)), costs)
    ax.set(xlabel="Iteration", ylabel="Half mean squared error", title="Gradient descent training cost")
    save_figure(fig, figures, "cost_curve.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, row, truth, prediction in zip(axes.flat, rows, (yv, yv, yv, wear), (gd, linear, quadratic, multiple)):
        ax.scatter(prediction, truth - prediction, s=9, alpha=0.3)
        ax.axhline(0, color="darkorange", linewidth=1)
        ax.set(title=row["Model"], xlabel=f'Predicted {row["Target"]}', ylabel="Residual (same units)")
    save_figure(fig, figures, "residuals.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(yv - quadratic, bins=35, color="steelblue", edgecolor="white")
    ax.axvline(0, color="darkorange")
    ax.set(xlabel="Torque residual [Nm]", ylabel="Count", title="Quadratic validation residuals")
    save_figure(fig, figures, "residual_histogram.png")

    best = metrics.iloc[:3].sort_values("R2", ascending=False).iloc[0]
    lines = ["SensorSight Day 09 regression", f"Training rows: {len(train)}; validation rows: {len(val)}",
             "Test split held out. Numeric preprocessing fitted on training rows only.",
             "Speed is standardized for gradient descent and sklearn models.",
             f"Training cost: {costs[0]:.4f} -> {costs[-1]:.4f}",
             f"Maximum validation difference, GD vs linear: {np.max(np.abs(gd-linear)):.6f} Nm",
             "", metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
             "", f"Best torque model by validation R2: {best['Model']} ({best['R2']:.4f}).",
             f"Quadratic vs linear torque RMSE: {rows[2]['RMSE']:.4f} vs {rows[1]['RMSE']:.4f} Nm.",
             "The quadratic term can capture curvature in the speed-torque relationship.",
             f"Mean validation residuals: linear={np.mean(yv-linear):.4f} Nm, "
             f"quadratic={np.mean(yv-quadratic):.4f} Nm, tool wear={np.mean(wear-multiple):.4f} min.",
             f"Multiple-model tool-wear R2 is {rows[3]['R2']:.4f}; the sensors provide little "
             "linear predictive signal for wear on this split.",
             "Tool-wear R2 describes a different target and is not a direct model ranking.",
             "Residuals are actual minus predicted. Inspect residual plots for structure.",
             "Validation results guide model selection; reserve the test set for final evaluation."]
    report = "\n".join(lines) + "\n"
    (ROOT / "reports/day09_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
