"""Run regularization sweeps and a polynomial generalization experiment."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from main_day09 import SPEED, TORQUE, WEAR, WEAR_FEATURES, load_splits, scaled_features
from sensorsight.regularization import alpha_sweep


def polynomial_features(train, validation, degree):
    """Scale speed and polynomial columns using training data only."""
    transform = make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False), StandardScaler())
    return transform.fit_transform(train[[SPEED]]), transform.transform(validation[[SPEED]])


def degree_experiment(train, validation, label):
    """Measure unregularized fits of increasing degree on a fixed split."""
    rows = []
    y = train[TORQUE].to_numpy(dtype=float)
    yv = validation[TORQUE].to_numpy(dtype=float)
    for degree in range(1, 11):
        x, xv = polynomial_features(train, validation, degree)
        model = LinearRegression().fit(x, y)
        rows.append({"sample": label, "degree": degree,
                     "train_mse": mean_squared_error(y, model.predict(x)),
                     "val_mse": mean_squared_error(yv, model.predict(xv)),
                     "train_r2": r2_score(y, model.predict(x)),
                     "val_r2": r2_score(yv, model.predict(xv))})
    return pd.DataFrame(rows)


def save_figure(fig, directory, name):
    """Save and close a figure."""
    fig.tight_layout()
    fig.savefig(directory / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sweep(scores, coefficients, name, figures):
    """Plot validation MSE and coefficient paths for positive alpha."""
    fig, ax = plt.subplots(figsize=(8, 5))
    baseline = scores.loc[scores.model.eq("Linear"), "val_mse"].iloc[0]
    ax.axhline(baseline, color="black", linestyle="--", label="Linear baseline")
    for model in ("Ridge", "Lasso"):
        subset = scores[(scores.model == model) & (scores.alpha > 0)].sort_values("alpha")
        ax.plot(subset.alpha, subset.val_mse, marker="o", label=model)
        best = subset.loc[subset.val_mse.idxmin()]
        ax.scatter(best.alpha, best.val_mse, s=100, facecolors="none", edgecolors="red", zorder=5)
        ax.annotate(f"{model} best α={best.alpha:g}", (best.alpha, best.val_mse),
                    xytext=(5, 8 if model == "Ridge" else -17), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    if name.endswith("80rows"):
        ax.set_yscale("log")
    ax.set(xlabel="Alpha (log scale)", ylabel="Validation MSE", title=f"Regularization: {name}")
    ax.legend()
    save_figure(fig, figures, f"{name}_validation.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, model in zip(axes, ("Ridge", "Lasso")):
        subset = coefficients[(coefficients.model == model) & (coefficients.alpha > 0)]
        for feature, values in subset.groupby("feature"):
            values = values.sort_values("alpha")
            ax.plot(values.alpha, values.coefficient, marker=".", label=feature)
        ax.set_xscale("log")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(title=model, xlabel="Alpha (log scale)", ylabel="Coefficient")
        ax.legend(fontsize=7)
    fig.suptitle(f"Coefficient paths: {name}")
    save_figure(fig, figures, f"{name}_coefficients.png")


def main():
    train, val = load_splits()
    figures = ROOT / "reports/figures/day10"
    figures.mkdir(parents=True, exist_ok=True)
    small = train.sample(n=80, random_state=1010)
    degree_scores = pd.concat([degree_experiment(train, val, "full"),
                               degree_experiment(small, val, "80 rows")], ignore_index=True)
    degree_scores.to_csv(ROOT / "reports/day10_degree_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, label in zip(axes, ("full", "80 rows")):
        subset = degree_scores[degree_scores["sample"] == label]
        ax.plot(subset.degree, subset.train_mse, "o-", label="Training")
        ax.plot(subset.degree, subset.val_mse, "o-", label="Validation")
        ax.set_yscale("log")
        ax.set(title=f"Unregularized polynomial, {label}", xlabel="Degree", ylabel="MSE (log scale)")
        ax.legend()
    save_figure(fig, figures, "degree_comparison.png")

    xp, xpv = polynomial_features(train, val, 8)
    xs, xsv = polynomial_features(small, val, 8)
    xm, xmv = scaled_features(train, val, WEAR_FEATURES)
    scenarios = [
        ("torque_degree8", xp, train[TORQUE].to_numpy(), xpv, val[TORQUE].to_numpy(),
         [f"speed^{i}" for i in range(1, 9)]),
        ("torque_degree8_80rows", xs, small[TORQUE].to_numpy(), xsv, val[TORQUE].to_numpy(),
         [f"speed^{i}" for i in range(1, 9)]),
        ("tool_wear", xm, train[WEAR].to_numpy(), xmv, val[WEAR].to_numpy(), WEAR_FEATURES),
    ]
    all_scores, all_coefficients = [], []
    for name, x, y, xv, yv, features in scenarios:
        scores, models = alpha_sweep(x, y, xv, yv)
        scores.insert(0, "scenario", name)
        coefficient_rows = [{"scenario": name, "model": model, "alpha": alpha,
                             "feature": feature, "coefficient": float(coef)}
                            for (model, alpha), estimator in models.items()
                            for feature, coef in zip(features, estimator.coef_)]
        coefficients = pd.DataFrame(coefficient_rows)
        plot_sweep(scores, coefficients, name, figures)
        all_scores.append(scores)
        all_coefficients.append(coefficients)
    scores = pd.concat(all_scores, ignore_index=True)
    coefficients = pd.concat(all_coefficients, ignore_index=True)
    scores.to_csv(ROOT / "reports/day10_alpha_sweep.csv", index=False)
    coefficients.to_csv(ROOT / "reports/day10_coefficients.csv", index=False)

    lines = ["SensorSight Day 10 regularization", "Training-only preprocessing; validation scores select alpha.",
             "Test split held out. Alpha 0 uses the equivalent OLS solution for both penalties.",
             "Torque uses degree 8; the 80-row experiment uses a fixed training subset (seed 1010).",
             "The tool-wear target has different units and is evaluated separately.", ""]
    for name, group in scores.groupby("scenario", sort=False):
        lines += [name, group.drop(columns="scenario").to_string(index=False, float_format=lambda v: f"{v:.5g}")]
        for model in ("Ridge", "Lasso"):
            candidates = group[(group.model == model) & (group.alpha > 0) & group.converged]
            if not candidates.empty:
                best = candidates.loc[candidates.val_mse.idxmin()]
                lines.append(f"Best converged positive-alpha {model}: alpha={best.alpha:g}, validation MSE={best.val_mse:.5g}")
        lines.append("")
    lines += ["Unregularized degree comparison", degree_scores.to_string(index=False, float_format=lambda v: f"{v:.5g}"),
              "", "Lasso coefficient examples (standardized features)"]
    for name in scores.scenario.unique():
        for alpha in (0.001, 0.1, 10):
            values = coefficients[(coefficients.scenario == name) & (coefficients.model == "Lasso") &
                                  (coefficients.alpha == alpha)]
            vector = np.array2string(values.coefficient.to_numpy(), precision=4, suppress_small=True)
            lines.append(f"{name}, alpha={alpha:g}: {vector}, exact zeros={(values.coefficient == 0).sum()}")
    lines += ["", "Lasso coefficients at each alpha are in day10_coefficients.csv.",
              "Feature order is recorded in the coefficient CSV.",
              "The full-data degree sweep shows lower training error with only modest validation changes.",
              "The 80-row degree sweep shows severe extrapolation and high variance at high degrees.",
              "Regularization reduces that instability; a lower-degree model can still perform better.",
              "Ridge uses squared L2 penalty; Lasso uses L1 penalty. Their alpha scales differ.",
              "Inspect convergence flags before interpreting Lasso scores. High degree features can be collinear.",
              "The smaller sample illustrates variance; the full-data results may show less overfitting."]
    report = "\n".join(lines) + "\n"
    (ROOT / "reports/day10_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
