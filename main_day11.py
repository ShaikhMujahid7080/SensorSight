"""Train logistic classifiers and evaluate on the saved validation split."""

from pathlib import Path
import json
import sys

import joblib
import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from sensorsight.classification import (metrics_from_scratch, recall_focused_threshold,
                                        sigmoid, train_logistic)
from sensorsight.pipeline import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS

FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


def load_splits():
    """Load the Day 08 training and validation rows, checking split coverage."""
    data = pd.read_csv(ROOT / "data/processed/ai4i2020_clean.csv").set_index("UDI")
    ids = {name: pd.read_csv(ROOT / f"data/processed/splits/{name}.csv")["UDI"]
           for name in ("train", "validation", "test")}
    combined = pd.concat(ids.values(), ignore_index=True)
    if not data.index.is_unique or len(combined) != len(data) or combined.nunique() != len(data) or set(combined) != set(data.index):
        raise ValueError("Saved split IDs must cover the dataset exactly once.")
    return data.loc[ids["train"]], data.loc[ids["validation"]]


def target(frame):
    """Use any positive failure-mode flag, consistent with Day 08."""
    return frame[FLAGS].any(axis=1).astype(int).to_numpy()


def evaluate(y, probabilities, threshold, name):
    """Evaluate a probability threshold and verify the scratch metrics."""
    predicted = (probabilities >= threshold).astype(int)
    counts = metrics_from_scratch(y, predicted)
    precision = precision_score(y, predicted, zero_division=0)
    recall = recall_score(y, predicted, zero_division=0)
    f1 = f1_score(y, predicted, zero_division=0)
    if not np.allclose([counts["precision"], counts["recall"], counts["f1"]], [precision, recall, f1]):
        raise ValueError("Scratch and sklearn metrics disagree.")
    return {"model": name, "threshold": threshold, **counts,
            "roc_auc": roc_auc_score(y, probabilities),
            "average_precision": average_precision_score(y, probabilities)}


def save_figure(fig, directory, name):
    """Save and close a labeled figure."""
    fig.tight_layout()
    fig.savefig(directory / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    train, val = load_splits()
    y_train, y_val = target(train), target(val)
    models, probabilities = {}, {}
    for name, weight in (("Unweighted", None), ("Balanced", "balanced")):
        models[name] = train_logistic(train[FEATURES], y_train, class_weight=weight)
        probabilities[name] = models[name].predict_proba(val[FEATURES])[:, 1]

    threshold = recall_focused_threshold(y_val, probabilities["Balanced"])
    rows = [evaluate(y_val, probabilities[name], 0.5, name) for name in models]
    rows.append(evaluate(y_val, probabilities["Balanced"], threshold, "Balanced recall-focused"))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(ROOT / "reports/day11_metrics.csv", index=False)
    figures = ROOT / "reports/figures/day11"
    figures.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    z = np.linspace(-8, 8, 400)
    ax.plot(z, sigmoid(z))
    ax.set(title="Sigmoid probability mapping", xlabel="Linear score z", ylabel="Probability")
    save_figure(fig, figures, "sigmoid.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, row, proba in zip(axes, rows, (probabilities["Unweighted"], probabilities["Balanced"], probabilities["Balanced"])):
        pred = (proba >= row["threshold"]).astype(int)
        cm = confusion_matrix(y_val, pred, labels=[0, 1])
        display = ConfusionMatrixDisplay(cm, display_labels=["Healthy", "Failure"]).plot(ax=ax, colorbar=False, cmap="Blues")
        for (i, j), label in zip(np.ndindex(2, 2), ("TN", "FP", "FN", "TP")):
            display.text_[i, j].set_text(f"{label}\n{cm[i, j]}")
        ax.set_title(f'{row["model"]}\nThreshold {row["threshold"]:.3f}')
    save_figure(fig, figures, "confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, proba in probabilities.items():
        fpr, tpr, _ = roc_curve(y_val, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_val, proba):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random")
    ax.set(title="Validation ROC", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    save_figure(fig, figures, "roc.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, proba in probabilities.items():
        precision, recall, thresholds = precision_recall_curve(y_val, proba)
        axes[0].plot(recall, precision, label=f"{name} (AP={average_precision_score(y_val, proba):.3f})")
        if name == "Balanced":
            axes[1].plot(thresholds, precision[:-1], label="Precision")
            axes[1].plot(thresholds, recall[:-1], label="Recall")
            axes[1].axvline(threshold, color="black", linestyle="--", label=f"Selected {threshold:.3f}")
    axes[0].axhline(y_val.mean(), color="gray", linestyle="--", label="Failure prevalence")
    axes[0].set(title="Validation precision-recall", xlabel="Recall", ylabel="Precision")
    axes[1].set(title="Balanced model thresholds", xlabel="Threshold", ylabel="Score")
    for ax in axes:
        ax.legend()
    save_figure(fig, figures, "precision_recall.png")

    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(models["Balanced"], model_dir / "day11_logistic.joblib")
    (model_dir / "day11_threshold.json").write_text(json.dumps({
        "threshold": threshold, "target": "any positive failure-mode flag",
        "selection": "maximum validation precision with recall >= 0.90 and threshold < 0.5",
        "features": FEATURES}, indent=2) + "\n", encoding="utf-8")
    selected = rows[-1]
    lines = ["SensorSight Day 11 logistic regression",
             f"Training: {len(y_train)} rows, {y_train.sum()} failures ({y_train.mean():.2%})",
             f"Validation: {len(y_val)} rows, {y_val.sum()} failures ({y_val.mean():.2%})",
             f"Always-healthy validation accuracy: {1-y_val.mean():.2%}",
             "Target: any positive TWF/HDF/PWF/OSF/RNF flag. Test split held out.",
             "Preprocessing and both classifiers fit on training rows only.", "",
             metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "",
             f"Selected balanced threshold: {threshold:.6f}",
             "Maximize validation precision with recall >= 0.90 and threshold < 0.5.",
             f'Selected threshold catches {selected["tp"]} failures, misses {selected["fn"]}, '
             f'and triggers {selected["fp"]} false alarms.',
             "Missed failures can be costly. Review the inspection workload before deploying.",
             "Threshold selection uses validation labels; final performance needs an untouched test set.",
             "Balanced probabilities may be uncalibrated; validate calibration before interpreting risk."]
    report = "\n".join(lines) + "\n"
    (ROOT / "reports/day11_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
