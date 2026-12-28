"""Compare KNN, Gaussian Naive Bayes and Day 11 logistic regression."""

from pathlib import Path
from time import perf_counter
import sys

import joblib
import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from main_day11 import FEATURES, load_splits, target
from sensorsight.classification import metrics_from_scratch, train_knn, train_logistic, train_naive_bayes

K_VALUES = (1, 3, 5, 7, 9, 15, 25)


def load_features():
    """Reuse the Day 11 pipeline fitted on the Day 08 training split."""
    train, val = load_splits()
    model_path = ROOT / "models/day11_logistic.joblib"
    if model_path.exists():
        logistic = joblib.load(model_path)
    else:
        logistic = train_logistic(train[FEATURES], target(train), class_weight="balanced")
    preprocessing = logistic.named_steps["preprocessing"]
    return (preprocessing.transform(train[FEATURES]), target(train),
            preprocessing.transform(val[FEATURES]), target(val),
            logistic.predict(val[FEATURES]))


def score(y_true, prediction):
    """Return validation metrics with failure as the positive class."""
    return {**metrics_from_scratch(y_true, prediction), "accuracy": float(accuracy_score(y_true, prediction))}


def timed_predict(model, X, repeats=5):
    """Return predictions and median warm prediction time in seconds."""
    model.predict(X)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        prediction = model.predict(X)
        times.append(perf_counter() - start)
    return prediction, float(np.median(times))


def run_comparison():
    """Select K by validation F1 and compare all models on the same rows."""
    X_train, y_train, X_val, y_val, logistic_pred = load_features()
    candidates, sweep = {}, []
    for k in K_VALUES:
        model, fit_time = train_knn(X_train, y_train, k)
        prediction = model.predict(X_val)
        candidates[k] = (model, fit_time)
        sweep.append({"k": k, **score(y_val, prediction)})
    sweep = pd.DataFrame(sweep)
    best = sweep.sort_values(["f1", "recall", "k"], ascending=[False, False, True]).iloc[0]
    best_k = int(best["k"])
    knn, knn_fit = candidates[best_k]
    nb, nb_fit = train_naive_bayes(X_train, y_train)
    knn_pred, knn_time = timed_predict(knn, X_val)
    nb_pred, nb_time = timed_predict(nb, X_val)
    predictions = {"Logistic (balanced, 0.5)": logistic_pred, f"KNN (k={best_k})": knn_pred, "Gaussian NB": nb_pred}
    results = pd.DataFrame([{"model": name, **score(y_val, pred)} for name, pred in predictions.items()])
    timings = pd.DataFrame([{"model": f"KNN (k={best_k})", "fit_ms": knn_fit * 1000, "predict_ms": knn_time * 1000},
                            {"model": "Gaussian NB", "fit_ms": nb_fit * 1000, "predict_ms": nb_time * 1000}])
    return sweep, results, timings, y_val, predictions, best_k


def main():
    sweep, results, timings, y_val, predictions, best_k = run_comparison()
    figures = ROOT / "reports/figures/day12"
    figures.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(ROOT / "reports/day12_k_sweep.csv", index=False)
    results.to_csv(ROOT / "reports/day12_metrics.csv", index=False)
    timings.to_csv(ROOT / "reports/day12_timings.csv", index=False)
    speed_comparison = timings.merge(results[["model", "accuracy", "recall", "f1"]], on="model", validate="one_to_one")
    speed_comparison.to_csv(ROOT / "reports/day12_speed_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for metric in ("precision", "recall", "f1"):
        ax.plot(sweep.k, sweep[metric], marker="o", label=metric.upper())
    ax.axvline(best_k, linestyle="--", color="gray", label=f"Selected k={best_k}")
    ax.set(title="KNN validation scores", xlabel="Number of neighbors k", ylabel="Score", ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "k_selection.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, pred) in zip(axes, predictions.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_val, pred, labels=[0, 1]),
                               display_labels=["Healthy", "Failure"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    lines = ["SensorSight Day 12: KNN and Gaussian Naive Bayes",
             "Target: any positive TWF/HDF/PWF/OSF/RNF flag, as on Day 11.",
             f"Validation: {len(y_val)} rows, {y_val.sum()} failures ({y_val.mean():.2%}). Test held out.",
             "Day 08 scaling and encoding from the Day 11 training-fitted pipeline are reused.",
             "KNN uses Euclidean distance and uniform voting. Select k by F1, then recall, then smaller k.",
             f"Selected k={best_k} because it has the best validation F1 under this rule.", "",
             "K sweep", sweep.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "",
             "Model comparison (failure is positive)",
             results.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "",
             "Speed and accuracy comparison (times in milliseconds)",
             speed_comparison.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
             "Fit times measure one estimator fit. Prediction times are medians of five warm runs",
             "on the full validation batch. Preprocessing is excluded. Timings depend on hardware.",
             f"Measured KNN prediction time was {timings.predict_ms.iloc[0]:.3f} ms versus "
             f"{timings.predict_ms.iloc[1]:.3f} ms for Gaussian NB.",
             "Compare recall alongside F1 when choosing a failure alert model.",
             "KNN stores training points and computes distances at prediction time.",
             "Gaussian NB estimates class means and variances during fit.",
             "Gaussian NB treats encoded Type columns as continuous approximations.",
             "Validation selects k, so its score may be optimistic. Evaluate once on the held-out test set later."]
    report = "\n".join(lines) + "\n"
    (ROOT / "reports/day12_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
