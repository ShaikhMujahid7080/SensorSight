"""Compare decision trees and SVMs on the saved validation split."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.tree import export_text, plot_tree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from main_day11 import FEATURES, load_splits, target
from sensorsight.classification import metrics_from_scratch, train_decision_tree, train_svm
from sensorsight.pipeline import NUMERIC_COLUMNS

DEPTHS = (2, 3, 5, 8, None)
BOUNDARY_COLUMNS = ("Rotational speed [rpm]", "Torque [Nm]")


def score(name, y, prediction):
    """Calculate binary validation or test metrics."""
    return {"model": name, **metrics_from_scratch(y, prediction),
            "accuracy": float(accuracy_score(y, prediction))}


def load_features():
    """Reuse the Day 11 pipeline's training-fitted preprocessing."""
    train, val = load_splits()
    logistic = joblib.load(ROOT / "models/day11_logistic.joblib")
    preprocessing = logistic.named_steps["preprocessing"]
    return (preprocessing.transform(train[FEATURES]), target(train),
            preprocessing.transform(val[FEATURES]), target(val),
            logistic.predict(val[FEATURES]), preprocessing)


def run_comparison():
    """Select the tree on validation F1 and train both SVM kernels."""
    X, y, Xv, yv, logistic_pred, preprocessing = load_features()
    trees, rows = {}, []
    for criterion in ("gini", "entropy"):
        for depth in DEPTHS:
            tree = train_decision_tree(X, y, criterion, depth)
            trees[(criterion, depth)] = tree
            rows.append({"criterion": criterion, "depth": "None" if depth is None else str(depth),
                         **score("Decision Tree", yv, tree.predict(Xv)),
                         "train_f1": metrics_from_scratch(y, tree.predict(X))["f1"],
                         "leaves": tree.get_n_leaves()})
    sweep = pd.DataFrame(rows)
    best_index = max(range(len(rows)), key=lambda i: (rows[i]["f1"], rows[i]["recall"],
                    -(int(rows[i]["depth"]) if rows[i]["depth"] != "None" else float("inf")),
                    rows[i]["criterion"] == "gini"))
    chosen = rows[best_index]
    depth = None if chosen["depth"] == "None" else int(chosen["depth"])
    tree = trees[(chosen["criterion"], depth)]
    linear, rbf = train_svm(X, y, "linear"), train_svm(X, y, "rbf")
    predictions = {"Decision Tree": tree.predict(Xv), "SVM linear": linear.predict(Xv),
                   "SVM RBF": rbf.predict(Xv)}
    results = pd.DataFrame([score(name, yv, pred) for name, pred in predictions.items()])
    previous = pd.read_csv(ROOT / "reports/day12_metrics.csv")
    comparison = pd.concat([previous, results], ignore_index=True)
    return (sweep, chosen, tree, linear, rbf, results, comparison, predictions,
            X, y, Xv, yv, logistic_pred, preprocessing)


def save_figure(fig, path):
    """Save and close a labeled figure."""
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_boundaries(X, y, chosen, directory):
    """Fit illustrative models using only speed and torque."""
    columns = [NUMERIC_COLUMNS.index(name) for name in BOUNDARY_COLUMNS]
    two = X[:, columns]
    depth = None if chosen["depth"] == "None" else int(chosen["depth"])
    models = [("Decision Tree", train_decision_tree(two, y, chosen["criterion"], depth)),
              ("SVM linear", train_svm(two, y, "linear")),
              ("SVM RBF", train_svm(two, y, "rbf"))]
    low, high = two.min(axis=0) - 0.2, two.max(axis=0) + 0.2
    xx, yy = np.meshgrid(np.linspace(low[0], high[0], 160), np.linspace(low[1], high[1], 160))
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    for ax, (name, model) in zip(axes, models):
        region = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5], colors=["#c9e4f5", "#f5c9bd"], alpha=0.8)
        for label, color in ((0, "#23668a"), (1, "#ae3626")):
            ax.scatter(two[y == label, 0], two[y == label, 1], s=8, alpha=0.35,
                       color=color, label="Failure" if label else "Healthy")
        ax.set(title=name, xlabel="Speed [standardized]", ylabel="Torque [standardized]")
    axes[-1].legend()
    fig.suptitle("Illustrative boundaries fitted on two features")
    save_figure(fig, directory / "decision_boundaries_2d.png")


def evaluate_held_out():
    """Evaluate the locked validation F1 tree once and record the result."""
    output = ROOT / "reports/day13_held_out.json"
    if output.exists():
        raise SystemExit(f"Held-out result already recorded at {output}; use the saved result.")
    model_path = ROOT / "models/day13_selected_tree.joblib"
    selection = json.loads((ROOT / "models/day13_selection.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if digest != selection["model_sha256"]:
        raise ValueError("Selected model changed after it was locked.")
    model = joblib.load(model_path)
    data = pd.read_csv(ROOT / "data/processed/ai4i2020_clean.csv").set_index("UDI")
    ids = pd.read_csv(ROOT / "data/processed/splits/test.csv")["UDI"]
    test = data.loc[ids]
    result = score("Decision Tree", target(test), model.predict(test[FEATURES]))
    validation = selection["validation"]
    record = {"model_sha256": digest, "selection": selection,
              "test_rows": len(test), "test": result,
              "validation": validation,
              "test_minus_validation": {key: result[key] - float(validation[key]) for key in ("precision", "recall", "f1")}}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps(record, indent=2))


def main():
    (sweep, chosen, tree, linear, rbf, results, comparison, predictions,
     X, y, Xv, yv, logistic_pred, preprocessing) = run_comparison()
    directory = ROOT / "reports/figures/day13"
    directory.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(ROOT / "reports/day13_depth_sweep.csv", index=False)
    comparison.to_csv(ROOT / "reports/day13_model_comparison.csv", index=False)
    names = [name.split("__", 1)[-1] for name in preprocessing.get_feature_names_out()]
    importance = pd.DataFrame({"feature": names, "importance": tree.feature_importances_}).sort_values("importance", ascending=False)
    importance.to_csv(ROOT / "reports/day13_feature_importance.csv", index=False)
    root_feature = names[tree.tree_.feature[0]] if tree.tree_.feature[0] >= 0 else "leaf"
    held_out = ROOT / "reports/day13_held_out.json"
    if not held_out.exists():
        model_path = ROOT / "models/day13_selected_tree.joblib"
        joblib.dump(Pipeline([("preprocessing", preprocessing), ("classifier", tree)]), model_path)
        selection = {"model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                     "criterion": chosen["criterion"], "depth": chosen["depth"],
                     "selection_rule": "Highest tree validation F1, then recall, then smaller depth",
                     "validation": {key: float(chosen[key]) for key in ("precision", "recall", "f1")}}
        (ROOT / "models/day13_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    (ROOT / "reports/day13_tree.txt").write_text(export_text(tree, feature_names=names, max_depth=4), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 5))
    for criterion in ("gini", "entropy"):
        subset = sweep[sweep.criterion == criterion]
        ax.plot(range(len(DEPTHS)), subset.f1, "o-", label=criterion)
    ax.set_xticks(range(len(DEPTHS)), ["2", "3", "5", "8", "None"])
    ax.set(title="Decision tree validation F1", xlabel="Maximum depth", ylabel="F1")
    ax.legend()
    save_figure(fig, directory / "depth_sweep.png")

    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(tree, feature_names=names, class_names=["Healthy", "Failure"],
              filled=True, max_depth=3, fontsize=8, ax=ax)
    ax.set_title("Selected tree, first four levels")
    save_figure(fig, directory / "selected_tree.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, prediction) in zip(axes, predictions.items()):
        ConfusionMatrixDisplay(confusion_matrix(yv, prediction, labels=[0, 1]),
                               display_labels=["Healthy", "Failure"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    save_figure(fig, directory / "confusion_matrices.png")
    plot_boundaries(X, y, chosen, directory)

    lines = ["SensorSight Day 13: Decision Trees and SVM",
             "Target: any positive TWF/HDF/PWF/OSF/RNF flag. Training-fitted Day 11 preprocessing reused.",
             f"Training: {len(y)} rows, {y.sum()} failures. Validation: {len(yv)} rows, {yv.sum()} failures.",
             "All trees and SVMs use balanced class weights. SVM C=1, RBF gamma=scale.",
             f'Selected tree: {chosen["criterion"]}, depth={chosen["depth"]}, F1={chosen["f1"]:.4f}.',
             "Selection uses validation F1, then recall, then smaller depth.",
             f"Root split feature: {root_feature} (numeric splits use standardized values).",
             "Top feature importances:", importance.head(8).to_string(index=False), "",
             "Depth sweep", sweep.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "",
             "Validation comparison", comparison.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
             "", f"Linear SVM support vectors: {linear.n_support_.sum()}; RBF: {rbf.n_support_.sum()}.",
             "Boundary plots use separate models fitted on speed and torque only.",
             "The tree makes axis-aligned cuts, the linear SVM has a straight boundary,",
             "and the RBF SVM can form curved regions in this two-feature view.",
             f'Selected tree training F1={chosen["train_f1"]:.4f}, validation F1={chosen["f1"]:.4f}.',
             "The training-validation gap indicates overfitting risk.",
             "RBF SVM catches more validation failures, while the selected tree has higher F1.",
             "The full models use all preprocessed features. Tree importance reflects impurity reduction."]
    if held_out.exists():
        record = json.loads(held_out.read_text(encoding="utf-8"))
        lines += ["", "One-time held-out selected tree check", json.dumps(record, indent=2)]
    else:
        lines += ["", "Held-out test remains unused. Run with --evaluate-test to record the locked tree check."]
    report = "\n".join(lines) + "\n"
    (ROOT / "reports/day13_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-test", action="store_true", help="Record the locked selected tree test result once")
    args = parser.parse_args()
    if args.evaluate_test:
        evaluate_held_out()
    else:
        main()
