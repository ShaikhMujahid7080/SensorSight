"""Train a Random Forest and report validation and out-of-bag results."""

from pathlib import Path
import sys

import joblib
import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from main_day11 import FEATURES, load_splits, target
from sensorsight.classification import metrics_from_scratch
from sensorsight.ensemble import plot_top_features, train_random_forest


def run_forest():
    """Reuse the training-fitted Day 11 preprocessing and fit on training rows."""
    train, val = load_splits()
    preprocessing = joblib.load(ROOT / "models/day11_logistic.joblib").named_steps["preprocessing"]
    X = preprocessing.transform(train[FEATURES])
    Xv = preprocessing.transform(val[FEATURES])
    y, yv = target(train), target(val)
    forest = train_random_forest(X, y)
    predicted = forest.predict(Xv)
    metrics = {"model": "Random Forest", **metrics_from_scratch(yv, predicted),
               "accuracy": float(accuracy_score(yv, predicted))}
    names = [name.split("__", 1)[-1] for name in preprocessing.get_feature_names_out()]
    importance = pd.DataFrame({"feature": names, "importance": forest.feature_importances_})
    importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)
    return forest, metrics, importance, y, yv


def main():
    forest, metrics, importance, y, yv = run_forest()
    oob = forest.oob_decision_function_
    valid = oob.sum(axis=1) > 0
    oob_pred = forest.classes_[np.argmax(oob[valid], axis=1)]
    oob_metrics = metrics_from_scratch(y[valid], oob_pred)
    comparison = pd.concat([pd.read_csv(ROOT / "reports/day13_model_comparison.csv"),
                            pd.DataFrame([metrics])], ignore_index=True)
    comparison.to_csv(ROOT / "reports/day15_model_comparison.csv", index=False)
    importance.to_csv(ROOT / "reports/day15_feature_importance.csv", index=False)
    plot_top_features(importance, ROOT / "reports/figures/day15/feature_importance.png")
    fig, ax = plt.subplots(figsize=(6, 5))
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    ConfusionMatrixDisplay(matrix, display_labels=["Healthy", "Failure"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Random Forest validation confusion matrix")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/day15/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    tree = pd.read_csv(ROOT / "reports/day13_feature_importance.csv")
    ranking = importance.merge(tree, on="feature", suffixes=("_forest", "_tree"))
    ranking["rank_forest"] = ranking.importance_forest.rank(ascending=False, method="min").astype(int)
    ranking["rank_tree"] = ranking.importance_tree.rank(ascending=False, method="min").astype(int)
    ranking.to_csv(ROOT / "reports/day15_tree_comparison.csv", index=False)
    lines = ["SensorSight Day 15 Random Forest",
             f"Training: {len(y)} rows, {y.sum()} failures. Validation: {len(yv)} rows, {yv.sum()} failures.",
             f"Trees: {forest.n_estimators}; class_weight=balanced_subsample; bootstrap=True; seed=1515.",
             "Day 11 training-fitted preprocessing and saved split reused. Test data excluded.",
             f"Validation precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, "
             f"F1={metrics['f1']:.4f}, accuracy={metrics['accuracy']:.4f}.",
             f"Validation confusion counts: TN={metrics['tn']}, FP={metrics['fp']}, "
             f"FN={metrics['fn']}, TP={metrics['tp']}.",
             f"OOB accuracy={forest.oob_score_:.4f}; OOB error={1-forest.oob_score_:.4f}.",
             f"OOB recall={oob_metrics['recall']:.4f}, F1={oob_metrics['f1']:.4f}; "
             f"{int(valid.sum())} rows received OOB votes.",
             "OOB accuracy can look high with rare failures. Use recall and F1 alongside it.",
             "", "Feature importance", importance.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
             "", "Day 13 tree comparison", ranking.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
             f"The forest ranks {importance.feature.iloc[0]} first by impurity importance.",
             "The Day 13 tree split first on rotational speed. Both rank torque, speed and wear highest.",
             "", f"The chart shows all {len(importance)} available encoded features, up to the requested top 10.",
             "Importance measures impurity reduction. Correlated features can share importance.",
             "OOB estimates use trees whose bootstrap samples excluded each row.",
             "Validation results guide comparison. The Day 13 test check already used the test split."]
    report = "\n".join(lines) + "\n"
    (ROOT / "reports/day15_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
