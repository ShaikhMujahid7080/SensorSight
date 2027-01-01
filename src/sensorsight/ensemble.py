"""Random Forest training and feature importance plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def train_random_forest(X_train, y_train, n_estimators=300):
    """Fit a balanced bootstrap forest and calculate out-of-bag predictions."""
    forest = RandomForestClassifier(n_estimators=n_estimators, bootstrap=True,
                                    class_weight="balanced_subsample", oob_score=True,
                                    random_state=1515, n_jobs=1)
    return forest.fit(X_train, y_train)


def plot_top_features(importances, output, top_n=10):
    """Save a horizontal chart of up to top_n available features."""
    top = importances.sort_values("importance", ascending=False).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top["feature"], top["importance"], color="steelblue")
    ax.set(title=f"Random Forest feature importance (top {len(top)})",
           xlabel="Mean decrease in impurity", ylabel="Feature")
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
