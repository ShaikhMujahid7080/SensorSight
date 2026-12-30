"""Segment training sensor readings and summarize the Phase 2 clustering work."""

from pathlib import Path
import sys

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from sensorsight.clustering import choose_k, elbow_and_silhouette, run_pca
from sensorsight.pipeline import NUMERIC_COLUMNS, build_preprocessing_pipeline


def load_sensor_features():
    """Scale only the five sensor columns using the saved training IDs."""
    data = pd.read_csv(ROOT / "data/processed/ai4i2020_clean.csv").set_index("UDI")
    ids = pd.read_csv(ROOT / "data/processed/splits/train.csv")["UDI"]
    if not data.index.is_unique or not ids.is_unique:
        raise ValueError("Training identifiers must be unique.")
    train = data.loc[ids].copy()
    scaler = build_preprocessing_pipeline(NUMERIC_COLUMNS, [])
    X = scaler.fit_transform(train[NUMERIC_COLUMNS])
    return X, train


def save_figure(fig, path):
    """Save and close a labeled figure."""
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    X, train = load_sensor_features()
    figures = ROOT / "reports/figures/day14"
    figures.mkdir(parents=True, exist_ok=True)
    scores, models = elbow_and_silhouette(X)
    k, elbow = choose_k(scores)
    scores.to_csv(ROOT / "reports/day14_k_sweep.csv", index=False)
    labels = models[k].labels_
    pca, projected = run_pca(X)
    variance = pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].plot(scores.k, scores.inertia, "o-")
    axes[0].set(title="K-Means elbow", xlabel="Clusters k", ylabel="Inertia")
    axes[1].plot(scores.k, scores.silhouette, "o-")
    axes[1].set(title="Sampled silhouette", xlabel="Clusters k", ylabel="Silhouette score")
    for ax in axes:
        ax.axvline(k, color="darkorange", linestyle="--", label=f"Selected k={k}")
        ax.set_xticks(scores.k)
        ax.legend()
    save_figure(fig, figures / "elbow_silhouette.png")

    rng = np.random.default_rng(1414)
    sample = rng.choice(len(X), size=min(300, len(X)), replace=False)
    hierarchy = linkage(X[sample], method="ward")
    cut = (hierarchy[-k, 2] + hierarchy[-k + 1, 2]) / 2
    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(hierarchy, no_labels=True, color_threshold=cut, ax=ax)
    ax.axhline(cut, color="black", linestyle="--", label=f"Cut for about {k} clusters")
    ax.set(title="Ward hierarchy on a training sample", xlabel="Sample readings", ylabel="Linkage distance")
    ax.legend()
    save_figure(fig, figures / "dendrogram.png")

    # Failure flags are read only after fitting and choosing the clusters.
    failed = train[["TWF", "HDF", "PWF", "OSF", "RNF"]].any(axis=1).to_numpy(dtype=int)
    interpretation = pd.DataFrame({"cluster": labels, "failed": failed}).groupby("cluster").agg(
        rows=("failed", "size"), failures=("failed", "sum"), failure_rate=("failed", "mean"))
    interpretation.to_csv(ROOT / "reports/day14_cluster_rates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    scatter = axes[0].scatter(projected[:, 0], projected[:, 1], c=labels, cmap="tab10", s=9, alpha=0.5)
    axes[0].legend(*scatter.legend_elements(), title="Cluster")
    axes[0].set_title("K-Means clusters")
    for value, color, name in ((0, "#2878a0", "Healthy"), (1, "#d14936", "Failure")):
        mask = failed == value
        axes[1].scatter(projected[mask, 0], projected[mask, 1], s=9, alpha=0.5, color=color, label=name)
    axes[1].set_title("Actual failure labels")
    axes[1].legend()
    for ax in axes:
        ax.set(xlabel=f"PC1 ({variance[0]:.1%} variance)", ylabel=f"PC2 ({variance[1]:.1%} variance)")
    save_figure(fig, figures / "pca_clusters_failures.png")

    lines = ["SensorSight Day 14: Unsupervised learning and PCA",
             f"Training rows: {len(X)}. Features: five scaled sensors only.",
             "K-Means and PCA use training data. Failure flags are used only for interpretation.",
             f"Inertia elbow heuristic: k={elbow}. Selected k={k}.",
             "The elbow maximizes distance from the normalized endpoint line. Selection uses the",
             "highest sampled silhouette within one k of the elbow, with smaller k breaking ties.",
             f"Highest silhouette across the full sweep: k={int(scores.loc[scores.silhouette.idxmax(), 'k'])}.",
             "Silhouette uses a fixed random sample of up to 2,000 training readings.", "",
             scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "",
             f"Ward dendrogram: {len(sample)} training rows, cut at distance {cut:.4f} for about {k} groups.",
             f"Explained variance: PC1={variance[0]:.2%}, PC2={variance[1]:.2%}, total={variance.sum():.2%}.",
             "", "Failure rates by cluster (any positive failure-mode flag)",
             interpretation.to_string(float_format=lambda v: f"{v:.4%}"), "",
             f"Overall training failure rate: {failed.mean():.2%}.",
             f"Highest observed cluster failure rate: cluster {interpretation.failure_rate.idxmax()} "
             f"at {interpretation.failure_rate.max():.2%}.",
             "Cluster rates describe association in this training sample. PCA omits remaining variance."]
    report = "\n".join(lines) + "\n"
    (ROOT / "reports/day14_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
