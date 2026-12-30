"""Clustering and projection helpers for scaled sensor readings."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits


def run_kmeans(X, k, seed=1414):
    """Fit reproducible K-Means clusters to sensor features."""
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)


def elbow_and_silhouette(X, ks=range(2, 11), sample_size=2000, seed=1414):
    """Measure inertia and sampled silhouette for each candidate k."""
    rows, models = [], {}
    with threadpool_limits(limits=1):
        for k in ks:
            model = run_kmeans(X, k, seed)
            models[k] = model
            silhouette = silhouette_score(X, model.labels_, sample_size=min(sample_size, len(X)),
                                          random_state=seed)
            rows.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette})
    return pd.DataFrame(rows), models


def choose_k(scores):
    """Choose the best silhouette within one k of the inertia elbow."""
    k = scores.k.to_numpy()
    inertia = scores.inertia.to_numpy()
    x = (k - k[0]) / (k[-1] - k[0])
    span = inertia[0] - inertia[-1]
    if span <= 0:
        raise ValueError("Inertia must decrease across the candidate range.")
    y = (inertia - inertia[-1]) / span
    elbow = int(k[np.argmax((1 - x) - y)])
    nearby = scores[(scores.k - elbow).abs() <= 1]
    chosen = nearby.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]
    return int(chosen.k), elbow


def run_pca(X):
    """Fit a two-component PCA projection."""
    model = PCA(n_components=2, svd_solver="full")
    return model, model.fit_transform(X)
