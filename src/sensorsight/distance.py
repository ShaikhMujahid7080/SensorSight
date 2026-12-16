"""Euclidean distances computed directly with NumPy arithmetic."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def euclidean(a: Array, b: Array) -> float:
    """Return Euclidean distance between equal-shaped vectors."""
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"euclidean requires equal-length 1D arrays; got {a.shape} and {b.shape}")
    return float(np.sqrt(np.sum((a - b) ** 2)))


def distances_to_point(X: Array, point: Array) -> Array:
    """Return each row's Euclidean distance to one point using broadcasting."""
    if X.ndim != 2 or point.ndim != 1 or X.shape[1] != point.shape[0]:
        raise ValueError(f"expected X=(n, d) and point=(d,); got {X.shape} and {point.shape}")
    return np.sqrt(np.sum((X - point) ** 2, axis=1))


def pairwise_distances(X: Array) -> Array:
    """Compute the full distance matrix with ||a||² + ||b||² - 2a·b."""
    if X.ndim != 2:
        raise ValueError(f"pairwise_distances requires a 2D array; got {X.ndim}D")
    squared_norms = np.sum(X * X, axis=1)
    squared = squared_norms[:, np.newaxis] + squared_norms[np.newaxis, :] - 2 * (X @ X.T)
    # Each point's distance from itself is exactly zero; avoid round-off residue.
    np.fill_diagonal(squared, 0.0)
    return np.sqrt(np.maximum(squared, 0.0))
