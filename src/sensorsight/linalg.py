"""Elementary linear algebra operations implemented with NumPy arrays."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def add(A: Array, B: Array) -> Array:
    """Add arrays of identical shape."""
    if A.shape != B.shape:
        raise ValueError(f"add requires matching shapes; got {A.shape} and {B.shape}")
    return A + B


def subtract(A: Array, B: Array) -> Array:
    """Subtract arrays of identical shape."""
    if A.shape != B.shape:
        raise ValueError(f"subtract requires matching shapes; got {A.shape} and {B.shape}")
    return A - B


def scalar_multiply(k: float, A: Array) -> Array:
    """Multiply every element of an array by a scalar."""
    return k * A


def transpose(A: Array) -> Array:
    """Transpose a 2D array using nested loops."""
    if A.ndim != 2:
        raise ValueError(f"transpose requires a 2D array; got {A.ndim}D")
    result = np.empty((A.shape[1], A.shape[0]), dtype=np.result_type(A, float))
    for row in range(A.shape[0]):
        for col in range(A.shape[1]):
            result[col, row] = A[row, col]
    return result


def dot(a: Array, b: Array) -> float:
    """Compute a vector dot product as sum(a * b)."""
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"dot requires equal-length 1D arrays; got {a.shape} and {b.shape}")
    return float(np.sum(a * b))


def matmul_loops(A: Array, B: Array) -> Array:
    """Multiply compatible 2D arrays using explicit loops."""
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("matmul requires two 2D arrays")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"incompatible matrix shapes: {A.shape} and {B.shape}")
    result = np.zeros((A.shape[0], B.shape[1]), dtype=np.result_type(A, B, float))
    for row in range(A.shape[0]):
        for col in range(B.shape[1]):
            result[row, col] = np.sum(A[row, :] * B[:, col])
    return result


def matmul(A: Array, B: Array) -> Array:
    """Multiply compatible 2D arrays using broadcasting and a reduction."""
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("matmul requires two 2D arrays")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"incompatible matrix shapes: {A.shape} and {B.shape}")
    return np.sum(A[:, :, np.newaxis] * B[np.newaxis, :, :], axis=1)


def covariance_matrix(X: Array) -> Array:
    """Compute sample covariance as centered X.T @ X divided by n - 1."""
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("covariance_matrix requires a 2D array with at least two rows")
    centered = X - np.mean(X, axis=0)
    return centered.T @ centered / (X.shape[0] - 1)
