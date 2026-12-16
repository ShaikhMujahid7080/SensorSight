"""Run the SensorSight Day 03 NumPy and linear algebra analysis."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sensorsight.distance import distances_to_point, euclidean, pairwise_distances
from sensorsight.linalg import (
    add, covariance_matrix, dot, matmul, matmul_loops, scalar_multiply,
    subtract, transpose,
)

SENSOR_COLUMNS = (
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
)


def load_sensor_data(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read the five sensor columns and failure labels using csv.DictReader."""
    try:
        with open(path, "r", newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            required = {*SENSOR_COLUMNS, "Machine failure", "UDI", "Product ID"}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError("CSV is missing required AI4I sensor or label columns")
            rows = list(reader)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found: {path}") from None
    X = np.array([[float(row[name]) for name in SENSOR_COLUMNS] for row in rows], dtype=float)
    failed = np.array([int(row["Machine failure"]) == 1 for row in rows], dtype=bool)
    identities = [f"UDI {row['UDI']} / {row['Product ID']}" for row in rows]
    return X, failed, identities


def verify_implementations() -> None:
    """Check from-scratch linear algebra and distance functions against NumPy."""
    A = np.array([[1., 2.], [3., 4.]])
    B = np.array([[5., 6.], [7., 8.]])
    vector_a, vector_b = A[0], B[0]
    assert np.allclose(add(A, B), A + B)
    assert np.allclose(subtract(A, B), A - B)
    assert np.allclose(scalar_multiply(2.5, A), 2.5 * A)
    assert np.allclose(transpose(A), A.T)
    assert np.allclose(dot(vector_a, vector_b), np.dot(vector_a, vector_b))
    assert np.allclose(matmul_loops(A, B), A @ B)
    assert np.allclose(matmul(A, B), A @ B)
    assert np.allclose(euclidean(vector_a, vector_b), np.linalg.norm(vector_a - vector_b))
    points = np.array([[0., 0.], [3., 4.], [1., 1.]])
    assert np.allclose(distances_to_point(points, points[0]),
                       np.array([np.linalg.norm(row - points[0]) for row in points]))
    pairwise_check = np.array([[np.linalg.norm(a - b) for b in points] for a in points])
    assert np.allclose(pairwise_distances(points), pairwise_check)
    assert np.allclose(covariance_matrix(points), np.cov(points, rowvar=False))
    for operation in (lambda: add(A, B[:, :1]), lambda: matmul(A, np.ones((3, 1)))):
        try:
            operation()
        except ValueError:
            continue
        raise AssertionError("mismatched shapes must raise ValueError")


def build_report(X: np.ndarray, failed: np.ndarray, identities: list[str]) -> str:
    """Compute the Day 03 demonstrations, anomaly scores, and report text."""
    n = X.shape[0]
    if n < 2:
        raise ValueError("At least two records are needed for covariance and normalization")
    means, standard_deviations = X.mean(axis=0), X.std(axis=0)
    if np.any(standard_deviations == 0):
        raise ValueError("Cannot normalize a sensor column with zero standard deviation")
    normalized = (X - means) / standard_deviations

    # Equivalent per-row sum of squares: once in Python and once vectorized.
    start = time.perf_counter()
    loop_scores = np.array([sum(value * value for value in row) for row in normalized])
    loop_seconds = time.perf_counter() - start
    start = time.perf_counter()
    vectorized_scores = np.sum(normalized * normalized, axis=1)
    vectorized_seconds = time.perf_counter() - start
    assert np.allclose(loop_scores, vectorized_scores)

    healthy_centroid = normalized[~failed].mean(axis=0)
    anomaly_distances = distances_to_point(normalized, healthy_centroid)
    healthy_mean = float(anomaly_distances[~failed].mean()) if np.any(~failed) else float("nan")
    failed_mean = float(anomaly_distances[failed].mean()) if np.any(failed) else float("nan")
    order = np.argsort(anomaly_distances)[::-1][:10]
    top_failed = int(np.count_nonzero(failed[order]))
    covariance = covariance_matrix(X)

    lines = [
        "SensorSight - AI4I 2020 Day 03 NumPy and Linear Algebra Summary",
        "=" * 64,
        f"Sensor array: shape={X.shape}, ndim={X.ndim}, dtype={X.dtype}",
        f"Example first row: {X[0]}",
        f"First three rows, first two sensors:\n{X[:3, :2]}",
        f"Reshaped first 10 values (2 x 5):\n{X.ravel()[:10].reshape(2, 5)}",
        "", "Vectorization benchmark (sum of squared normalized sensor values):",
        f"  Python loop: {loop_seconds:.6f} s",
        f"  NumPy vectorized: {vectorized_seconds:.6f} s",
        f"  Speed-up: {loop_seconds / vectorized_seconds:.2f}x" if vectorized_seconds else "  Speed-up: not measurable",
        "", "Sample covariance matrix (raw sensor units):",
        np.array2string(covariance, precision=3, suppress_small=True),
        "", "Healthy-centroid anomaly distances (standardized sensor space):",
        f"  Healthy mean distance: {healthy_mean:.4f}",
        f"  Failed mean distance: {failed_mean:.4f}",
        f"  Distance min / max / mean: {anomaly_distances.min():.4f} / {anomaly_distances.max():.4f} / {anomaly_distances.mean():.4f}",
        f"  Failed machines in top 10: {top_failed}/10",
        "", "Top 10 anomalies:",
    ]
    lines.extend(f"  {rank:>2}. {identities[index]} | distance={anomaly_distances[index]:.4f} | failed={int(failed[index])}"
                 for rank, index in enumerate(order, start=1))
    lines.extend(["", "NumPy allclose checks: all from-scratch operation checks passed.",
                  "Shape error checks: mismatched addition and matrix multiplication raised ValueError."])
    return "\n".join(lines) + "\n"


def main() -> int:
    """Run validations, analyze AI4I data, print and save the report."""
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run SensorSight Day 03 NumPy analysis")
    parser.add_argument("--input", type=Path, default=root / "data/raw/ai4i2020.csv")
    parser.add_argument("--output", type=Path, default=root / "reports/day03_summary.txt")
    args = parser.parse_args()
    try:
        verify_implementations()
        X, failed, identities = load_sensor_data(args.input)
        report = build_report(X, failed, identities)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(report, end="")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as destination:
        destination.write(report)
    print(f"Report saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
