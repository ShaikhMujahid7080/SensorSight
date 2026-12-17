"""IQR and hand-computed z-score outlier detection for sensor data."""

import numpy as np
import pandas as pd


def iqr_bounds(series: pd.Series) -> tuple[float, float]:
    """Return Tukey lower and upper bounds for one numeric Series."""
    q1, q3 = series.quantile([0.25, 0.75])
    spread = q3 - q1
    return float(q1 - 1.5 * spread), float(q3 + 1.5 * spread)


def iqr_mask(series: pd.Series) -> pd.Series:
    """Return True for values outside the 1.5-IQR bounds."""
    lower, upper = iqr_bounds(series)
    return (series < lower) | (series > upper)


def z_score(values: pd.Series | np.ndarray) -> np.ndarray:
    """Compute population z-scores directly with NumPy arithmetic."""
    array = np.asarray(values, dtype=float)
    mean = np.mean(array)
    standard_deviation = np.std(array)
    if standard_deviation == 0:
        return np.zeros_like(array)
    return (array - mean) / standard_deviation


def z_score_mask(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Return True where the absolute hand-computed z-score exceeds threshold."""
    return pd.Series(np.abs(z_score(series.to_numpy())) > threshold, index=series.index)
