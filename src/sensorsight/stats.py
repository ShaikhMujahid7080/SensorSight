"""Statistical profiles, correlations, and Bayes calculations for Day 07."""

from typing import TypedDict

import numpy as np
import pandas as pd

SENSOR_COLUMNS = [
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
]
FAILURE_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


class BayesResult(TypedDict):
    """Probability terms for one binary condition and failure event."""

    records: int
    failures: int
    condition_records: int
    condition_and_failure_records: int
    p_failure: float
    p_condition: float
    p_condition_given_failure: float
    p_failure_given_condition: float
    direct_p_failure_given_condition: float


def profile_stats(frame: pd.DataFrame) -> dict[str, pd.DataFrame | dict[int, pd.DataFrame]]:
    """Profile each sensor overall and by the source Machine failure label.

    Mean, sample variance, and sample standard deviation are computed directly
    with NumPy (ddof=1); remaining summaries use NumPy/Pandas descriptive stats.
    """
    absent = [column for column in [*SENSOR_COLUMNS, "Machine failure"] if column not in frame]
    if absent:
        raise ValueError(f"Cleaned data is missing columns: {', '.join(absent)}")

    def summarize(rows: pd.DataFrame) -> pd.DataFrame:
        metrics = {}
        for column in SENSOR_COLUMNS:
            values = rows[column].to_numpy(dtype=float)
            metrics[column] = {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "variance": float(np.var(values, ddof=1)),
                "standard_deviation": float(np.std(values, ddof=1)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "skewness": float(rows[column].skew()),
            }
        return pd.DataFrame(metrics).T

    by_failure = {
        int(label): summarize(group)
        for label, group in frame.groupby("Machine failure", observed=True)
    }
    return {
        "overall": summarize(frame),
        "by_machine_failure": by_failure,
        "machine_failure_counts": frame["Machine failure"].value_counts().sort_index(),
    }


def correlation_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the Pearson correlation matrix for the five sensor columns."""
    return frame[SENSOR_COLUMNS].corr()


def bayes_posterior(failure: pd.Series, condition: pd.Series) -> BayesResult:
    """Compute P(failure | condition) and its Bayes-theorem terms.

    Missing event/condition pairs are excluded. Both inputs are interpreted as
    boolean or binary 0/1 Series and aligned by their shared index.
    """
    aligned = pd.concat([failure.rename("failure"), condition.rename("condition")], axis=1).dropna()
    if aligned.empty:
        raise ValueError("Bayes calculation needs at least one complete record")
    f = aligned["failure"].astype(bool)
    c = aligned["condition"].astype(bool)
    failures = int(f.sum())
    condition_records = int(c.sum())
    joint = int((f & c).sum())
    if failures == 0 or condition_records == 0:
        raise ValueError("Both the failure event and condition need at least one positive record")
    p_failure = failures / len(aligned)
    p_condition = condition_records / len(aligned)
    p_condition_given_failure = joint / failures
    posterior = p_condition_given_failure * p_failure / p_condition
    direct = joint / condition_records
    return {
        "records": len(aligned),
        "failures": failures,
        "condition_records": condition_records,
        "condition_and_failure_records": joint,
        "p_failure": p_failure,
        "p_condition": p_condition,
        "p_condition_given_failure": p_condition_given_failure,
        "p_failure_given_condition": posterior,
        "direct_p_failure_given_condition": direct,
    }
