"""Profile and clean the deliberately messy AI4I copy with documented choices."""

import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .make_messy import SENSOR_COLUMNS
from .outliers import iqr_bounds, iqr_mask, z_score_mask

CATEGORY_COLUMN = "Type"
FAILURE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
DAY02_FAILURE_RATE_PERCENT = 3.48
PHYSICAL_LIMITS = {
    "Air temperature [K]": (250, 350),
    "Process temperature [K]": (250, 350),
    "Rotational speed [rpm]": (0, 5000),
    "Torque [Nm]": (0, 200),
    "Tool wear [min]": (0, 500),
}


def profile_dataset(frame: pd.DataFrame) -> str:
    """Return a before-cleaning profile with info, describe, missing, dupes, types, categories."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        frame.info()
    chunks = [
        f"Rows: {len(frame)}",
        f"Columns: {len(frame.columns)}",
        "DataFrame.info():\n" + output.getvalue(),
        "DataFrame.describe(include='all'):\n" + frame.describe(include="all").to_string(),
        "Missing values by column:\n" + frame.isna().sum().to_string(),
        f"Duplicate UDI rows: {int(frame.duplicated(subset=['UDI']).sum())}",
        "Dtypes:\n" + frame.dtypes.astype(str).to_string(),
        "Type value counts (including missing):\n" + frame[CATEGORY_COLUMN].value_counts(dropna=False).to_string(),
    ]
    return "\n\n".join(chunks)


def _numeric_series(series: pd.Series) -> pd.Series:
    """Remove unit suffixes and thousands separators, then coerce non-numbers."""
    cleaned = series.astype("string").str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace(r"\s*K\s*$", "", regex=True)
    cleaned = cleaned.str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, object]], dict[str, object]]:
    """Normalize, deduplicate, drop highly incomplete rows, and impute data."""
    frame = raw.copy()
    decisions: list[dict[str, object]] = []
    row_count_before = len(frame)
    missing_before = int(frame.isna().sum().sum())
    duplicates = int(frame.duplicated(subset=["UDI"]).sum())
    frame = frame.drop_duplicates(subset=["UDI"], keep="first").copy()
    decisions.append({"Column": "UDI / all columns", "Problem found": "Duplicate records", "Count": duplicates,
                      "Decision": "Drop duplicate UDI rows (keep first)",
                      "Why": "UDI is the unique source-record key; copied rows add no new machine reading."})

    category_before = frame[CATEGORY_COLUMN].copy()
    frame[CATEGORY_COLUMN] = frame[CATEGORY_COLUMN].astype("string").str.strip().str.upper()
    frame[CATEGORY_COLUMN] = frame[CATEGORY_COLUMN].replace({"HIGH": "H", "L": "L", "M": "M"})
    # Unknown values are treated as missing and filled with the most frequent valid product type.
    frame.loc[~frame[CATEGORY_COLUMN].isin(["L", "M", "H"]), CATEGORY_COLUMN] = pd.NA
    normalized_changes = int((category_before.fillna("<NA>").astype(str) != frame[CATEGORY_COLUMN].fillna("<NA>").astype(str)).sum())
    if normalized_changes:
        decisions.append({"Column": CATEGORY_COLUMN, "Problem found": "Inconsistent categories", "Count": normalized_changes,
                          "Decision": "Strip whitespace, uppercase, map HIGH to H; unknowns become missing",
                          "Why": "The dataset defines only L, M, and H; aliases and case variants map to those labels."})

    for column in SENSOR_COLUMNS:
        before = frame[column].copy()
        frame[column] = _numeric_series(frame[column])
        coerced = int(before.notna().sum() - frame[column].notna().sum())
        formatted = int((before.notna() & frame[column].notna() &
                         (before.astype("string").str.replace(",", "", regex=False).str.replace(r"\s*K\s*$", "", regex=True).str.strip() != frame[column].astype("string"))).sum())
        if coerced or formatted:
            decisions.append({"Column": column, "Problem found": "Wrong / mixed data types", "Count": coerced + formatted,
                              "Decision": "Strip K unit and commas; use pd.to_numeric(errors='coerce')",
                              "Why": "Formatting is recoverable; nonnumeric tokens become explicit missing values."})

    for column, (minimum, maximum) in PHYSICAL_LIMITS.items():
        invalid_mask = frame[column].notna() & ((frame[column] < minimum) | (frame[column] > maximum))
        invalid_count = int(invalid_mask.sum())
        if invalid_count:
            frame.loc[invalid_mask, column] = np.nan
            decisions.append({"Column": column, "Problem found": "Physically impossible values", "Count": invalid_count,
                              "Decision": f"Set values outside [{minimum}, {maximum}] to missing",
                              "Why": "Values beyond broad physical operating limits are data errors, not credible failure signals."})

    # Count gaps after coercion and invalid-value handling; drop rows with at least 3.
    gap_columns = [*SENSOR_COLUMNS, CATEGORY_COLUMN]
    missing_by_column = frame[gap_columns].isna().sum().to_dict()
    row_gap_count = frame[gap_columns].isna().sum(axis=1)
    drop_mask = row_gap_count >= 3
    drop_count = int(drop_mask.sum())
    frame = frame.loc[~drop_mask].copy()
    decisions.append({"Column": "Rows with >=3 gaps", "Problem found": "Too many missing fields", "Count": drop_count,
                      "Decision": "Drop rows before imputation",
                      "Why": "Three or more missing sensor/category fields leave too little information for a reliable record."})

    for column in SENSOR_COLUMNS:
        missing_count = int(frame[column].isna().sum())
        if missing_count:
            median = float(frame[column].median())
            frame[column] = frame[column].fillna(median)
            decisions.append({"Column": column, "Problem found": "Missing values", "Count": missing_count,
                              "Decision": f"Median imputation ({median:g})",
                              "Why": "Sensor distributions can be skewed; the median is robust to extreme readings."})
    type_missing = int(frame[CATEGORY_COLUMN].isna().sum())
    if type_missing:
        mode = str(frame[CATEGORY_COLUMN].mode(dropna=True).iloc[0])
        frame[CATEGORY_COLUMN] = frame[CATEGORY_COLUMN].fillna(mode)
        decisions.append({"Column": CATEGORY_COLUMN, "Problem found": "Missing values", "Count": type_missing,
                          "Decision": f"Mode imputation ({mode})",
                          "Why": "Product types are categorical; the mode preserves a valid category without inventing a new type."})
    frame[CATEGORY_COLUMN] = frame[CATEGORY_COLUMN].astype("category")

    # Compare IQR/Z-score outliers with the source Machine failure label.
    outlier_rows: list[dict[str, object]] = []
    capped_sensor_cells: dict[str, list[int]] = {column: [] for column in SENSOR_COLUMNS}
    baseline_failure_rate = float(frame["Machine failure"].mean() * 100)
    for column in SENSOR_COLUMNS:
        iqr = iqr_mask(frame[column])
        zscore = z_score_mask(frame[column], threshold=3.0)
        low, high = iqr_bounds(frame[column])
        iqr_count = int(iqr.sum())
        iqr_failed = int(frame.loc[iqr, "Machine failure"].sum())
        iqr_failure_rate = iqr_failed / iqr_count * 100 if iqr_count else 0.0
        cap_iqr = iqr_count > 0 and iqr_failure_rate < baseline_failure_rate
        if cap_iqr:
            capped_sensor_cells[column] = frame.loc[iqr, "UDI"].astype(int).tolist()
            frame.loc[iqr, column] = frame.loc[iqr, column].clip(lower=low, upper=high)
        for method, mask in (("IQR (1.5 x IQR)", iqr), ("Z-score (|z| > 3)", zscore)):
            count = int(mask.sum())
            failed_count = int(frame.loc[mask, "Machine failure"].sum())
            outlier_rows.append({"Column": column, "Method": method, "Count": count,
                                 "Machine failures": failed_count,
                                 "Failure rate %": round(failed_count / count * 100, 2) if count else 0.0,
                                 "IQR lower": round(low, 3), "IQR upper": round(high, 3)})
            if count:
                if cap_iqr:
                    decision = "Cap at IQR bounds"
                    why = (f"Only {iqr_failed}/{iqr_count} IQR outliers are source-labeled failures "
                           f"({iqr_failure_rate:.2f}%, below the dataset baseline {baseline_failure_rate:.2f}%); "
                           "cap this low-association group, which includes the deliberately injected extremes.")
                else:
                    decision = "Keep plausible statistical outliers; do not cap or remove"
                    why = (f"{failed_count}/{count} flagged records are source-labeled failures "
                           f"({failed_count / count * 100:.2f}%); this is at/above the {baseline_failure_rate:.2f}% "
                           "dataset baseline, so preserve potentially useful failure signals.")
                decisions.append({"Column": column, "Problem found": method, "Count": count,
                                  "Decision": decision, "Why": why})

    row_count_after = len(frame)
    missing_after = int(frame.isna().sum().sum())
    if missing_after:
        raise ValueError(f"Cleaning left {missing_after} missing values")
    if frame.duplicated(subset=["UDI"]).any():
        raise ValueError("Cleaning left duplicate UDI values")
    any_flag = frame[FAILURE_COLUMNS].any(axis=1)
    failure_rate = float(any_flag.mean() * 100)
    metrics: dict[str, object] = {
        "rows_before": row_count_before,
        "rows_after": row_count_after,
        "duplicates_removed": duplicates,
        "rows_dropped_for_gaps": drop_count,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "missing_by_column_before_imputation": missing_by_column,
        "failure_rate_any_flag_percent": failure_rate,
        "source_machine_failure_rate_percent": float(frame["Machine failure"].mean() * 100),
        "outliers": outlier_rows,
        "capped_sensor_cells_by_UDI": capped_sensor_cells,
    }
    if abs(failure_rate - DAY02_FAILURE_RATE_PERCENT) > 0.02:
        raise ValueError(f"Cleaned any-flag failure rate {failure_rate:.2f}% differs from Day 02 3.48%")
    return frame, decisions, metrics
