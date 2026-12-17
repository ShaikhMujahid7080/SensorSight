"""Pandas joins and grouped summaries for the Day 04 exercise."""

from pathlib import Path

import pandas as pd

SENSOR_COLUMNS = [
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
]
FAILURE_TYPES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
DAY02_FAILURE_RATE_PERCENT = 3.48
FAILURE_STATUS_COLUMN = "Any failure flag"


def load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all four Day 04 CSV tables with pandas."""
    names = ("readings", "failures", "equipment", "maintenance")
    return {name: pd.read_csv(data_dir / f"{name}.csv") for name in names}


def merge_tables(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """Merge records with one-to-one validation and preserve all AI4I rows."""
    readings, failures = tables["readings"], tables["failures"]
    equipment, maintenance = tables["equipment"], tables["maintenance"]
    notes: list[str] = []

    before = len(readings)
    joined = pd.merge(readings, failures, on="UDI", how="inner", validate="one_to_one", indicator=True)
    matched = int(joined["_merge"].eq("both").sum())
    after = len(joined)
    notes.append(f"readings + failures (inner on UDI): {before} -> {after} rows; indicator both={matched}; rows lost={before - after}")
    if after != before or matched != before:
        raise ValueError("Inner readings/failures merge lost records")
    joined = joined.drop(columns="_merge")

    before = len(joined)
    joined = pd.merge(joined, equipment, on="Product ID", how="left", validate="one_to_one", indicator=True)
    matched = int(joined["_merge"].eq("both").sum())
    after = len(joined)
    notes.append(f"+ equipment (left on Product ID): {before} -> {after} rows; indicator both={matched}; unmatched={after - matched}")
    if after != before or matched != before:
        raise ValueError("Equipment merge lost rows or left unmatched products")
    joined = joined.drop(columns="_merge")

    before = len(joined)
    joined = pd.merge(joined, maintenance, on="Product ID", how="left", validate="one_to_one", indicator=True)
    matched = int(joined["_merge"].eq("both").sum())
    after = len(joined)
    notes.append(f"+ maintenance (left on Product ID): {before} -> {after} rows; indicator both={matched}; no maintenance record={after - matched}")
    if after != before:
        raise ValueError("Maintenance merge changed the number of equipment readings")
    return joined.drop(columns="_merge"), notes


def build_summaries(merged: pd.DataFrame) -> dict[str, pd.DataFrame | float | int]:
    """Compute grouped failure rates, sensor profiles, and plant pivots."""
    # Day 02 defines failed as any positive failure-mode flag.
    overall_rate = float(merged[FAILURE_STATUS_COLUMN].mean() * 100)
    if round(overall_rate, 2) != DAY02_FAILURE_RATE_PERCENT:
        raise ValueError(f"Pandas failure rate {overall_rate:.2f}% does not match Day 02 (3.48%)")

    failure_by_site = (
        merged.groupby(["Type", "Plant", "Line"], observed=True)
        .agg(machines=("UDI", "count"), failures=(FAILURE_STATUS_COLUMN, "sum"),
             failure_rate_percent=(FAILURE_STATUS_COLUMN, lambda values: values.mean() * 100))
        .reset_index()
        .sort_values("failure_rate_percent", ascending=False)
    )
    sensor_by_status = merged.groupby(FAILURE_STATUS_COLUMN)[SENSOR_COLUMNS].agg(["mean", "std"]).round(3)
    failure_types_by_plant = merged.pivot_table(
        index="Plant", values=FAILURE_TYPES, aggfunc="sum", fill_value=0,
    ).astype(int)
    failure_rate_plant_type = pd.pivot_table(
        merged, index="Plant", columns="Type", values=FAILURE_STATUS_COLUMN, aggfunc="mean",
    ).mul(100).round(2)
    source_failure_rate_plant_type = pd.pivot_table(
        merged, index="Plant", columns="Type", values="Machine failure", aggfunc="mean",
    ).mul(100).round(2)
    top_wear = merged.nlargest(10, "Tool wear [min]")[[
        "UDI", "Product ID", "Type", "Plant", "Line", "Tool wear [min]", "Machine failure", FAILURE_STATUS_COLUMN,
    ]].reset_index(drop=True)
    maintenance_cost = (
        merged.dropna(subset=["Cost"]).groupby("Plant", observed=True)
        .agg(records=("Cost", "count"), total_cost=("Cost", "sum"), average_cost=("Cost", "mean"))
        .round(2)
    )
    return {
        "overall_failure_rate_percent": overall_rate,
        "source_machine_failure_rate_percent": float(merged["Machine failure"].mean() * 100),
        "failure_by_site": failure_by_site,
        "sensor_by_status": sensor_by_status,
        "failure_types_by_plant": failure_types_by_plant,
        "failure_rate_plant_type": failure_rate_plant_type,
        "source_failure_rate_plant_type": source_failure_rate_plant_type,
        "top_wear": top_wear,
        "maintenance_cost": maintenance_cost,
    }


def format_report(merge_notes: list[str], summaries: dict[str, pd.DataFrame | float | int]) -> str:
    """Format the Day 04 analytical tables into a readable text report."""
    sections = [
        "SensorSight - AI4I 2020 Day 04 Pandas Summary",
        "=" * 50,
        "Synthetic data note: Plant, Line, Install date, and maintenance records are generated; seed=202604.",
        "",
        "Merge row counts:",
        *[f"  {line}" for line in merge_notes],
        "",
        f"Day 02-compatible failure rate (any failure flag): {summaries['overall_failure_rate_percent']:.2f}% (Day 02 reference: 3.48%)",
        f"Source Machine failure label rate: {summaries['source_machine_failure_rate_percent']:.2f}% (AI4I column)",
        "",
        "Failure rate by product type, plant, and line:",
        summaries["failure_by_site"].to_string(index=False),
        "",
        "Average sensor values by status (0=healthy, 1=failed):",
        summaries["sensor_by_status"].to_string(),
        "",
        "Failure flag counts per plant:",
        summaries["failure_types_by_plant"].to_string(),
        "",
        "Failure rate by plant and product type (%):",
        summaries["failure_rate_plant_type"].to_string(),
        "",
        "AI4I Machine failure rate by plant and product type (%):",
        summaries["source_failure_rate_plant_type"].to_string(),
        "",
        "Top 10 machines by tool wear:",
        summaries["top_wear"].to_string(index=False),
        "",
        "Maintenance cost by plant (synthetic records):",
        summaries["maintenance_cost"].to_string(),
    ]
    return "\n".join(sections) + "\n"
