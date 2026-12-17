"""Create reproducible multi-table AI4I data for Day 04 exercises."""

from pathlib import Path

import numpy as np
import pandas as pd

FAILURE_COLUMNS = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
SENSOR_COLUMNS = [
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
]
RANDOM_SEED = 202604


def prepare_tables(raw_path: Path, output_dir: Path) -> dict[str, pd.DataFrame]:
    """Split AI4I into readings/failures and create synthetic asset tables."""
    source = pd.read_csv(raw_path)
    needed = {"UDI", "Product ID", "Type", *SENSOR_COLUMNS, *FAILURE_COLUMNS}
    missing = needed.difference(source.columns)
    if missing:
        raise ValueError(f"AI4I data is missing required columns: {', '.join(sorted(missing))}")

    readings = source[["UDI", "Product ID", *SENSOR_COLUMNS]].copy()
    failures = source[["UDI", *FAILURE_COLUMNS]].copy()
    # Match the Day 02 SensorReading.failed property: any failure-mode flag is positive.
    failures["Any failure flag"] = failures[["TWF", "HDF", "PWF", "OSF", "RNF"]].max(axis=1)
    equipment = source[["Product ID", "Type"]].drop_duplicates("Product ID").reset_index(drop=True)

    rng = np.random.default_rng(RANDOM_SEED)
    plants = np.array(["Plant-A", "Plant-B", "Plant-C"])
    equipment["Plant"] = rng.choice(plants, size=len(equipment), p=[0.4, 0.35, 0.25])
    equipment["Line"] = [f"Line-{number:02d}" for number in rng.integers(1, 7, size=len(equipment))]
    install_start = np.datetime64("2018-01-01")
    install_days = rng.integers(0, 1826, size=len(equipment))
    equipment["Install date"] = pd.to_datetime(install_start + install_days.astype("timedelta64[D]")).strftime("%Y-%m-%d")

    # Synthetic sample: one maintenance record for 500 distinct assets.
    maintenance_size = min(500, len(equipment))
    maintenance_indices = rng.choice(len(equipment), size=maintenance_size, replace=False)
    maintenance = equipment.loc[maintenance_indices, ["Product ID"]].reset_index(drop=True)
    maintenance_dates = np.datetime64("2023-01-01") + rng.integers(0, 1096, size=maintenance_size).astype("timedelta64[D]")
    maintenance["Date"] = pd.to_datetime(maintenance_dates).strftime("%Y-%m-%d")
    maintenance["Technician"] = [f"Tech-{number:02d}" for number in rng.integers(1, 9, size=maintenance_size)]
    maintenance["Cost"] = rng.integers(120, 2501, size=maintenance_size)

    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {"readings": readings, "failures": failures, "equipment": equipment, "maintenance": maintenance}
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    return tables
