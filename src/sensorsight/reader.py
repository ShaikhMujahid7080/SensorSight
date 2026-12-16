"""CSV loading and input validation using Python's standard library."""

import csv
from pathlib import Path

from .models import SensorReading

REQUIRED_COLUMNS = {
    "UDI", "Product ID", "Type", "Air temperature [K]",
    "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]",
    "Tool wear [min]", "TWF", "HDF", "PWF", "OSF", "RNF",
}


def load_readings(file_path: str | Path) -> list[SensorReading]:
    """Load machine readings from a validated AI4I CSV file."""
    try:
        with open(file_path, "r", newline="", encoding="utf-8-sig") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                raise ValueError("CSV file is empty or has no header row")
            missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
            if missing:
                raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
            return [SensorReading.from_row(row) for row in reader]
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found: {file_path}") from None
