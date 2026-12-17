"""Create a reproducibly corrupted copy of the AI4I dataset for Day 05."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SENSOR_COLUMNS = [
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
]
RANDOM_SEED = 202605


def make_messy(input_path: Path, output_path: Path, log_path: Path) -> dict[str, object]:
    """Inject missingness, duplicates, type issues, invalid data, and outliers."""
    original = pd.read_csv(input_path)
    rng = np.random.default_rng(RANDOM_SEED)
    messy = original.copy()
    for column in SENSOR_COLUMNS:
        messy[column] = messy[column].astype(object)
    row_count = len(messy)
    injected_missing: dict[str, int] = {}
    used_indices: set[int] = set()
    missing_indices: dict[str, set[int]] = {}
    unrecoverable_cells: dict[str, set[int]] = {column: set() for column in SENSOR_COLUMNS}

    # About 3% of each sensor column and Type, selected reproducibly.
    for column in [*SENSOR_COLUMNS, "Type"]:
        selected = rng.choice(row_count, size=round(row_count * 0.03), replace=False)
        messy.loc[selected, column] = np.nan
        injected_missing[column] = len(selected)
        missing_indices[column] = set(int(i) for i in selected)
        if column in unrecoverable_cells:
            unrecoverable_cells[column].update(int(i) for i in selected)

    # A small known group is deliberately made too incomplete and will be dropped.
    healthy_indices = original.index[original["Machine failure"] == 0].to_numpy()
    multi_gap_indices = rng.choice(healthy_indices, size=12, replace=False)
    for index in multi_gap_indices:
        gap_columns = rng.choice(SENSOR_COLUMNS, size=3, replace=False)
        messy.loc[index, gap_columns] = np.nan
        for column in gap_columns:
            unrecoverable_cells[column].add(int(index))
    used_indices.update(int(i) for i in multi_gap_indices)

    # Different malformed numeric strings exercise unit/comma stripping and coercion.
    available = np.array([i for i in range(row_count) if i not in used_indices and i not in missing_indices["Air temperature [K]"]])
    unit_indices = rng.choice(available, size=20, replace=False)
    for index in unit_indices:
        messy.loc[index, "Air temperature [K]"] = f"{original.loc[index, 'Air temperature [K]']} K"
    used_indices.update(int(i) for i in unit_indices)
    available = np.array([i for i in range(row_count) if i not in used_indices and i not in missing_indices["Rotational speed [rpm]"]])
    comma_indices = rng.choice(available, size=20, replace=False)
    for index in comma_indices:
        speed = int(original.loc[index, "Rotational speed [rpm]"])
        messy.loc[index, "Rotational speed [rpm]"] = f"{speed:,}"
    used_indices.update(int(i) for i in comma_indices)
    available = np.array([i for i in range(row_count) if i not in used_indices and i not in missing_indices["Torque [Nm]"]])
    na_string_indices = rng.choice(available, size=20, replace=False)
    for index in na_string_indices:
        messy.loc[index, "Torque [Nm]"] = "N/A"
        unrecoverable_cells["Torque [Nm]"].add(int(index))
    used_indices.update(int(i) for i in na_string_indices)

    # Category values include known variants and an unexpected label.
    category_candidates = np.array([i for i in range(row_count) if i not in missing_indices["Type"]])
    categories = rng.choice(category_candidates, size=60, replace=False)
    for index, value in zip(categories[:20], ["l"] * 20):
        messy.loc[index, "Type"] = value
    for index, value in zip(categories[20:40], [" M"] * 20):
        messy.loc[index, "Type"] = value
    for index, value in zip(categories[40:], ["high"] * 20):
        messy.loc[index, "Type"] = value

    # Physically impossible values are distinct from plausible sensor extremes.
    wear_candidates = np.array([i for i in range(row_count) if i not in missing_indices["Tool wear [min]"]])
    torque_candidates = np.array([i for i in range(row_count) if i not in missing_indices["Torque [Nm]"]])
    negative_wear_indices = rng.choice(wear_candidates, size=5, replace=False)
    impossible_torque_indices = rng.choice(torque_candidates, size=5, replace=False)
    impossible_indices = np.concatenate([negative_wear_indices, impossible_torque_indices])
    messy.loc[negative_wear_indices, "Tool wear [min]"] = -rng.integers(1, 30, size=5)
    messy.loc[impossible_torque_indices, "Torque [Nm]"] = 999
    unrecoverable_cells["Tool wear [min]"].update(int(i) for i in negative_wear_indices)
    unrecoverable_cells["Torque [Nm]"].update(int(i) for i in impossible_torque_indices)

    # Inject real-looking extremes inside plausible operating ranges.
    outlier_injections: dict[str, int] = {}
    plausible_ranges = {
        "Air temperature [K]": (308, 315),
        "Process temperature [K]": (318, 326),
        "Rotational speed [rpm]": (2600, 2886),
        "Torque [Nm]": (68, 76.6),
        "Tool wear [min]": (350, 480),
    }
    blocked = set(int(i) for i in impossible_indices)
    for column in SENSOR_COLUMNS:
        candidates = np.array([i for i in range(row_count) if i not in blocked and i not in missing_indices[column]])
        selected = rng.choice(candidates, size=8, replace=False)
        low, high = plausible_ranges[column]
        vals = rng.uniform(low, high, size=8)
        if column in ("Rotational speed [rpm]", "Tool wear [min]"):
            vals = np.rint(vals).astype(int)
        messy.loc[selected, column] = vals
        outlier_injections[column] = int(len(selected))
        unrecoverable_cells[column].update(int(i) for i in selected)
        blocked.update(int(i) for i in selected)

    duplicate_indices = rng.choice(row_count, size=100, replace=False)
    messy = pd.concat([messy, messy.loc[duplicate_indices]], ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    messy.to_csv(output_path, index=False)

    log: dict[str, object] = {
        "seed": RANDOM_SEED,
        "source_rows": row_count,
        "messy_rows": len(messy),
        "missing_values_injected_by_column": injected_missing,
        "additional_multi_gap_rows": len(multi_gap_indices),
        "duplicated_rows_appended": int(len(duplicate_indices)),
        "malformed_numeric_strings": {"air_temperature_with_unit": 20, "speed_with_comma": 20, "torque_NA": 20},
        "inconsistent_type_values": {"l": 20, "leading_space_M": 20, "high_alias_for_H": 20},
        "impossible_values": {"negative_tool_wear": 5, "torque_999": 5},
        "plausible_extreme_values_injected_by_sensor": outlier_injections,
        "unrecoverable_sensor_cells_by_UDI": {
            column: [int(original.loc[index, "UDI"]) for index in sorted(indices)]
            for column, indices in unrecoverable_cells.items()
        },
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    return log
