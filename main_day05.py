"""Run SensorSight Day 05 data cleaning and preprocessing."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sensorsight.cleaning import SENSOR_COLUMNS, clean_dataset, profile_dataset
from sensorsight.make_messy import make_messy


def _markdown_table(rows: list[dict[str, object]]) -> str:
    """Render documented cleaning choices as a Markdown table."""
    fields = ["Column", "Problem found", "Count", "Decision", "Why"]
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in rows:
        cells = [str(row.get(field, "")).replace("|", "\\|").replace("\n", " ") for field in fields]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _restoration_check(original: pd.DataFrame, cleaned: pd.DataFrame, injection_log: dict[str, object],
                       metrics: dict[str, object]) -> tuple[int, int, float]:
    """Compare untouched sensor cells against source values by stable UDI."""
    reference = original.set_index("UDI")
    result = cleaned.set_index("UDI")
    lost = injection_log["unrecoverable_sensor_cells_by_UDI"]
    capped = metrics["capped_sensor_cells_by_UDI"]
    total = restored = 0
    for column in SENSOR_COLUMNS:
        lost_ids = set(lost[column]) | set(capped[column])
        ids = [udi for udi in result.index if udi not in lost_ids]
        source_values = reference.loc[ids, column].to_numpy(dtype=float)
        cleaned_values = result.loc[ids, column].to_numpy(dtype=float)
        equal = np.isclose(source_values, cleaned_values, rtol=0, atol=1e-12)
        total += len(equal)
        restored += int(equal.sum())
    percent = restored / total * 100 if total else 0.0
    return restored, total, percent


def _save_boxplots(raw: pd.DataFrame, cleaned: pd.DataFrame, output_path: Path) -> None:
    """Save side-by-side raw/cleaned boxplots for every sensor column."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(SENSOR_COLUMNS), figsize=(17, 5))
    for axis, column in zip(axes, SENSOR_COLUMNS):
        before = raw[column].astype("string").str.replace(",", "", regex=False)
        before = before.str.replace(r"\s*K\s*$", "", regex=True).str.strip()
        before = pd.to_numeric(before, errors="coerce").dropna().to_numpy()
        after = cleaned[column].to_numpy(dtype=float)
        axis.boxplot([before, after], tick_labels=["Before", "After"], showfliers=True)
        axis.set_title(column.replace(" [", "\n["))
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("AI4I sensor distributions before and after cleaning")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    """Generate messy data, profile, clean, validate, and save outputs."""
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Clean the deliberately messy AI4I dataset")
    parser.add_argument("--input", type=Path, default=root / "data/raw/ai4i2020.csv")
    parser.add_argument("--messy", type=Path, default=root / "data/raw/ai4i2020_messy.csv")
    parser.add_argument("--clean", type=Path, default=root / "data/processed/ai4i2020_clean.csv")
    parser.add_argument("--report", type=Path, default=root / "reports/day05_summary.txt")
    parser.add_argument("--log", type=Path, default=root / "reports/day05_cleaning_log.md")
    parser.add_argument("--figure", type=Path, default=root / "reports/figures/day05_sensor_boxplots.png")
    args = parser.parse_args()
    try:
        injection_log = make_messy(args.input, args.messy, args.messy.with_name("ai4i2020_messy_injection_log.json"))
        original = pd.read_csv(args.input)
        messy = pd.read_csv(args.messy)
        before_profile = profile_dataset(messy)
        cleaned, decisions, metrics = clean_dataset(messy)
        restored, comparable, restored_percent = _restoration_check(original, cleaned, injection_log, metrics)
        _save_boxplots(messy, cleaned, args.figure)
    except (OSError, ValueError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    args.clean.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.clean, index=False)
    log_text = "# Day 05 Cleaning Decisions\n\n"
    log_text += "Synthetic corruption uses fixed seed 202605. Statistical outliers are evaluated against the source `Machine failure` label.\n\n"
    log_text += _markdown_table(decisions) + "\n"
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(log_text, encoding="utf-8")

    summary = [
        "SensorSight - Day 05 Data Cleaning and Preprocessing",
        "=" * 54,
        "", "Synthetic injection log (counts):",
        json.dumps({key: value for key, value in injection_log.items()
                    if key != "unrecoverable_sensor_cells_by_UDI"}, indent=2),
        "Unrecoverable sensor cells are listed by UDI in data/raw/ai4i2020_messy_injection_log.json.",
        "", "Before-cleaning profile snapshot:", before_profile,
        "", "Before / after checks:",
        f"Rows: {metrics['rows_before']} -> {metrics['rows_after']} (duplicates removed: {metrics['duplicates_removed']}; too-incomplete rows dropped: {metrics['rows_dropped_for_gaps']})",
        f"Missing cells: {metrics['missing_before']} -> {metrics['missing_after']}",
        f"Duplicate UDI rows after cleaning: {int(cleaned.duplicated(subset=['UDI']).sum())}",
        f"Exact restored sensor cells among values not intentionally destroyed by injection: {restored}/{comparable} ({restored_percent:.2f}%)",
        f"Any-failure-flag rate: {metrics['failure_rate_any_flag_percent']:.2f}% (Day 02/04: 3.48%)",
        f"AI4I Machine failure column rate: {metrics['source_machine_failure_rate_percent']:.2f}% (raw label retained)",
        "", "Outlier comparison against source Machine failure label:",
    ]
    for record in metrics["outliers"]:
        summary.append(
            f"  {record['Column']} | {record['Method']}: {record['Count']} outliers; "
            f"{record['Machine failures']} failures ({record['Failure rate %']:.2f}%); "
            f"IQR bounds [{record['IQR lower']}, {record['IQR upper']}]"
        )
    summary.extend([
        "", "Cleaning decisions (full log also saved as reports/day05_cleaning_log.md):",
        _markdown_table(decisions),
        "", f"Boxplots: {args.figure}",
    ])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"\nClean CSV: {args.clean}\nDecision log: {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
