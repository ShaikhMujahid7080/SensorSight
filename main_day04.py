"""Generate the Day 04 multi-table dataset and Pandas summary."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sensorsight.day04 import build_summaries, format_report, load_tables, merge_tables
from sensorsight.prepare_tables import prepare_tables


def main() -> int:
    """Create tables, merge them, and save the analysis and merged CSV."""
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run SensorSight Day 04 Pandas analysis")
    parser.add_argument("--input", type=Path, default=root / "data/raw/ai4i2020.csv")
    parser.add_argument("--data-dir", type=Path, default=root / "data/processed")
    parser.add_argument("--output", type=Path, default=root / "reports/day04_summary.txt")
    args = parser.parse_args()
    try:
        prepare_tables(args.input, args.data_dir)
        tables = load_tables(args.data_dir)
        merged, merge_notes = merge_tables(tables)
        summaries = build_summaries(merged)
        report = format_report(merge_notes, summaries)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    args.data_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.data_dir / "merged_equipment_data.csv", index=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Merged table saved to {args.data_dir / 'merged_equipment_data.csv'}")
    print(f"Summary saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
