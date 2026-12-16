"""Run the SensorSight Day 02 CSV summary."""

import argparse
import sys
from pathlib import Path

# Make the src-layout package importable when invoked as `python main.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sensorsight.metrics import build_summary
from sensorsight.reader import load_readings
from sensorsight.report import format_summary, write_report


def main() -> int:
    """Load the dataset, print metrics, and save the report."""
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Summarize the SensorSight AI4I dataset")
    parser.add_argument("--input", type=Path, default=project_root / "data/raw/ai4i2020.csv")
    parser.add_argument("--output", type=Path, default=project_root / "reports/day02_summary.txt")
    args = parser.parse_args()
    try:
        readings = load_readings(args.input)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    report = format_summary(build_summary(readings))
    print(report, end="")
    write_report(report, args.output)
    print(f"Report saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
