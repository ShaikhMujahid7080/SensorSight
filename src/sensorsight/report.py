"""Format, print, and save the Day 02 summary."""

from pathlib import Path


def format_summary(summary: dict[str, object]) -> str:
    """Format calculated metrics as a readable text report."""
    lines = [
        "SensorSight - AI4I 2020 Day 02 Summary",
        "=" * 42,
        f"Total records: {summary['total_records']}",
        f"Unique machines: {summary['unique_machines']}",
        f"Failures: {summary['failure_count']} ({summary['failure_rate_percent']:.2f}%)",
        "",
        "Failure rate by product type:",
    ]
    for product_type, rate in summary["failure_rate_by_type"].items():
        lines.append(f"  {product_type}: {rate:.2f}%")
    lines.extend(["", "Failure label counts:"])
    for failure_type, count in summary["failure_type_counts"].items():
        lines.append(f"  {failure_type}: {count}")
    lines.extend(["", "Sensor statistics (min-max; average):"])
    for name, stats in summary["sensor_statistics"].items():
        low, high = stats["range"]
        lines.append(f"  {name}: {low:g}-{high:g}; average {stats['average']:.2f}")
    lines.extend([
        "", f"Average process-air temperature difference (failed): {summary['average_temp_difference_failed']:.2f} K",
        f"Average process-air temperature difference (healthy): {summary['average_temp_difference_healthy']:.2f} K",
        f"High-risk machines (tool wear > 200 min): {summary['high_risk_count']}",
        "", "Top 5 torque readings:",
    ])
    for reading in summary["top_torque_readings"]:
        lines.append(f"  UDI {reading.udi} / {reading.product_id} ({reading.product_type}): {reading.torque:.1f} Nm")
    return "\n".join(lines) + "\n"


def write_report(report_text: str, output_path: str | Path) -> None:
    """Write the formatted report, creating parent directories as needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as report_file:
        report_file.write(report_text)
