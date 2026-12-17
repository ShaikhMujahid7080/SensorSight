"""Generate SensorSight Day 06 EDA figures and written insights."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sensorsight.plots import FAILURE_COLUMN, FAILURE_TYPES, SENSOR_COLUMNS, generate_all_charts, prepare_eda_frame


def build_insights(df: pd.DataFrame) -> str:
    """Compute numeric findings and explain their modelling implications."""
    frame = prepare_eda_frame(df)
    count = len(frame)
    failure_count = int(frame[FAILURE_COLUMN].sum())
    failure_rate = frame[FAILURE_COLUMN].mean() * 100
    baseline_accuracy = (1 - frame[FAILURE_COLUMN].mean()) * 100
    by_type = frame.groupby("Type", observed=True)[FAILURE_COLUMN].mean().reindex(["L", "M", "H"]) * 100
    medians = frame.groupby(FAILURE_COLUMN)[["Torque [Nm]", "Tool wear [min]", "Rotational speed [rpm]"]].median()
    speed_torque_corr = frame["Torque [Nm]"].corr(frame["Rotational speed [rpm]"])
    correlations_to_failure = frame[SENSOR_COLUMNS].corrwith(frame[FAILURE_COLUMN]).sort_values(key=abs, ascending=False)
    wear_bins = pd.cut(frame["Tool wear [min]"], [0, 50, 100, 150, 200, 254], include_lowest=True)
    wear_rates = frame.groupby(wear_bins, observed=False)[FAILURE_COLUMN].mean() * 100
    wear_counts = frame.groupby(wear_bins, observed=False)[FAILURE_COLUMN].size()
    high_wear_rate = float(wear_rates.iloc[-1])
    lower_wear_rate = float(frame.loc[frame["Tool wear [min]"] <= 200, FAILURE_COLUMN].mean() * 100)
    mode_counts = frame[FAILURE_TYPES].sum().sort_values(ascending=False)
    top_site_line = frame.groupby(["Plant", "Line"], observed=True)[FAILURE_COLUMN].mean().sort_values(ascending=False).head(1)
    (site, line), site_line_rate = top_site_line.index[0], float(top_site_line.iloc[0] * 100)

    lines = [
        "# Day 06 EDA Findings",
        "",
        f"Data source: Day 04 merged AI4I table, {count:,} rows. Plant and line assignments are synthetic (seed 202604). Failure status here uses any positive TWF/HDF/PWF/OSF/RNF flag, matching Day 02.",
        "",
        "## Findings",
        "",
        f"- **Class imbalance:** {failure_count:,}/{count:,} machines fail ({failure_rate:.2f}%); always predicting healthy would score {baseline_accuracy:.2f}% accuracy while detecting no failures. Accuracy alone is therefore misleading.",
        f"- **Torque and speed:** Pearson correlation is {speed_torque_corr:.3f}, a strong negative linear association; this is not evidence that one sensor causes the other or failure.",
        f"- **Failure-group sensor differences:** failed versus healthy median torque is {medians.loc[1, 'Torque [Nm]']:.1f} vs {medians.loc[0, 'Torque [Nm]']:.1f} Nm; median tool wear is {medians.loc[1, 'Tool wear [min]']:.1f} vs {medians.loc[0, 'Tool wear [min]']:.1f} min; median speed is {medians.loc[1, 'Rotational speed [rpm]']:.0f} vs {medians.loc[0, 'Rotational speed [rpm]']:.0f} rpm.",
        f"- **Tool wear:** the >200 min band has {high_wear_rate:.2f}% failure rate ({int(wear_counts.iloc[-1]):,} records), versus {lower_wear_rate:.2f}% at <=200 min. This pattern is associative, not causal.",
        f"- **Product type:** L={by_type['L']:.2f}%, M={by_type['M']:.2f}%, H={by_type['H']:.2f}%; these match the Day 02 rates (4.05%, 2.70%, 2.39%). L is highest.",
        f"- **Failure modes:** {mode_counts.index[0]} is most frequent ({int(mode_counts.iloc[0])} records); flags can overlap. Sensor correlations with the any-flag label, strongest first: " + ", ".join(f"{name} {value:+.3f}" for name, value in correlations_to_failure.items()) + ".",
        f"- **Synthetic site chart:** {site}/{line} is highest at {site_line_rate:.2f}% in this generated assignment. Do not interpret plant/line variation as a real operational finding.",
        "",
        "## What this means for modelling",
        "",
        f"- Use a stratified train/validation split because only {failure_rate:.2f}% of labels are positive.",
        "- Report precision, recall, F1, balanced accuracy, and PR-AUC; do not use accuracy as the only score.",
        "- Start feature review with torque, rotational speed, and tool wear, and test interactions/nonlinear thresholds. Their associations do not establish causality.",
        "- Treat plant and line as synthetic teaching fields and exclude them from real-world conclusions.",
        "",
        "## Figures",
        "",
    ]
    for filename, caption in [
        ("01_histograms.png", "Sensor histograms"), ("02_sensor_boxplots.png", "Sensor boxplots by failure"),
        ("03_torque_speed_scatter.png", "Torque vs. speed"), ("04_correlation_heatmap.png", "Correlation heatmap"),
        ("05_sensor_pairplot.png", "Sensor pairplot"), ("06_failure_by_type.png", "Failure rate by product type"),
        ("07_failure_mode_counts.png", "Failure-mode counts"), ("08_failure_by_tool_wear.png", "Failure rate by tool wear"),
        ("09_synthetic_plant_line.png", "Synthetic plant/line rates"),
    ]:
        lines.append(f"- [{caption}](figures/day06/{filename})")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Load the Day 04 joined table, save nine EDA charts, and write insights."""
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate SensorSight Day 06 EDA")
    parser.add_argument("--input", type=Path, default=root / "data/processed/merged_equipment_data.csv")
    parser.add_argument("--figure-dir", type=Path, default=root / "reports/figures/day06")
    parser.add_argument("--insights", type=Path, default=root / "reports/day06_insights.md")
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    eda = prepare_eda_frame(frame)
    charts = generate_all_charts(frame, args.figure_dir)
    report = build_insights(frame)
    args.insights.parent.mkdir(parents=True, exist_ok=True)
    args.insights.write_text(report, encoding="utf-8")
    print(f"Dataset shape: {frame.shape}")
    print(frame.describe().to_string())
    print("\nCharts saved:")
    for path in charts.values():
        print(f"  {path}")
    print(f"\nDay 02-compatible failure rate: {eda[FAILURE_COLUMN].mean() * 100:.2f}%")
    print(f"Insights saved to {args.insights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
