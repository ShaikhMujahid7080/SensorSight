"""Run Day 07 statistics, Bayes examples, and the Phase 1 report."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from sensorsight.plots import FAILURE_COLUMN, prepare_eda_frame, plot_correlation_heatmap
from sensorsight.stats import FAILURE_FLAGS, SENSOR_COLUMNS, bayes_posterior, correlation_matrix, profile_stats

DAY02_FAILURE_RATE = 0.0348


def plot_air_temperature_normal(frame: pd.DataFrame, output: Path) -> tuple[float, float, float]:
    """Save an air-temperature histogram overlaid with its fitted normal PDF."""
    values = frame["Air temperature [K]"].to_numpy(dtype=float)
    mean = float(np.mean(values))
    standard_deviation = float(np.std(values, ddof=1))
    skewness = float(frame["Air temperature [K]"].skew())
    x_values = np.linspace(values.min(), values.max(), 500)
    density = np.exp(-0.5 * ((x_values - mean) / standard_deviation) ** 2) / (
        standard_deviation * math.sqrt(2 * math.pi)
    )

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(values, bins=35, density=True, color="#287D8E", alpha=0.62,
              edgecolor="white", label="Observed air-temperature density")
    axis.plot(x_values, density, color="#E76F51", linewidth=2.5,
              label=f"Fitted normal (mean={mean:.2f}, SD={standard_deviation:.2f})")
    axis.set_title("Air temperature versus fitted normal distribution")
    axis.set_xlabel("Air temperature [K]")
    axis.set_ylabel("Probability density")
    axis.legend()
    figure.text(0.01, 0.005, "Day 07: A fitted normal reference; the histogram shape need not be normal.",
                ha="left", va="bottom", fontsize=9, color="#444444")
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return mean, standard_deviation, skewness


def make_bayes_results(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Evaluate posterior failure probabilities for three conditions."""
    failure = frame[FAILURE_FLAGS].any(axis=1).astype(int)
    conditions = {
        "Tool wear > 200 min": frame["Tool wear [min]"] > 200,
        "Torque > 60 Nm": frame["Torque [Nm]"] > 60,
        "Product type L": frame["Type"].astype(str).eq("L"),
    }
    return {name: bayes_posterior(failure, condition) for name, condition in conditions.items()}


def _bayes_lines(results: dict[str, dict[str, float | int]]) -> list[str]:
    """Format Bayes terms and posterior values for the summary."""
    lines = [
        "Condition | n(condition) | P(condition | failure) | P(failure) | P(condition) | P(failure | condition)",
        "--------- | ------------ | --------------------- | ----------- | ------------ | ---------------------",
    ]
    for name, result in results.items():
        lines.append(
            f"{name} | {result['condition_records']:,} | {result['p_condition_given_failure']:.4f} "
            f"({result['p_condition_given_failure']:.2%}) | {result['p_failure']:.4f} "
            f"({result['p_failure']:.2%}) | {result['p_condition']:.4f} "
            f"({result['p_condition']:.2%}) | {result['p_failure_given_condition']:.4f} "
            f"({result['p_failure_given_condition']:.2%})"
        )
    return lines


def build_day07_report(
    frame: pd.DataFrame,
    profiles: dict[str, pd.DataFrame | dict[int, pd.DataFrame] | pd.Series],
    correlations: pd.DataFrame,
    bayes: dict[str, dict[str, float | int]],
    normal_stats: tuple[float, float, float],
) -> str:
    """Format statistical outputs and interpretation as a plain-text report."""
    mean, standard_deviation, skewness = normal_stats
    air_process_correlation = float(correlations.loc["Air temperature [K]", "Process temperature [K]"])
    speed_torque_correlation = float(correlations.loc["Rotational speed [rpm]", "Torque [Nm]"])
    failure_rate_any = float(frame[FAILURE_FLAGS].any(axis=1).mean())
    raw_label_rate = float(frame["Machine failure"].mean())
    lines = [
        "SensorSight - Day 07 Statistics and Probability",
        "=" * 51,
        f"Cleaned records: {len(frame):,}",
        "Sensor profiles are split by the source Machine failure column (0=healthy, 1=failed).",
        f"Source Machine failure rate after Day 05 row filtering: {raw_label_rate:.2%}.",
        f"Day 02-compatible any-failure-flag rate: {failure_rate_any:.2%}; full source reference: {DAY02_FAILURE_RATE:.2%}.",
        "The cleaned set omits 19 highly incomplete rows, so its any-flag rate rounds to 3.49% rather than the full-source 3.48%.",
        "",
        "Overall sensor profile (mean / median / sample variance / sample SD / min / max / skewness):",
        profiles["overall"].to_string(float_format=lambda value: f"{value:.4f}"),
        "",
        "Sensor profile by source Machine failure label:",
    ]
    for label, table in profiles["by_machine_failure"].items():
        lines.extend([f"Machine failure = {label}:", table.to_string(float_format=lambda value: f"{value:.4f}"), ""])
    lines.extend([
        "Sensor Pearson correlation matrix:",
        correlations.to_string(float_format=lambda value: f"{value:+.4f}"),
        "",
        "Correlation interpretation:",
        f"  Air and process temperature move together strongly in the cleaned data (r={air_process_correlation:+.2f}); Day 06's uncleaned merged data showed about +0.88.",
        f"  Rotational speed and torque move in opposite directions strongly (cleaned r={speed_torque_correlation:+.2f}; Day 06 raw/merged r=-0.875). Day 03's raw covariance was -1,563.911; covariance magnitude depends on sensor units, while correlation is standardized.",
        "  Day 07 uses Day 05's median imputations, row drops, and low-failure IQR caps, so its correlations need not exactly equal Days 03/06. Other sensor pairs are weak; correlation is not causation.",
        "",
        "Air-temperature normal reference:",
        f"  Fitted normal mean={mean:.4f} K, sample SD={standard_deviation:.4f} K, skewness={skewness:+.4f}.",
        "  Day 06's histogram shows several local peaks, so this fitted normal is a reference curve rather than a good full-distribution model.",
        "",
        "Bayes' theorem:",
        "  P(Failure | Condition) = P(Condition | Failure) * P(Failure) / P(Condition)",
        "  Failure here means at least one positive TWF/HDF/PWF/OSF/RNF flag (same definition as Day 02).",
        *_bayes_lines(bayes),
        "",
        "Interpretation: tool wear >200 min and torque >60 Nm have posterior failure probabilities above the roughly 3.48% source baseline. Product type L has a smaller elevation. These are conditional associations, not guarantees or causal effects.",
        "",
        "Normal-distribution figure: reports/figures/day07/air_temperature_normal_fit.png",
        "Reused Day 06 correlation heatmap: reports/figures/day07/sensor_correlation_heatmap.png",
    ])
    return "\n".join(lines) + "\n"


def build_phase1_report(
    day07_text: str,
    bayes: dict[str, dict[str, float | int]],
    normal_stats: tuple[float, float, float],
) -> str:
    """Summarize the seven Phase 1 days and the final statistical results."""
    posterior_wear = bayes["Tool wear > 200 min"]["p_failure_given_condition"]
    posterior_torque = bayes["Torque > 60 Nm"]["p_failure_given_condition"]
    posterior_type_l = bayes["Product type L"]["p_failure_given_condition"]
    mean, sd, skew = normal_stats
    return f"""# SensorSight Phase 1 Report - Days 01 to 07

## Project and phase objective

SensorSight is a predictive-maintenance learning project using the AI4I 2020 synthetic machine dataset. Phase 1 covered Python foundations, numerical computing, data handling, cleaning, visualization, and introductory statistics in preparation for machine-learning workflows.

## Daily progress

| Day | Topic | Work completed and evidence |
| --- | --- | --- |
| 01 | AI/ML orientation and setup | Created the project environment, repository structure, and initial test notebook. |
| 02 | Core Python | Built a modular standard-library CSV reader, `SensorReading` model, metrics, and summary report. The 10,000-row source produced 348 any-flag failures (3.48%). |
| 03 | NumPy and linear algebra | Implemented matrix and distance operations from scratch, checked results against NumPy, computed covariance, and compared healthy-centroid anomaly scores. Nine of the top ten anomalies were source-labeled failures. |
| 04 | Pandas manipulation | Split data into readings, failures, synthetic equipment, and maintenance tables; validated joins retained all 10,000 rows; created grouped summaries and pivots. |
| 05 | Cleaning and preprocessing | Generated reproducibly corrupted data, documented imputations/outlier choices, removed 100 duplicates and 19 overly incomplete rows, and produced a cleaned dataset with zero missing values. Unchanged sensor cells matched the source exactly. |
| 06 | Visualization and EDA | Created nine charts and numeric interpretations. Failure rates were 4.05% for L, 2.70% for M, and 2.39% for H; torque-speed correlation was -0.875. Plant/line fields were explicitly marked synthetic. |
| 07 | Statistics and probability | Computed NumPy-based sensor profiles overall and by source failure label, correlation matrix, a fitted normal reference, and Bayes posterior examples. |

## Phase 1 statistical findings

- The full-source reference failure rate is 3.48% when failure means any positive TWF/HDF/PWF/OSF/RNF flag. Day 05 removed 19 records with at least three gaps; the cleaned data therefore gives a slightly different 3.49% any-flag rate. The raw `Machine failure` column is a separate label and is retained for the requested healthy/failed statistical split.
- Air and process temperatures are strongly positively correlated (r=+0.88); torque and rotational speed are strongly negatively correlated (r=-0.88), consistent with the Day 03 covariance and Day 06 heatmap.
- Failed machines have higher median torque (53.6 vs. 39.9 Nm) and tool wear (165.5 vs. 107.0 min) in the Day 06 EDA. Failure rate above 200 minutes of wear was 15.49%, compared with 2.49% at or below 200 minutes.
- Day 07's conditional probabilities are: failure given tool wear >200 min **{posterior_wear:.2%}**, failure given torque >60 Nm **{posterior_torque:.2%}**, and failure given product type L **{posterior_type_l:.2%}**. These probabilities show association and are not causal guarantees.
- Air temperature has fitted reference mean {mean:.3f} K, sample SD {sd:.3f} K, and skewness {skew:+.3f}; the observed histogram is not perfectly normal and shows local peaks.

## Learning outcomes and next phase

Phase 1 established a reproducible data path from CSV ingestion through cleaning, grouped analysis, visualization, and statistical reasoning. The dataset is highly imbalanced, so later models should use stratified splits and report recall, precision, F1, balanced accuracy, and PR-AUC rather than accuracy alone. Candidate features include torque, rotational speed, and tool wear; model evaluation must avoid treating correlations as causes or synthetic plant/line assignments as real operational information.

## Supporting outputs

- Day 02 summary: `reports/day02_summary.txt`
- Day 03 summary: `reports/day03_summary.txt`
- Day 04 summary: `reports/day04_summary.txt`
- Day 05 summary and cleaning log: `reports/day05_summary.txt`, `reports/day05_cleaning_log.md`
- Day 06 findings and figures: `reports/day06_insights.md`, `reports/figures/day06/`
- Day 07 summary and figures: `reports/day07_summary.txt`, `reports/figures/day07/`
"""


def main() -> int:
    """Load cleaned data, save profiles/figures/Bayes results and Phase 1 report."""
    parser = argparse.ArgumentParser(description="Run SensorSight Day 07 statistics and probability")
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/ai4i2020_clean.csv")
    parser.add_argument("--summary", type=Path, default=ROOT / "reports/day07_summary.txt")
    parser.add_argument("--phase1", type=Path, default=ROOT / "reports/phase1_report.md")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "reports/figures/day07")
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    if len(frame) == 0:
        raise ValueError("Cleaned dataset has no rows")
    profiles = profile_stats(frame)
    correlations = correlation_matrix(frame)
    bayes = make_bayes_results(frame)
    normal_figure = args.figure_dir / "air_temperature_normal_fit.png"
    heatmap_figure = args.figure_dir / "sensor_correlation_heatmap.png"
    normal_stats = plot_air_temperature_normal(frame, normal_figure)
    plot_correlation_heatmap(prepare_eda_frame(frame), heatmap_figure)

    report = build_day07_report(frame, profiles, correlations, bayes, normal_stats)
    phase1 = build_phase1_report(report, bayes, normal_stats)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.phase1.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(report, encoding="utf-8")
    args.phase1.write_text(phase1, encoding="utf-8")
    print(report)
    print(f"Day 07 report saved: {args.summary}")
    print(f"Phase 1 report saved: {args.phase1}")
    print(f"Figures saved under: {args.figure_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
