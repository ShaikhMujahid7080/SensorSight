"""Reusable SensorSight Day 06 exploratory charts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

SENSOR_COLUMNS = [
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
]
FAILURE_TYPES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FAILURE_COLUMN = "Failure status (any flag)"
FAILURE_PALETTE = {0: "#287D8E", 1: "#E76F51"}
PALETTE = ["#287D8E", "#E9C46A", "#E76F51", "#6A4C93", "#2A9D8F"]
TYPE_PALETTE = {"L": "#287D8E", "M": "#E9C46A", "H": "#E76F51"}

sns.set_theme(style="whitegrid", context="notebook", palette=PALETTE)


def prepare_eda_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy the merged table and add Day 02's any-failure-flag status."""
    result = frame.copy()
    result[FAILURE_COLUMN] = result[FAILURE_TYPES].any(axis=1).astype(int)
    return result


def _caption(figure: plt.Figure, text: str) -> None:
    figure.text(0.01, 0.005, text, ha="left", va="bottom", fontsize=9, color="#444444")


def _save(figure: plt.Figure, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    return output


def plot_histograms(df: pd.DataFrame, output: Path) -> Path:
    """Plot KDE-overlay histograms for the five sensor measurements."""
    figure, axes = plt.subplots(2, 3, figsize=(14, 8))
    for index, (axis, column) in enumerate(zip(axes.flat, SENSOR_COLUMNS)):
        sns.histplot(data=df, x=column, kde=True, bins=35, color=PALETTE[index], ax=axis)
        axis.set_title(column)
        axis.set_xlabel(column)
        axis.set_ylabel("Machine count")
    axes.flat[-1].axis("off")
    figure.suptitle("AI4I sensor distributions with KDE curves", fontsize=16)
    _caption(figure, "Figure 1: Sensor histograms show distribution shape, spread, and skew.")
    figure.tight_layout(rect=(0, 0.045, 1, 0.95))
    path = _save(figure, output)
    plt.close(figure)
    return path


def plot_sensor_boxplots(df: pd.DataFrame, output: Path) -> Path:
    """Compare each sensor between healthy and failed records."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    handles = [Patch(facecolor=FAILURE_PALETTE[value], label="Failed" if value else "Healthy")
               for value in (0, 1)]
    for axis, column in zip(axes.flat, SENSOR_COLUMNS):
        data = [df.loc[df[FAILURE_COLUMN] == value, column].to_numpy() for value in (0, 1)]
        boxes = axis.boxplot(data, tick_labels=["Healthy (0)", "Failed (1)"], patch_artist=True,
                             showfliers=False, widths=0.58)
        for box, value in zip(boxes["boxes"], (0, 1)):
            box.set_facecolor(FAILURE_PALETTE[value])
            box.set_alpha(0.76)
        axis.set_title(column)
        axis.set_xlabel("Machine failure status")
        axis.set_ylabel(column)
    axes.flat[-1].axis("off")
    figure.legend(handles=handles, loc="upper right", title="Machine failure")
    figure.suptitle("Sensor distributions by machine failure status", fontsize=16)
    _caption(figure, "Figure 2: Side-by-side sensor boxplots compare healthy and failed machines.")
    figure.tight_layout(rect=(0, 0.045, 0.94, 0.94))
    path = _save(figure, output)
    plt.close(figure)
    return path


def plot_torque_speed(df: pd.DataFrame, output: Path) -> Path:
    """Plot torque versus rotational speed, colored by failure status."""
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x="Rotational speed [rpm]", y="Torque [Nm]", hue=FAILURE_COLUMN,
                    palette=FAILURE_PALETTE, alpha=0.5, s=24, linewidth=0, ax=axis)
    axis.set_title("Torque versus rotational speed by failure status")
    axis.set_xlabel("Rotational speed [rpm]")
    axis.set_ylabel("Torque [Nm]")
    axis.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=FAILURE_PALETTE[0], markersize=8, label="Healthy (0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=FAILURE_PALETTE[1], markersize=8, label="Failed (1)"),
    ], title="Failure status (any flag)")
    _caption(figure, "Figure 3: Torque-speed relationship with failures highlighted.")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    path = _save(figure, output)
    plt.close(figure)
    return path


def plot_correlation_heatmap(df: pd.DataFrame, output: Path) -> Path:
    """Plot annotated Pearson correlations for sensors and failure status."""
    figure, axis = plt.subplots(figsize=(8, 6))
    corr = df[SENSOR_COLUMNS + [FAILURE_COLUMN]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, cbar_kws={"label": "Pearson correlation"}, ax=axis)
    axis.set_title("Sensor and failure-label correlation matrix")
    axis.set_xlabel("Sensor / label")
    axis.set_ylabel("Sensor / label")
    axis.set_xticklabels(axis.get_xticklabels(), rotation=35, ha="right")
    _caption(figure, "Figure 4: Correlations describe linear association, not causation.")
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    path = _save(figure, output)
    plt.close(figure)
    return path


def plot_pairplot(df: pd.DataFrame, output: Path, sample_size: int = 1500) -> Path:
    """Plot pairwise sensor relationships on a reproducible sample."""
    sample = df.sample(n=min(sample_size, len(df)), random_state=606)
    grid = sns.pairplot(
        sample, vars=SENSOR_COLUMNS, hue=FAILURE_COLUMN, palette=FAILURE_PALETTE,
        diag_kind="hist", corner=True, height=2.05, plot_kws={"alpha": 0.48, "s": 13, "linewidth": 0},
    )
    grid.fig.suptitle(f"Sensor pairplot by failure status (sample n={len(sample):,})", y=1.01)
    grid.fig.text(0.01, 0.005, "Figure 5: Pairwise sensor views help identify combinations that separate failures.",
                  ha="left", va="bottom", fontsize=9, color="#444444")
    grid.fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(grid.fig)
    return output


def plot_failure_by_type(df: pd.DataFrame, output: Path) -> Path:
    """Plot any-flag failure percentages for L, M, and H product types."""
    rates = df.groupby("Type", observed=True)[FAILURE_COLUMN].mean().reindex(["L", "M", "H"]) * 100
    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(rates.index, rates.values, color=[TYPE_PALETTE[t] for t in rates.index], width=0.62)
    axis.set_title("Failure rate by product type")
    axis.set_xlabel("Product type")
    axis.set_ylabel("Machine failure rate [%]")
    axis.set_ylim(0, max(rates.values) * 1.24)
    for bar, rate in zip(bars, rates.values):
        axis.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f"{rate:.2f}%", ha="center")
    axis.legend(handles=[Patch(facecolor=TYPE_PALETTE[name], label=f"Type {name}") for name in rates.index],
                title="Product type", loc="upper right")
    _caption(figure, "Figure 6: Product-type failure percentages use the Day 02 any-flag definition.")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    path = _save(figure, output)
    plt.close(figure)
    return path


def plot_failure_mode_counts(df: pd.DataFrame, output: Path) -> Path:
    """Plot counts for the five failure-mode flags."""
    counts = df[FAILURE_TYPES].sum().sort_values(ascending=False)
    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(counts.index, counts.values, color=PALETTE[:len(counts)])
    axis.set_title("AI4I failure-mode flag counts")
    axis.set_xlabel("Failure mode")
    axis.set_ylabel("Machines with flag [count]")
    for bar, count in zip(bars, counts.values):
        axis.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f"{count}", ha="center")
    axis.legend(handles=[Patch(facecolor=color, label=name) for name, color in zip(counts.index, PALETTE)],
                title="Failure mode", loc="upper right")
    _caption(figure, "Figure 7: Failure-mode flags may overlap on records with multiple labels.")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    path = _save(figure, output)
    plt.close(figure)
    return path


def plot_failure_by_tool_wear(df: pd.DataFrame, output: Path) -> Path:
    """Plot failure rate over tool-wear intervals."""
    bins = [0, 50, 100, 150, 200, 254]
    work = df.copy()
    work["Tool wear band"] = pd.cut(work["Tool wear [min]"], bins=bins, include_lowest=True)
    grouped = work.groupby("Tool wear band", observed=False)[FAILURE_COLUMN].agg(["mean", "count"])
    centers = np.array([(interval.left + interval.right) / 2 for interval in grouped.index])
    rates = grouped["mean"].to_numpy() * 100
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(centers, rates, marker="o", linewidth=2.2, color=PALETTE[2], label="Observed failure rate")
    for center, rate, count in zip(centers, rates, grouped["count"]):
        axis.annotate(f"{rate:.1f}%\nn={count:,}", (center, rate), xytext=(0, 9),
                     textcoords="offset points", ha="center", fontsize=8)
    axis.set_title("Failure rate across tool-wear bands")
    axis.set_xlabel("Tool wear [min] (band midpoint)")
    axis.set_ylabel("Machine failure rate [%]")
    axis.set_ylim(0, max(rates) * 1.24)
    axis.legend()
    _caption(figure, "Figure 8: Binned rates reveal a sharp rise among high-wear records.")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    path = _save(figure, output)
    plt.close(figure)
    return path


def plot_synthetic_plant_line(df: pd.DataFrame, output: Path) -> Path:
    """Plot failure rates for synthetic plant and line assignments."""
    table = df.pivot_table(index="Plant", columns="Line", values=FAILURE_COLUMN, aggfunc="mean") * 100
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.heatmap(table, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0,
                cbar_kws={"label": "Failure rate [%]"}, linewidths=0.5, ax=axis)
    axis.set_title("Failure rate by synthetic plant and line")
    axis.set_xlabel("Synthetic production line")
    axis.set_ylabel("Synthetic plant")
    _caption(figure, "Figure 9: Plant and line assignments are synthetic; do not infer real site effects.")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    path = _save(figure, output)
    plt.close(figure)
    return path


def generate_all_charts(frame: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    """Generate and save the nine Day 06 EDA charts."""
    df = prepare_eda_frame(frame)
    functions = {
        "histograms": plot_histograms,
        "sensor_boxplots": plot_sensor_boxplots,
        "torque_speed_scatter": plot_torque_speed,
        "correlation_heatmap": plot_correlation_heatmap,
        "sensor_pairplot": plot_pairplot,
        "failure_by_type": plot_failure_by_type,
        "failure_mode_counts": plot_failure_mode_counts,
        "failure_by_tool_wear": plot_failure_by_tool_wear,
        "synthetic_plant_line": plot_synthetic_plant_line,
    }
    return {name: function(df, output_dir / f"{index:02d}_{name}.png")
            for index, (name, function) in enumerate(functions.items(), start=1)}
