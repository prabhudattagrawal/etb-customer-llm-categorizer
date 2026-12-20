"""Charts for ETB_Model_Comparison.ipynb, in the shared project theme.

Each function takes tables from :mod:`evaluation.model_comparison` and returns a figure.
XGBoost is always grey; the LLM runs keep one colour each in every chart.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.plots import normalized_confusion
from visualization import theme

_RUN_COLORS = [theme.PLOT_COLORS[name] for name in ("blue", "teal", "orange", "purple", "red", "green")]


def model_colors(names):
    """First model (XGBoost) grey, then one palette colour per LLM run."""
    names = list(names)
    return {name: theme.BEFORE_COLOR if i == 0 else _RUN_COLORS[(i - 1) % len(_RUN_COLORS)]
            for i, name in enumerate(names)}


def grouped_bars(table, colors, title, ylabel="Score", ylim=(0, 1.12), fmt="{:.2f}", legend="Model"):
    """Rows of ``table`` on the x axis, one bar per column. Missing values get no bar."""
    fig, ax = plt.subplots(figsize=theme.FIG_BAR)
    positions, width = np.arange(len(table)), 0.8 / max(len(table.columns), 1)
    for i, name in enumerate(table.columns):
        values = pd.to_numeric(table[name], errors="coerce")
        bars = ax.bar(positions + (i - (len(table.columns) - 1) / 2) * width, values.fillna(0), width,
                      color=colors[name], edgecolor="white", linewidth=0.8, label=name)
        ax.bar_label(bars, labels=["" if pd.isna(v) else fmt.format(v) for v in values], padding=3, fontsize=8)
    ax.set_xticks(positions, labels=table.index)
    if len(table) > 4:
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    theme.legend_outside(ax, legend)
    theme.style_eda_axis(ax)
    return theme.finish_figure(fig, title, show=False)


def confusion_grid(panels, title, what="category"):
    """Row-normalised confusion matrices side by side.

    ``panels`` is a list of (panel title, truth, predictions, labels).
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(theme.FIG_WIDTH, 6), squeeze=False)
    for ax, (name, truth, pred, labels) in zip(axes[0], panels):
        matrix = normalized_confusion(pd.DataFrame({"category": list(truth), "pred": list(pred)}), "pred", labels)
        image = ax.imshow(matrix.to_numpy(), cmap=theme.CONFUSION_CMAP, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(matrix.shape[1]), labels=matrix.columns, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(matrix.shape[0]), labels=matrix.index, fontsize=8)
        ax.set_xlabel(f"Predicted {what}")
        ax.set_ylabel(f"Actual {what}")
        ax.set_title(name, fontsize=12)
        ax.grid(False)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix.iat[row, col]
                if value:
                    ax.text(col, row, f"{value:.0%}", ha="center", va="center", fontsize=8,
                            color=theme.label_color(image, value))
    return theme.finish_figure(fig, title, show=False)


def agreement_and_overlap(agreement, overlap):
    """Agreement matrix beside the count of rows missed by each set of models."""
    fig, axes = plt.subplots(1, 2, figsize=(theme.FIG_WIDTH, 5), gridspec_kw={"width_ratios": [1, 1.4]})
    image = axes[0].imshow(agreement.to_numpy(dtype=float), cmap=theme.CONFUSION_CMAP, vmin=0, vmax=1)
    axes[0].set_xticks(range(len(agreement)), labels=agreement.columns, rotation=20, ha="right", fontsize=9)
    axes[0].set_yticks(range(len(agreement)), labels=agreement.index, fontsize=9)
    axes[0].set_title("Same answer", fontsize=12)
    axes[0].grid(False)
    for row in range(len(agreement)):
        for col in range(len(agreement)):
            value = agreement.iat[row, col]
            axes[0].text(col, row, f"{value:.0%}", ha="center", va="center", fontsize=9,
                         color=theme.label_color(image, value))
    shown = overlap.iloc[::-1]
    bars = axes[1].barh(shown.index, shown.to_numpy(), color=theme.SINGLE_COLOR, height=0.65)
    axes[1].bar_label(bars, padding=3, fontsize=9)
    axes[1].set_xlabel("Rows")
    axes[1].set_title("Who misses the row", fontsize=12)
    axes[1].margins(x=0.1)
    theme.style_eda_axis(axes[1], grid_axis="x")
    return theme.finish_figure(fig, "Agreement and error overlap", show=False)


def intervals(table, title="Score differences with 95% bootstrap intervals"):
    """Forest plot: one panel per metric, one line per model pair, zero marked."""
    metrics = list(dict.fromkeys(table["metric"]))
    names = {"accuracy": "Accuracy", "macro_f1": "Macro-F1"}
    fig, axes = plt.subplots(1, len(metrics), figsize=(theme.FIG_WIDTH, 4), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        rows = table[table["metric"] == metric].iloc[::-1]
        positions = np.arange(len(rows))
        ax.hlines(positions, rows["ci_low"], rows["ci_high"], color=theme.SINGLE_COLOR, linewidth=2)
        ax.plot(rows["difference"], positions, "o", color=theme.SINGLE_COLOR)
        for y, value in zip(positions, rows["difference"]):
            ax.annotate(f"{value:+.3f}", (value, y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9)
        ax.axvline(0, color=theme.PLOT_COLORS["red"], linewidth=1, linestyle="--")
        ax.set_yticks(positions, labels=[f"{a} − {b}" for a, b in zip(rows["first"], rows["second"])])
        ax.set_ylim(-0.5, len(rows) - 0.2)
        ax.set_xlabel(f"{names.get(metric, metric)} difference")
        theme.style_eda_axis(ax, grid_axis="x")
    return theme.finish_figure(fig, title, show=False)


def cost_bars(costs, colors, columns=("training hours", "evaluation s per row", "accuracy per training hour")):
    """One small bar chart per cost measure that at least one run has; None when there is none."""
    columns = [name for name in columns if name in costs and costs[name].notna().any()]
    if not columns:
        return None
    fig, axes = plt.subplots(1, len(columns), figsize=(theme.FIG_WIDTH, 4.2), squeeze=False)
    for ax, column in zip(axes[0], columns):
        values = costs[column].dropna()
        bars = ax.bar(values.index, values.to_numpy(), color=[colors[name] for name in values.index], width=0.5)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set_title(column.capitalize(), fontsize=12)
        ax.margins(x=0.3, y=0.15)
        theme.style_eda_axis(ax)
    return theme.finish_figure(fig, "Cost of each LLM run", show=False)
