"""Figures for adapter inspection.

Every function takes prepared frames and returns a figure, so nothing here reads
files or prints. ``title`` is the ending of the figure title, normally ``Run.title``
("Qwen2.5 1.5B · rank 16"). Callers either ``fig.savefig(...)`` or display it; the notebook
does both.

Styling comes from :mod:`visualization.theme`, which mirrors Part A.0 of
``ETB_LLM_Categoriser.ipynb`` so both notebooks share one palette, one set of
figure sizes and one title/label style.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from visualization import theme
from visualization.theme import (
    AFTER_COLOR, BEFORE_COLOR, FIG_WIDTH, MUTED_TEXT,
    PLOT_COLORS, SINGLE_COLOR, TITLE_COLOR,
)

theme.apply()

PROJECTION_ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def projections(table):
    """Taxonomy order, limited to projections the adapter actually contains."""
    present = set(table["projection"])
    return [name for name in PROJECTION_ORDER if name in present]


def _heatmap(ax, grid, title, cmap=theme.HEATMAP_CMAP):
    image = ax.imshow(grid.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_xticks(range(grid.shape[1]), labels=grid.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(grid.shape[0]), labels=grid.index, fontsize=8)
    ax.set_title(title)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            value = grid.iat[row, col]
            ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=6.5,
                    color=theme.label_color(image, value))
    return image


def training_progress(history, fmt, title):
    """Loss on a log scale, plus throughput (MLX) or gradient norm and lr (PEFT).

    Validation loss is drawn as points when the history has a ``val_loss`` column
    with values (MLX logs); PEFT histories and logs without it still plot.
    """
    val = history.dropna(subset=["val_loss"]) if "val_loss" in history else history.iloc[0:0]
    history = history.dropna(subset=["loss"])
    fig, (ax_loss, ax_aux) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 4.6),
                                          gridspec_kw={"width_ratios": [1.35, 1]})

    ax_loss.plot(history.step, history.loss, color=SINGLE_COLOR, linewidth=0.9, alpha=0.35,
                 label="loss (per sample)")
    ax_loss.plot(history.step, history.smooth, color=SINGLE_COLOR, linewidth=2.0, label="smoothed")
    if len(val):
        ax_loss.plot(val.step, val.val_loss, color=PLOT_COLORS["orange"], linewidth=1.0,
                     marker="o", markersize=4, label="validation loss")
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("Iteration")
    ax_loss.set_ylabel("Loss (log scale)" if len(val) else "Training loss (log scale)")
    ax_loss.set_title("Training and validation loss" if len(val) else "Training loss")
    legend = ax_loss.legend(loc="upper right")
    for label in legend.get_texts():          # the raw line's alpha also tints its label
        label.set_color(TITLE_COLOR)
    theme.style_eda_axis(ax_loss)
    theme.thousands(ax_loss.xaxis, compact=True)

    if fmt == "mlx":
        ax_aux.plot(history.step, history.tok_s, color=SINGLE_COLOR, linewidth=1.6)
        ax_aux.set_ylabel("Tokens / second")
        ax_aux.set_title("Throughput")
        theme.style_eda_axis(ax_aux)
    else:
        ax_aux.plot(history.step, history.grad_norm, color=SINGLE_COLOR, linewidth=1.0, alpha=0.85,
                    label="grad norm")
        ax_aux.set_yscale("log")
        ax_aux.set_ylabel("Gradient norm (log scale)")
        twin = ax_aux.twinx()
        twin.plot(history.step, history.lr, color=PLOT_COLORS["orange"], linewidth=1.6,
                  label="learning rate")
        twin.set_ylabel("Learning rate")
        twin.grid(False)
        twin.spines["top"].set_visible(False)
        ax_aux.set_title("Gradient norm and learning rate")
        ax_aux.legend(loc="lower left")
        theme.style_eda_axis(ax_aux)

    ax_aux.set_xlabel("Iteration")
    theme.thousands(ax_aux.xaxis, compact=True)
    return theme.finish_figure(fig, f"Training progress · {title}", show=False)


def adapter_magnitudes(table, modules, title):
    """‖A‖/‖B‖ heatmaps per layer and projection, plus the B value distribution."""
    order = projections(table)
    grid_a = table.pivot(index="layer", columns="projection", values="a_norm")[order]
    grid_b = table.pivot(index="layer", columns="projection", values="b_norm")[order]

    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, 5.4),
                             gridspec_kw={"width_ratios": [1, 1, 1.1]})
    _heatmap(axes[0], grid_a, "‖A‖ (rank × input)")
    _heatmap(axes[1], grid_b, "‖B‖ (output × rank)")

    values = np.concatenate([parts["B"].ravel() for parts in modules.values()])
    axes[2].hist(values, bins=120, color=SINGLE_COLOR, edgecolor="white", linewidth=0.4, alpha=0.92)
    axes[2].axvline(0, color=PLOT_COLORS["red"], linewidth=1)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Adapter weight value")
    axes[2].set_ylabel("Count (log scale)")
    axes[2].set_title(f"B entries · mean {values.mean():+.4f} · std {values.std():.4f}")
    theme.style_eda_axis(axes[2], grid_axis="y")
    theme.thousands(axes[2].yaxis, compact=True)

    return theme.finish_figure(fig, f"Adapter magnitudes · {title}", show=False)


def effective_updates(table, title):
    """‖ΔW‖ per module and the singular-value spectrum of each update."""
    order = projections(table)
    grid = table.pivot(index="layer", columns="projection", values="dw_norm")[order]

    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 5.0),
                             gridspec_kw={"width_ratios": [1, 1.15]})
    _heatmap(axes[0], grid, "‖ΔW‖ per module", cmap=theme.UPDATE_CMAP)

    spectra = None
    for projection in order:
        subset = table[table.projection == projection]
        spectra = np.vstack(subset["sv"].to_numpy())
        axes[1].plot(range(1, spectra.shape[1] + 1), spectra.mean(axis=0),
                     marker="o", markersize=4, linewidth=1.6, label=projection)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Singular value index")
    axes[1].set_ylabel("Mean singular value of ΔW (log scale)")
    axes[1].set_title("How concentrated is each update?")
    axes[1].legend(ncol=2, fontsize=8)
    axes[1].set_xticks(range(1, spectra.shape[1] + 1))
    theme.style_eda_axis(axes[1])

    return theme.finish_figure(fig, f"Effective weight update · {title}", show=False)


def checkpoint_evolution(checkpoints, title):
    """Totals, per-projection growth, and a layer × checkpoint heatmap."""
    order = projections(checkpoints)
    per_step = (checkpoints.groupby(["step", "projection"])["dw_norm"].mean()
                .unstack("projection")[order])
    totals = checkpoints.groupby("step")["dw_norm"].agg(["sum", "mean", "max"])
    per_layer = checkpoints.pivot_table(index="layer", columns="step", values="dw_norm", aggfunc="mean")

    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, 5.2),
                             gridspec_kw={"width_ratios": [1, 1.2, 1]})

    axes[0].plot(totals.index, totals["sum"], marker="o", markersize=4,
                 color=SINGLE_COLOR, linewidth=2)
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Σ‖ΔW‖ over all modules")
    axes[0].set_title("Total adapter size")
    theme.style_eda_axis(axes[0])
    theme.thousands(axes[0].xaxis, compact=True)

    for projection in order:
        axes[1].plot(per_step.index, per_step[projection], marker="o", markersize=4,
                     linewidth=1.5, label=projection)
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Mean ‖ΔW‖ per module")
    axes[1].set_title("Growth by projection")
    axes[1].legend(ncol=2, fontsize=8)
    theme.style_eda_axis(axes[1])
    theme.thousands(axes[1].xaxis, compact=True)

    image = axes[2].imshow(per_layer.to_numpy(), cmap=theme.UPDATE_CMAP, aspect="auto")
    axes[2].set_xticks(range(per_layer.shape[1]), labels=per_layer.columns,
                       rotation=45, ha="right", fontsize=8)
    axes[2].set_yticks(range(per_layer.shape[0]), labels=per_layer.index, fontsize=8)
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("Layer")
    axes[2].set_title("Mean ‖ΔW‖ per layer")
    axes[2].grid(False)
    axes[2].spines[:].set_visible(False)
    fig.colorbar(image, ax=axes[2], fraction=0.046, pad=0.04, label="‖ΔW‖")

    return theme.finish_figure(fig, f"Checkpoint evolution · {title}", show=False), per_layer


def behaviour(sample, title):
    """Per-category recall, tuned confusion, and the answer mix. Returns metrics too.

    ``base`` is the instruct-tuned base model answering with thinking switched off.
    ``base_format_compliance`` is the share of *base* answers that contain 'Category:'.
    """
    from sklearn.metrics import accuracy_score, f1_score

    import config

    def scores(column):
        return (accuracy_score(sample.category, sample[column]),
                f1_score(sample.category, sample[column], average="macro", zero_division=0))

    compliance = sample.base_answer.str.contains("Category:").mean()
    base_acc, base_f1 = scores("base_pred")
    tuned_acc, tuned_f1 = scores("tuned_pred")

    recall = pd.DataFrame({
        "base": sample.groupby("category").apply(lambda rows: (rows.base_pred == rows.name).mean()),
        "tuned": sample.groupby("category").apply(lambda rows: (rows.tuned_pred == rows.name).mean()),
    })

    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, 5.2),
                             gridspec_kw={"width_ratios": [1.1, 1.15, 1]})

    positions = np.arange(len(recall))
    base_bars = axes[0].bar(positions - 0.2, recall["base"], width=0.4,
                           label=f"base (thinking off) · acc {base_acc:.0%}", color=BEFORE_COLOR)
    tuned_bars = axes[0].bar(positions + 0.2, recall["tuned"], width=0.4,
                             label=f"tuned · acc {tuned_acc:.0%}", color=AFTER_COLOR)
    theme.value_labels(axes[0], base_bars, recall["base"], formatter=lambda value: f"{value:.0%}")
    theme.value_labels(axes[0], tuned_bars, recall["tuned"], formatter=lambda value: f"{value:.0%}")
    axes[0].set_xticks(positions, labels=recall.index, rotation=35, ha="right", fontsize=8)
    axes[0].set_ylabel("Recall")
    axes[0].set_ylim(0, 1.22)
    axes[0].set_title("Per-category recall", pad=24)
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].text(0.0, 1.01, f"base (thinking off) wrote 'Category:' in {compliance:.0%} of answers",
                 transform=axes[0].transAxes, ha="left", va="bottom",
                 fontsize=8.5, color=MUTED_TEXT)
    theme.style_eda_axis(axes[0])

    observed = set(sample.category) | set(sample.tuned_pred)
    categories = [name for name in config.CATEGORIES if name in observed]
    if "INVALID" in observed:
        categories.append("INVALID")
    matrix = pd.crosstab(sample.category, sample.tuned_pred, normalize="index")
    matrix = matrix.reindex(index=categories, columns=categories, fill_value=0)
    image = axes[1].imshow(matrix.to_numpy(), cmap=theme.CONFUSION_CMAP, vmin=0, vmax=1)
    axes[1].set_xticks(range(len(matrix)), labels=matrix.columns, rotation=35, ha="right", fontsize=8)
    axes[1].set_yticks(range(len(matrix)), labels=matrix.index, fontsize=8)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title(f"Tuned confusion · macro F1 {tuned_f1:.2f}")
    axes[1].grid(False)
    axes[1].spines[:].set_visible(False)
    for row in range(len(matrix)):
        for col in range(len(matrix)):
            value = matrix.iat[row, col]
            if value:
                axes[1].text(col, row, f"{value:.0%}", ha="center", va="center", fontsize=7,
                             color=theme.label_color(image, value))

    mix = pd.DataFrame({
        "gold": sample.category.value_counts(normalize=True),
        "base (thinking off)": sample.base_pred.value_counts(normalize=True),
        "tuned": sample.tuned_pred.value_counts(normalize=True),
    }).reindex(categories, fill_value=0)
    mix.plot(kind="barh", ax=axes[2], color=[SINGLE_COLOR, BEFORE_COLOR, AFTER_COLOR], width=0.75)
    axes[2].set_xlabel("Share of answers")
    axes[2].set_title(f"Answer mix · base acc {base_acc:.0%} → tuned {tuned_acc:.0%}")
    axes[2].legend(fontsize=8)
    theme.style_eda_axis(axes[2], grid_axis="x")
    axes[2].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))

    metrics = {"base_accuracy": base_acc, "base_macro_f1": base_f1,
               "tuned_accuracy": tuned_acc, "tuned_macro_f1": tuned_f1,
               "base_format_compliance": compliance,
               "same_answer": float((sample.base_pred == sample.tuned_pred).mean())}
    return theme.finish_figure(fig, f"Base (thinking off) vs fine-tuned · {title}", show=False), metrics


def _scale_from_palette():
    """Sequential Plotly scale built from the project palette, so 3D matches 2D."""
    return [[0.0, "#f6f8f9"], [0.25, PLOT_COLORS["blue"]], [0.5, PLOT_COLORS["teal"]],
            [0.75, PLOT_COLORS["orange"]], [1.0, PLOT_COLORS["red"]]]


def _plotly_layout(title, xaxis_title, yaxis_title, zaxis_title, camera=None):
    """Shared Plotly look: white paper, project title colour, faint grids only."""
    scene = {
        "xaxis_title": xaxis_title,
        "yaxis_title": yaxis_title,
        "zaxis_title": zaxis_title,
        "xaxis": {"gridcolor": "#e3e8ea", "zeroline": False},
        "yaxis": {"gridcolor": "#e3e8ea", "zeroline": False},
        "zaxis": {"gridcolor": "#e3e8ea", "zeroline": False},
    }
    if camera:
        scene["camera"] = camera
    return {
        "title": {"text": title, "font": {"size": 16, "color": TITLE_COLOR}},
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        "font": {"family": "Menlo, Consolas, monospace", "size": 11, "color": TITLE_COLOR},
        "height": 620,
        "margin": {"l": 0, "r": 0, "t": 60, "b": 0},
        "scene": scene,
    }


def surface_3d(per_layer, title):
    """Iteration × layer × mean ‖ΔW‖ as an interactive Plotly surface."""
    import plotly.graph_objects as go

    figure = go.Figure(go.Surface(
        x=[int(step) for step in per_layer.columns],
        y=[int(layer) for layer in per_layer.index],
        z=per_layer.to_numpy(),
        colorscale=_scale_from_palette(),
        colorbar={"title": "‖ΔW‖", "outlinewidth": 0},
    ))
    figure.update_layout(**_plotly_layout(
        f"Layer × checkpoint × ‖ΔW‖ · {title}",
        xaxis_title="Iteration",
        yaxis_title="Layer",
        zaxis_title="Mean ‖ΔW‖",
        camera={"eye": {"x": 1.7, "y": -1.6, "z": 1.2}},
    ))
    return figure


def checkpoint_pca(checkpoints, title):
    """Checkpoint path in three principal components of the module-norm vectors."""
    import plotly.graph_objects as go
    from sklearn.decomposition import PCA

    features = checkpoints.pivot_table(index="step", columns="module", values="dw_norm")
    spread = features.std(ddof=0).replace(0, 1)
    standardised = (features - features.mean()) / spread
    reduction = PCA(n_components=3).fit(standardised)
    coords = reduction.transform(standardised)
    explained = reduction.explained_variance_ratio_

    figure = go.Figure(go.Scatter3d(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
        mode="lines+markers+text",
        text=[str(step) for step in features.index],
        textposition="top center",
        textfont={"size": 10, "color": MUTED_TEXT},
        marker={"size": 5, "color": features.index, "colorscale": _scale_from_palette(),
                "line": {"width": 1, "color": "white"},
                "colorbar": {"title": "Iteration", "outlinewidth": 0}},
        line={"width": 4, "color": PLOT_COLORS["purple"]},
    ))
    figure.update_layout(**_plotly_layout(
        (f"Checkpoint path in PCA space · {title} "
         f"(PC1–3 = {explained.sum():.0%} of variance)"),
        xaxis_title=f"PC1 ({explained[0]:.0%})",
        yaxis_title=f"PC2 ({explained[1]:.0%})",
        zaxis_title=f"PC3 ({explained[2]:.0%})",
    ))
    return figure
