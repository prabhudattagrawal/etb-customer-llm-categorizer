"""The project's one chart theme.

The notebooks import this module, so a palette or size change happens once:

* ``ETB_LLM_Categoriser.ipynb`` — Part A.0 imports the palette, figure sizes and the
  ``style_eda_axis`` / ``thousands`` / ``legend_outside`` / ``finish_figure`` helpers.
* ``ETB_LoRA_Inspection.ipynb`` — via :mod:`visualization.plots`, which calls
  :func:`apply` at import.
* ``ETB_Model_Comparison.ipynb`` — via :mod:`visualization.comparison`.

Palette
-------
Six hues, used in taxonomy order for per-category charts. Single-series charts are
always blue. Charts that compare a "before" state with an "after" state keep the
before series muted grey, so the highlight colour always means "after training".
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ---- Palette ---------------------------------------------------------------------------
PLOT_COLORS = {
    "blue": "#4c8da5",
    "teal": "#65A69A",
    "orange": "#e5a15b",
    "red": "#FA5F55",
    "purple": "#746da8",
    "green": "#8c9a73",
}
CATEGORY_COLORS = [PLOT_COLORS[name] for name in ("blue", "teal", "orange", "red", "purple", "green")]
SINGLE_COLOR = PLOT_COLORS["blue"]
BEFORE_COLOR = "#b0bec5"           # base model / "before" series
AFTER_COLOR = PLOT_COLORS["teal"]  # fine-tuned / "after" series
TITLE_COLOR = "#243746"
MUTED_TEXT = "#546e7a"

# ---- Figure sizes ----------------------------------------------------------------------
FIG_WIDTH = 14
FIG_BAR = (FIG_WIDTH, 5)
FIG_DIAGRAM = (FIG_WIDTH, 7)
FIG_HEATMAP = (FIG_WIDTH, 6)
GRID_ROW_HEIGHT = 3.4

# ---- Colormaps -------------------------------------------------------------------------
HEATMAP_CMAP = "viridis"      # magnitudes, low -> high
UPDATE_CMAP = "magma"         # effective weight updates
CONFUSION_CMAP = "RdBu_r"     # same as evaluation/plots.py


def apply():
    """Install the project rcParams. Safe to call more than once."""
    plt.rcParams.update({
        "figure.dpi": 100,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "axes.titlecolor": TITLE_COLOR,
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
        "legend.frameon": False,
        "legend.fontsize": 10,
        "legend.title_fontsize": 10,
        "axes.prop_cycle": plt.cycler(color=CATEGORY_COLORS),
    })


def style_eda_axis(ax, grid_axis="y"):
    """Shared look for data charts: no top/right spines, faint dashed grid behind the data."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.25)
    ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)
    ax.set_axisbelow(True)


def thousands(axis, compact=False):
    """Format numeric ticks with separators, optionally using compact 1k notation."""
    if compact:
        axis.set_major_formatter(FuncFormatter(
            lambda value, _: f"{value / 1_000:g}k" if abs(value) >= 1_000 else f"{value:g}"
        ))
    else:
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.10g}"))


def legend_outside(ax, title=None):
    """Legend to the right of the plot area, the same place in every chart."""
    ax.legend(title=title, bbox_to_anchor=(1.02, 1), loc="upper left")


def finish_figure(fig, title=None, show=True):
    """Common ending for every chart: optional figure title, tight layout, display.

    ``show=False`` lets a caller save the figure and display it itself.
    """
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", color=TITLE_COLOR)
    fig.tight_layout(rect=(0, 0, 1, 0.97) if title else None)
    if show:
        plt.show()
    return fig


def label_color(image, value):
    """White or near-black, whichever reads better on this cell of a heatmap."""
    red, green, blue, _ = image.cmap(image.norm(value))
    return "white" if 0.299 * red + 0.587 * green + 0.114 * blue < 0.5 else "#222222"


def value_labels(ax, bars, values, formatter=lambda value: f"{value:g}", horizontal=False):
    """Write each bar's value just outside its tip — the categoriser bars all carry labels."""
    for bar, value in zip(bars, values):
        if horizontal:
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                    " " + formatter(value), va="center", ha="left",
                    fontsize=8, color=MUTED_TEXT)
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    formatter(value), va="bottom", ha="center",
                    fontsize=8, color=MUTED_TEXT)
