"""Plotting helpers shared by the notebook and the evaluation scripts."""
import pandas as pd

import config


def normalized_confusion(predictions, prediction_col, labels=None):
    """Row-normalized confusion matrix in taxonomy order.

    Rows are the actual category, columns the predicted one, so each row sums to
    1 (or 0 for a category that never appears). Labels missing from the data are
    dropped; unexpected labels found in the data are appended in sorted order.
    """
    labels = list(config.CATEGORIES if labels is None else labels)
    if "category" not in predictions.columns or prediction_col not in predictions.columns:
        raise ValueError(f"predictions need 'category' and '{prediction_col}' columns")
    observed = set(predictions["category"].dropna()) | set(predictions[prediction_col].dropna())
    ordered = [label for label in labels if label in observed]
    ordered.extend(sorted(observed - set(ordered)))
    if not ordered:
        raise ValueError("Cannot plot a confusion matrix without category labels.")
    matrix = pd.crosstab(
        predictions["category"], predictions[prediction_col], normalize="index"
    )
    return matrix.reindex(index=ordered, columns=ordered, fill_value=0)


def plot_confusion_matrix(predictions, prediction_col, title, labels=None, figsize=None):
    """Draw a row-normalized confusion matrix with percentage annotations."""
    import matplotlib.pyplot as plt

    matrix = normalized_confusion(predictions, prediction_col, labels)
    ordered = list(matrix.index)
    if figsize is None:
        figsize = (max(8, len(ordered) * 1.35), max(6, len(ordered) * 1.05))
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=0, vmax=1)
    ax.set_xticks(range(len(ordered)), labels=ordered, rotation=35, ha="right")
    ax.set_yticks(range(len(ordered)), labels=ordered)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title(title)
    for row in range(len(ordered)):
        for col in range(len(ordered)):
            value = matrix.iat[row, col]
            ax.text(col, row, f"{value:.0%}", ha="center", va="center",
                    color="white" if value > 0.55 else "#222222", fontsize=9)
    fig.colorbar(image, ax=ax, label="Share of actual category")
    plt.tight_layout()
    plt.show()
    return matrix
