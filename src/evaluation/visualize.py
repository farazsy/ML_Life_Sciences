"""
Boxplots of MSE and Pearson delta, made directly from the team's experiment
results dictionary ({experiment_id: {config, validation, data, folds,
summary}}, as defined in the team's results schema).

Nothing here splits data, trains or cross-validates: everything is read from
the results. Combine several experiments by merging their dictionaries:

    results = {**Orch(ridge_config).run(), **Orch(knn_config).run()}

    plot_per_perturbation_boxplots(results, save_path="per_perturbation.png")
    plot_per_fold_boxplots(results, save_path="per_fold.png")

Each experiment id in the dictionary becomes one box in the plots.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.evaluate import Evaluate


# Plot settings
# =============

DEFAULT_METRICS = ("mse", "pearson_delta")

METRIC_LABELS = {
    "mse": "MSE",
    "rmse": "RMSE",
    "mae": "MAE",
    "pearson": "Pearson Correlation",
    "pearson_delta": "Pearson Delta",
}


# Per-fold table
# ==============


def per_fold_table(results, metrics=DEFAULT_METRICS, split="test"):
    """
    One row per (model, fold), read straight from each fold's stored metrics.

    Columns: model, fold, <one column per metric>.
    """
    rows = []

    for experiment_id, experiment in results.items():
        for fold in experiment["folds"]:
            fold_metrics = fold["metrics"][split]

            missing = [m for m in metrics if m not in fold_metrics]
            if missing:
                raise KeyError(
                    f"'{experiment_id}' fold {fold['fold']} has no {missing} in its "
                    f"{split} metrics. Add them to the 'Evaluate' section of its config."
                )

            row = {"model": experiment_id, "fold": fold["fold"]}
            row.update({m: fold_metrics[m] for m in metrics})
            rows.append(row)

    return pd.DataFrame(rows)


# Per-perturbation table
# ======================


def per_perturbation_table(results, metrics=DEFAULT_METRICS, split="test"):
    """
    One row per (model, fold, perturbation).

    Scores each perturbation from the stored true values, predictions and
    control profile, using the same Evaluate metrics as the pipeline.

    Columns: model, fold, perturbation, <one column per metric>.
    """
    tables = []

    for experiment_id, experiment in results.items():
        data = experiment["data"]
        y_true = np.asarray(data["y_true"], dtype=float)
        ids = np.asarray(data["perturbation_ids"])

        evaluator = Evaluate(data["control"], metrics=list(metrics))

        for fold in experiment["folds"]:
            idx = np.asarray(fold[f"{split}_indices"])
            y_pred = fold["predictions"][split]

            scores = evaluator.evaluate_per_perturbation(y_true[idx], y_pred)

            table = pd.DataFrame(scores)
            table.insert(0, "perturbation", ids[idx])
            table.insert(0, "fold", fold["fold"])
            table.insert(0, "model", experiment_id)
            tables.append(table)

    return pd.concat(tables, ignore_index=True)


# Boxplot drawing
# ===============


def _plot_boxplots(table, metrics, title, unit, figsize, save_path, show, seed):
    """One panel per metric, one box per model, one dot per row of the table."""

    models = list(dict.fromkeys(table["model"]))  # keep experiment order
    rng = np.random.default_rng(seed)

    # Create one panel per metric
    if figsize is None:
        figsize = (max(6, 1.6 * len(models) + 2) * len(metrics), 5)
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize, squeeze=False)
    axes = list(axes[0])

    colors = plt.cm.Set2(np.linspace(0, 1, max(len(models), 3)))

    for ax, metric in zip(axes, metrics):
        # Values per model, without NaN (e.g. undefined pearson_delta)
        values = []
        for model in models:
            v = table.loc[table["model"] == model, metric].to_numpy(dtype=float)
            values.append(v[np.isfinite(v)])

        # Warn (don't crash) if a model has no valid values
        undefined = [m for m, v in zip(models, values) if v.size == 0]
        if undefined:
            warnings.warn(
                f"'{metric}' is undefined for {undefined}; shown as 'undefined'. "
                "This is expected for pearson_delta when predictions equal the control.",
                stacklevel=3,
            )

        # Draw the boxplots (one box per model)
        box = ax.boxplot(
            values, tick_labels=models, patch_artist=True, showfliers=False
        )
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for median in box["medians"]:
            median.set_color("black")
            median.set_linewidth(1.5)

        # Black dots: each dot is one perturbation or one fold
        for i, v in enumerate(values, start=1):
            if v.size:
                x = rng.normal(loc=i, scale=0.05, size=v.size)
                ax.scatter(x, v, color="black", alpha=0.5, s=18, zorder=3)
            else:
                ax.text(
                    i, 0.5, "undefined", transform=ax.get_xaxis_transform(),
                    ha="center", va="center", rotation=90, color="grey",
                )

        # Titles, axis labels and grid
        label = METRIC_LABELS.get(metric, metric)
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_ylabel(f"{label} ({unit})", fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    # Save the figure as PNG
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig, axes


# Boxplots per perturbation
# =========================


def plot_per_perturbation_boxplots(
    results,
    metrics=DEFAULT_METRICS,
    split="test",
    title="Per-Perturbation Metrics",
    figsize=None,
    save_path=None,
    show=False,
    seed=42,
):
    """Boxplots with one dot per perturbation, for every experiment in results."""

    metrics = tuple(metrics)
    table = per_perturbation_table(results, metrics=metrics, split=split)
    return _plot_boxplots(
        table, metrics, title, "per perturbation", figsize, save_path, show, seed
    )


# Boxplots per fold
# =================


def plot_per_fold_boxplots(
    results,
    metrics=DEFAULT_METRICS,
    split="test",
    title="Per-Fold Metrics",
    figsize=None,
    save_path=None,
    show=False,
    seed=42,
):
    """Boxplots with one dot per fold, for every experiment in results."""

    metrics = tuple(metrics)
    table = per_fold_table(results, metrics=metrics, split=split)
    return _plot_boxplots(
        table, metrics, title, "per fold", figsize, save_path, show, seed
    )
