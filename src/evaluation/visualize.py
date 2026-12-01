"""Visualization utilities for GenePert model evaluation."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.evaluate import summarize_per_fold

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


# Reshape results (per perturbation)
# ==================================

def _normalize_per_perturbation_results(results, metrics):
    """Normalize per-perturbation results into {metric: {model: np.ndarray}}."""
    if isinstance(results, pd.DataFrame):
        return _dataframe_to_metric_map(results, metrics)

    if not isinstance(results, dict) or not results:
        raise ValueError("results must be a non-empty dict or pandas DataFrame.")

    normalized = {metric: {} for metric in metrics}
    for model_name, model_metrics in results.items():
        if not isinstance(model_metrics, dict):
            raise TypeError(
                f"Expected metric dict for model '{model_name}', "
                f"got {type(model_metrics).__name__}."
            )
        for metric in metrics:
            if metric not in model_metrics:
                raise KeyError(f"Metric '{metric}' missing for model '{model_name}'.")
            values = np.asarray(model_metrics[metric], dtype=float).ravel()
            normalized[metric][str(model_name)] = values

    return normalized


# Reshape results (per fold)
# ==========================

def _normalize_per_fold_results(results, metrics):
    """
    Normalize per-fold results into {metric: {model: np.ndarray}}.

    Accepts:
    - {model_name: [{"mse": ..., "pearson_delta": ...}, ...]} (list of fold dicts)
    - {model_name: {"mse": [...], "pearson_delta": [...]}} (dict of metric lists)
    - pandas.DataFrame with a 'model' column and one column per metric
      (one row per fold), or the per-perturbation table from
      ``Evaluate.evaluate_table`` (has 'fold' and 'perturbation' columns),
      which is first averaged per fold with ``summarize_per_fold``.
    """
    if isinstance(results, pd.DataFrame):
        if "perturbation" in results.columns:
            results = summarize_per_fold(results, metrics=list(metrics))
        return _dataframe_to_metric_map(results, metrics)

    if not isinstance(results, dict) or not results:
        raise ValueError("results must be a non-empty dict or pandas DataFrame.")

    normalized = {metric: {} for metric in metrics}
    for model_name, fold_data in results.items():
        if isinstance(fold_data, list):
            if not fold_data:
                raise ValueError(f"Fold list for model '{model_name}' is empty.")
            for metric in metrics:
                values = []
                for fold_idx, fold_metrics in enumerate(fold_data):
                    if not isinstance(fold_metrics, dict) or metric not in fold_metrics:
                        raise KeyError(
                            f"Metric '{metric}' missing in fold {fold_idx} "
                            f"for model '{model_name}'."
                        )
                    values.append(fold_metrics[metric])
                normalized[metric][str(model_name)] = np.asarray(values, dtype=float)
        elif isinstance(fold_data, dict):
            for metric in metrics:
                if metric not in fold_data:
                    raise KeyError(
                        f"Metric '{metric}' missing for model '{model_name}'."
                    )
                normalized[metric][str(model_name)] = np.asarray(
                    fold_data[metric], dtype=float
                ).ravel()
        else:
            raise TypeError(
                f"Expected list of fold dicts or metric dict for model "
                f"'{model_name}', got {type(fold_data).__name__}."
            )

    return normalized


# Reshape results (table)
# =======================

def _dataframe_to_metric_map(df, metrics, model_col="model"):
    """Convert a tidy DataFrame with model and metric columns into a metric map."""
    if model_col not in df.columns:
        raise KeyError(f"DataFrame must contain a '{model_col}' column.")

    missing_metrics = [m for m in metrics if m not in df.columns]
    if missing_metrics:
        raise KeyError(f"DataFrame is missing metric column(s): {missing_metrics}")

    normalized = {metric: {} for metric in metrics}
    for model_name, group in df.groupby(model_col, sort=False):
        for metric in metrics:
            normalized[metric][str(model_name)] = group[metric].to_numpy(dtype=float)

    return normalized


# Boxplot drawing
# ===============

def _plot_metric_boxplots(
    metric_map,
    metrics,
    title,
    y_suffix="",
    show_points=True,
    figsize=None,
    save_path=None,
    show=False,
    seed=42,
):
    """Render side-by-side boxplots across models for each requested metric."""
    n_metrics = len(metrics)
    if figsize is None:
        figsize = (6 * n_metrics, 5)

    # Create one panel per metric
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize, squeeze=False)
    axes_list = list(axes[0])
    rng = np.random.default_rng(seed)

    for ax, metric in zip(axes_list, metrics):
        model_scores = metric_map[metric]
        model_names = list(model_scores.keys())
        # Drop NaN values (e.g. undefined pearson_delta)
        cleaned_arrays = []
        for name in model_names:
            arr = model_scores[name]
            cleaned_arrays.append(arr[np.isfinite(arr)])

        # Warn (don't crash) if a model has no valid values
        undefined = [n for n, a in zip(model_names, cleaned_arrays) if a.size == 0]
        if undefined:
            warnings.warn(
                f"'{metric}' is undefined (no finite values) for model(s) "
                f"{undefined}; they are shown as 'undefined' in the plot. "
                "This is expected for pearson_delta of a no-change baseline.",
                stacklevel=3,
            )

        # Draw the boxplots (one box per model)
        box = ax.boxplot(
            cleaned_arrays,
            tick_labels=model_names,
            patch_artist=True,
            showfliers=not show_points,
        )

        # Box colours and black median line
        colors = plt.cm.Set2(np.linspace(0, 1, max(len(model_names), 3)))
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        for median in box["medians"]:
            median.set_color("black")
            median.set_linewidth(1.5)

        # Black dots: each dot = one perturbation or one fold
        if show_points:
            for idx, arr in enumerate(cleaned_arrays, start=1):
                if arr.size == 0:
                    continue
                jitter = rng.normal(loc=idx, scale=0.05, size=arr.size)
                ax.scatter(jitter, arr, color="black", alpha=0.5, s=18, zorder=3)

        # Write 'undefined' where a model has no valid values
        for idx, arr in enumerate(cleaned_arrays, start=1):
            if arr.size == 0:
                ax.text(
                    idx,
                    0.5,
                    "undefined",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="center",
                    rotation=90,
                    color="grey",
                    fontsize=10,
                )

        # Titles, axis labels and grid
        metric_label = METRIC_LABELS.get(metric, metric)
        ylabel = f"{metric_label} ({y_suffix})" if y_suffix else metric_label
        ax.set_title(metric_label, fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    # Save the figure as PNG
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig, axes_list


# Boxplots per perturbation
# =========================

def plot_per_perturbation_boxplots(
    results,
    metrics=DEFAULT_METRICS,
    title="Per-Perturbation Evaluation Metrics Across Models",
    show_points=True,
    figsize=None,
    save_path=None,
    show=False,
    seed=42,
):
    """
    Plot boxplots of per-perturbation evaluation scores across models.

    Parameters
    ----------
    results : dict or pandas.DataFrame
        Either ``{model_name: {metric_name: 1D array-like}}`` (such as the
        output of ``Evaluate.evaluate_per_perturbation``) or a DataFrame with
        a ``'model'`` column and one column per metric.
    metrics : sequence of str, default=("mse", "pearson_delta")
        Metrics to plot as side-by-side subplots.
    title : str
        Figure suptitle.
    show_points : bool, default=True
        Overlay jittered individual perturbation scores on each boxplot.
    figsize : tuple of (float, float), optional
        Matplotlib figure size.
    save_path : str or Path, optional
        If provided, save the figure to this path.
    show : bool, default=False
        Whether to call ``plt.show()``.
    seed : int, default=42
        Random seed used for point jittering.

    Returns
    -------
    tuple[matplotlib.figure.Figure, list[matplotlib.axes.Axes]]
    """
    metrics = tuple(metrics)
    if not metrics:
        raise ValueError("metrics must contain at least one metric name.")

    metric_map = _normalize_per_perturbation_results(results, metrics)
    return _plot_metric_boxplots(
        metric_map=metric_map,
        metrics=metrics,
        title=title,
        y_suffix="per perturbation",
        show_points=show_points,
        figsize=figsize,
        save_path=save_path,
        show=show,
        seed=seed,
    )


# Boxplots per fold
# =================

def plot_per_fold_boxplots(
    results,
    metrics=DEFAULT_METRICS,
    title="Per-Fold Cross-Validation Metrics Across Models",
    show_points=True,
    figsize=None,
    save_path=None,
    show=False,
    seed=42,
):
    """
    Plot boxplots of per-fold cross-validation metrics across models.

    Parameters
    ----------
    results : dict or pandas.DataFrame
        Accepted formats:
        - ``{model_name: [fold_metrics_dict, ...]}`` (e.g. list of dicts from
          ``Evaluate.evaluate`` across CV folds)
        - ``{model_name: {metric_name: 1D array-like}}``
        - pandas DataFrame with a ``'model'`` column and one column per metric.
    metrics : sequence of str, default=("mse", "pearson_delta")
        Metrics to plot as side-by-side subplots.
    title : str
        Figure suptitle.
    show_points : bool, default=True
        Overlay jittered individual fold scores on each boxplot.
    figsize : tuple of (float, float), optional
        Matplotlib figure size.
    save_path : str or Path, optional
        If provided, save the figure to this path.
    show : bool, default=False
        Whether to call ``plt.show()``.
    seed : int, default=42
        Random seed used for point jittering.

    Returns
    -------
    tuple[matplotlib.figure.Figure, list[matplotlib.axes.Axes]]
    """
    metrics = tuple(metrics)
    if not metrics:
        raise ValueError("metrics must contain at least one metric name.")

    metric_map = _normalize_per_fold_results(results, metrics)
    return _plot_metric_boxplots(
        metric_map=metric_map,
        metrics=metrics,
        title=title,
        y_suffix="per fold",
        show_points=show_points,
        figsize=figsize,
        save_path=save_path,
        show=show,
        seed=seed,
    )
