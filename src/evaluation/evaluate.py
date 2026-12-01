import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error


# Evaluate class
# ==============

class Evaluate:
    """
    Evaluate predicted gene expression against experimentally
    observed gene expression, including control-relative metrics.
    """

    # Setup
    # =====

    def __init__(self, control_mean, metrics=None):
        self.control_mean = np.asarray(control_mean, dtype=float)

        # Default metrics
        self.metrics = metrics or [
            "mse",
            "rmse",
            "mae",
            "pearson",
            "pearson_delta",
        ]

    # Input checks
    # ============

    def _validate(self, y_true, y_pred):

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Shape mismatch: y_true {y_true.shape}, y_pred {y_pred.shape}"
            )

        if y_true.ndim != 2:
            raise ValueError("Targets and predictions must be 2D arrays.")

        n_genes = y_true.shape[1]
        if self.control_mean.shape not in [(n_genes,), (1, n_genes)]:
            raise ValueError(
                f"Control mean shape {self.control_mean.shape} does not match "
                f"{n_genes} target genes."
            )

        return y_true, y_pred

    # Helpers
    # =======

    def _rowwise_values(self, y_true, y_pred, metric):
        """Return per-perturbation metric values as a 1D float array."""
        return np.array(
            [metric(true_row, pred_row) for true_row, pred_row in zip(y_true, y_pred)],
            dtype=float,
        )

    @staticmethod
    def _aggregate(values):
        valid = values[~np.isnan(values)]
        return float(np.mean(valid)) if valid.size else float(np.nan)

    # Metrics: MSE and Pearson delta (per perturbation)
    # =================================================

    def _metric_values(self, metric_name, y_true, y_pred):
        """Compute per-perturbation values for a supported built-in metric."""
        ctrl = self.control_mean.ravel()
        dispatch = {
            # MSE per perturbation
            "mse": lambda: self._rowwise_values(y_true, y_pred, mean_squared_error),
            "rmse": lambda: self._rowwise_values(
                y_true,
                y_pred,
                lambda true, pred: np.sqrt(mean_squared_error(true, pred)),
            ),
            "mae": lambda: self._rowwise_values(y_true, y_pred, mean_absolute_error),
            "pearson": lambda: self._rowwise_values(y_true, y_pred, self._pearson_row),
            # PEARSON DELTA per perturbation: subtract control first, then correlate
            "pearson_delta": lambda: self._rowwise_values(
                y_true - ctrl, y_pred - ctrl, self._pearson_row
            ),
        }
        if metric_name not in dispatch:
            raise ValueError(f"Unknown metric: {metric_name}")
        return dispatch[metric_name]()

    # Metrics averaged over perturbations
    # ===================================

    def mse(self, y_true, y_pred):
        """Mean Squared Error."""
        return self._aggregate(self._metric_values("mse", y_true, y_pred))

    def rmse(self, y_true, y_pred):
        """Root Mean Squared Error, averaged per perturbation."""
        return self._aggregate(self._metric_values("rmse", y_true, y_pred))

    def mae(self, y_true, y_pred):
        """Mean Absolute Error."""
        return self._aggregate(self._metric_values("mae", y_true, y_pred))

    def pearson(self, y_true, y_pred):
        """Mean Pearson correlation across perturbations."""
        return self._aggregate(self._metric_values("pearson", y_true, y_pred))

    def pearson_delta(self, y_true, y_pred):
        """Pearson correlation of expression changes relative to controls."""
        return self._aggregate(self._metric_values("pearson_delta", y_true, y_pred))

    # Pearson helper
    # ==============

    @staticmethod
    def _pearson_row(true, pred):

        if len(true) < 2:
            return np.nan

        if np.std(true) == 0 or np.std(pred) == 0:
            return np.nan

        return float(pearsonr(true, pred)[0])

    # Per-perturbation results
    # ========================

    def evaluate_per_perturbation(self, y_true, y_pred):
        """Return per-perturbation metric arrays {metric_name: np.ndarray}."""
        y_true, y_pred = self._validate(y_true, y_pred)
        return {
            metric_name: self._metric_values(metric_name, y_true, y_pred)
            for metric_name in self.metrics
        }

    # Results table
    # =============

    def evaluate_table(
        self, y_true, y_pred, perturbations=None, model=None, fold=None
    ):
        """
        Per-perturbation results as a tidy DataFrame.

        Columns: model, fold, perturbation, <one column per metric>.
        One row per perturbation, so rows from different models can be paired
        on (fold, perturbation) and concatenated across folds/models with
        ``pd.concat``. This is the input format for the boxplot functions.

        Pearson-based metrics are NaN when undefined, e.g. pearson_delta for a
        no-change baseline (predicted change is all zeros, so correlation is
        undefined).
        """
        per_pert = self.evaluate_per_perturbation(y_true, y_pred)
        n_rows = len(next(iter(per_pert.values())))

        if perturbations is None:
            perturbations = [f"pert_{i}" for i in range(n_rows)]
        perturbations = [str(p) for p in perturbations]
        if len(perturbations) != n_rows:
            raise ValueError(
                f"Got {len(perturbations)} perturbation names for {n_rows} rows."
            )

        table = pd.DataFrame(
            {
                "model": model,
                "fold": fold,
                "perturbation": perturbations,
                **per_pert,
            }
        )
        return table

    # Summary results
    # ===============

    def evaluate(self, y_true, y_pred):

        y_true, y_pred = self._validate(y_true, y_pred)

        results = {}

        for metric_name in self.metrics:
            metric_function = getattr(self, metric_name, None)

            if metric_function is None or not callable(metric_function):
                raise ValueError(f"Unknown metric: {metric_name}")

            results[metric_name] = metric_function(y_true, y_pred)

        return results

    # Train vs test report
    # ====================

    def report(self, y_train, y_pred_train, y_test, y_pred_test):

        train_metrics = self.evaluate(y_train, y_pred_train)
        test_metrics = self.evaluate(y_test, y_pred_test)

        return {"train": train_metrics, "test": test_metrics}


# Per-fold results
# ================

def summarize_per_fold(table, metrics=None):
    """
    Collapse a per-perturbation table (from ``Evaluate.evaluate_table``) into
    one row per (model, fold): the mean of each metric over that fold's
    perturbations, ignoring NaN. A metric that is NaN for every perturbation
    in a fold stays NaN. Also adds ``n_perturbations``.
    """
    required = {"model", "fold"}
    missing = required - set(table.columns)
    if missing:
        raise KeyError(f"Table is missing column(s): {sorted(missing)}")

    if metrics is None:
        metrics = [
            c for c in table.columns if c not in ("model", "fold", "perturbation")
        ]

    grouped = table.groupby(["model", "fold"], sort=False)
    summary = grouped[list(metrics)].mean()
    summary["n_perturbations"] = grouped.size()
    return summary.reset_index()
