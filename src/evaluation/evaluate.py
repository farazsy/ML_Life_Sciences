import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error


class Evaluate:
    """
    Evaluate predicted gene expression against experimentally
    observed gene expression, including control-relative metrics.
    """

    def __init__(self, control_mean, metrics=None):
        # Accept (n_genes,) or (1, n_genes).
        self.control_mean = np.asarray(control_mean, dtype=float).ravel()

        # Default metrics
        self.metrics = metrics or [
            "mse",
            "rmse",
            "mae",
            "pearson",
            "pearson_delta",
            "mse_de",
            "pearson_delta_de",
        ]

    def _validate(self, y_true, y_pred):

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Shape mismatch: y_true {y_true.shape}, y_pred {y_pred.shape}"
            )

        if y_true.ndim != 2:
            raise ValueError("Targets and predictions must be 2D arrays.")

        if self.control_mean.size != y_true.shape[1]:
            raise ValueError("Control mean must contain one value per target gene.")

        return y_true, y_pred

    def _rowwise_metric(self, y_true, y_pred, metric):

        results = []

        for true_row, pred_row in zip(y_true, y_pred):
            results.append(metric(true_row, pred_row))

        return float(np.nanmean(results)) if not np.all(np.isnan(results)) else np.nan

    # -------------------------
    # Individual metrics
    # -------------------------

    def mse(self, y_true, y_pred):
        """Mean Squared Error."""
        return self._rowwise_metric(y_true, y_pred, mean_squared_error)

    def rmse(self, y_true, y_pred):
        """Root Mean Squared Error, averaged per perturbation."""
        return self._rowwise_metric(
            y_true, y_pred, lambda true, pred: np.sqrt(mean_squared_error(true, pred))
        )

    def mae(self, y_true, y_pred):
        """Mean Absolute Error."""
        return self._rowwise_metric(y_true, y_pred, mean_absolute_error)

    def pearson(self, y_true, y_pred):
        """Mean Pearson correlation across perturbations."""

        return self._rowwise_metric(y_true, y_pred, self._pearson_row)

    def pearson_delta(self, y_true, y_pred):
        """Pearson correlation of expression changes relative to controls."""

        true_delta = y_true - self.control_mean
        pred_delta = y_pred - self.control_mean

        return self._rowwise_metric(true_delta, pred_delta, self._pearson_row)

    # -------------------------
    # Top-DE-gene metrics (GEARS-style): each row restricted to its own DE genes
    # -------------------------

    def _de_rows(self, y_true, y_pred, de_idx):
        if de_idx is None:
            raise ValueError("DE metrics need de_idx (n_rows x n_de column indices).")
        de_idx = np.asarray(de_idx)
        rows = np.arange(len(y_true))[:, None]
        ctrl = self.control_mean[de_idx]
        return y_true[rows, de_idx], y_pred[rows, de_idx], ctrl

    def mse_de(self, y_true, y_pred, de_idx=None):
        """MSE on each perturbation's top DE genes."""
        true, pred, _ = self._de_rows(y_true, y_pred, de_idx)
        return self._rowwise_metric(true, pred, mean_squared_error)

    def pearson_delta_de(self, y_true, y_pred, de_idx=None):
        """Pearson delta on each perturbation's top DE genes."""
        true, pred, ctrl = self._de_rows(y_true, y_pred, de_idx)
        return self._rowwise_metric(true - ctrl, pred - ctrl, self._pearson_row)

    @staticmethod
    def _pearson_row(true, pred):

        if len(true) < 2:
            return np.nan

        if np.std(true) == 0 or np.std(pred) == 0:
            return np.nan

        return float(pearsonr(true, pred)[0])

    # -------------------------
    # Evaluation pipeline
    # -------------------------

    DE_METRICS = ("mse_de", "pearson_delta_de")

    def evaluate(self, y_true, y_pred, de_idx=None):

        y_true, y_pred = self._validate(y_true, y_pred)

        results = {}

        for metric_name in self.metrics:
            metric_function = getattr(self, metric_name, None)

            if metric_function is None or not callable(metric_function):
                raise ValueError(f"Unknown metric: {metric_name}")

            if metric_name in self.DE_METRICS:
                if de_idx is not None:
                    results[metric_name] = metric_function(y_true, y_pred, de_idx)
            else:
                results[metric_name] = metric_function(y_true, y_pred)

        return results

    def per_row(self, y_true, y_pred, de_idx=None):
        """Metrics per perturbation (rows), for plots and error analysis."""
        y_true, y_pred = self._validate(y_true, y_pred)
        rows = []
        for i in range(len(y_true)):
            idx = None if de_idx is None else np.asarray(de_idx)[i : i + 1]
            rows.append(self.evaluate(y_true[i : i + 1], y_pred[i : i + 1], idx))
        return rows

    def report(self, y_train, y_pred_train, y_test, y_pred_test, de_train=None, de_test=None):

        train_metrics = self.evaluate(y_train, y_pred_train, de_train)
        test_metrics = self.evaluate(y_test, y_pred_test, de_test)

        return {"train": train_metrics, "test": test_metrics}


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
