"""
Tests for the boxplots, using small synthetic results dictionaries in the
team's results schema (RESULTS_SCHEMA.md), so no data files are needed.
"""

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.evaluate import Evaluate
from src.evaluation.visualize import (
    per_fold_table,
    per_perturbation_table,
    plot_per_fold_boxplots,
    plot_per_perturbation_boxplots,
)
from sklearn.model_selection import KFold

N_PERTS, N_DIMS, N_GENES, N_FOLDS = 20, 8, 30, 4
METRICS = ["mse", "rmse", "mae", "pearson", "pearson_delta"]


# Test data: results dictionary in the RESULTS_SCHEMA.md format
# ==============================================================


def make_results(model_name, noise, y, ctrl, ids, seed):
    """One experiment's results; predictions are the truth plus noise."""
    rng = np.random.default_rng(seed)
    evaluator = Evaluate(ctrl, metrics=METRICS)
    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    folds = []
    for fold, (train_idx, test_idx) in enumerate(kfold.split(y), start=1):
        pred_train = y[train_idx] + rng.normal(scale=noise, size=y[train_idx].shape)
        pred_test = y[test_idx] + rng.normal(scale=noise, size=y[test_idx].shape)
        folds.append(
            {
                "fold": fold,
                "train_indices": train_idx,
                "test_indices": test_idx,
                "train_ids": ids[train_idx].tolist(),
                "test_ids": ids[test_idx].tolist(),
                "predictions": {"train": pred_train, "test": pred_test},
                "metrics": evaluator.report(
                    y[train_idx], pred_train, y[test_idx], pred_test
                ),
                "metadata": {},
            }
        )

    return {
        "config": {"Trainer": {"model_name": model_name}},
        "validation": {"method": "cross_validation", "n_splits": N_FOLDS},
        "data": {
            "perturbation_ids": ids,
            "target_genes": [f"G{i}" for i in range(y.shape[1])],
            "y_true": y,
            "control": ctrl,
        },
        "folds": folds,
        "summary": {},
    }


def synthetic_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(N_PERTS, N_DIMS))
    ctrl = rng.normal(size=(1, N_GENES))  # same shape as Orch's control
    y = ctrl + X @ rng.normal(size=(N_DIMS, N_GENES)) * 0.3
    y += rng.normal(scale=0.1, size=y.shape)
    ids = np.array([f"PERT{i}" for i in range(N_PERTS)])
    return X, y, ctrl, ids


class TestBoxplotsFromResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y, ctrl, ids = synthetic_data()
        cls.ids = ids
        cls.results = {
            "ridge": make_results("ridge", 0.1, y, ctrl, ids, seed=1),
            "knn": make_results("knn", 0.2, y, ctrl, ids, seed=2),
        }

    def tearDown(self):
        plt.close("all")

    # Per-fold table
    # ==============

    def test_per_fold_table_reads_stored_metrics(self):
        table = per_fold_table(self.results)
        self.assertEqual(list(table.columns), ["model", "fold", "mse", "pearson_delta"])
        self.assertEqual(len(table), 2 * N_FOLDS)

        stored = self.results["ridge"]["folds"][0]["metrics"]["test"]
        row = table[(table.model == "ridge") & (table.fold == 1)].iloc[0]
        self.assertEqual(row["mse"], stored["mse"])
        self.assertEqual(row["pearson_delta"], stored["pearson_delta"])

    def test_per_fold_table_explains_missing_metric(self):
        with self.assertRaisesRegex(KeyError, "Evaluate"):
            per_fold_table(self.results, metrics=["not_a_metric"])

    # Per-perturbation table
    # ======================

    def test_per_perturbation_table_has_every_test_perturbation_once(self):
        table = per_perturbation_table(self.results)
        self.assertEqual(len(table), 2 * N_PERTS)
        ridge = table[table.model == "ridge"]
        self.assertEqual(sorted(ridge.perturbation), sorted(self.ids))

    def test_per_perturbation_scores_average_to_fold_metrics(self):
        table = per_perturbation_table(self.results)
        for model, experiment in self.results.items():
            for fold in experiment["folds"]:
                rows = table[(table.model == model) & (table.fold == fold["fold"])]
                stored = fold["metrics"]["test"]
                self.assertAlmostEqual(rows["mse"].mean(), stored["mse"])
                self.assertAlmostEqual(
                    rows["pearson_delta"].mean(), stored["pearson_delta"]
                )

    def test_per_perturbation_names_match_test_ids(self):
        table = per_perturbation_table(self.results)
        fold = self.results["knn"]["folds"][2]
        rows = table[(table.model == "knn") & (table.fold == fold["fold"])]
        self.assertEqual(list(rows.perturbation), fold["test_ids"])

    # Boxplots per perturbation and per fold
    # ======================================

    def test_plots_save_with_one_panel_per_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            for plot, name in [
                (plot_per_perturbation_boxplots, "pert.png"),
                (plot_per_fold_boxplots, "fold.png"),
            ]:
                out = Path(tmp) / name
                _, axes = plot(self.results, save_path=out)
                self.assertTrue(out.exists())
                self.assertEqual([a.get_title() for a in axes], ["MSE", "Pearson Delta"])
                labels = [t.get_text() for t in axes[0].get_xticklabels()]
                self.assertEqual(labels, ["ridge", "knn"])

    def test_dot_counts(self):
        _, axes = plot_per_fold_boxplots(self.results)
        self.assertEqual(len(axes[0].collections[0].get_offsets()), N_FOLDS)

        _, axes = plot_per_perturbation_boxplots(self.results)
        self.assertEqual(len(axes[0].collections[0].get_offsets()), N_PERTS)

    def test_undefined_pearson_delta_does_not_crash(self):
        # A model that predicts the control profile has no predicted change,
        # so its pearson_delta is undefined (NaN) for every perturbation.
        experiment = self.results["ridge"]
        ctrl = np.asarray(experiment["data"]["control"])
        flat = {
            **experiment,
            "folds": [
                {
                    **fold,
                    "predictions": {
                        "test": np.repeat(ctrl, len(fold["test_indices"]), axis=0)
                    },
                }
                for fold in experiment["folds"]
            ],
        }
        with self.assertWarns(UserWarning):
            _, axes = plot_per_perturbation_boxplots({"no_change": flat, **self.results})
        self.assertIn("undefined", [t.get_text() for t in axes[1].texts])


class TestEvaluatePerPerturbation(unittest.TestCase):
    def test_mean_of_per_perturbation_values_equals_evaluate(self):
        X, y, ctrl, _ = synthetic_data()
        y_pred = y + np.random.default_rng(1).normal(scale=0.2, size=y.shape)
        ev = Evaluate(ctrl, metrics=METRICS)

        per_pert = ev.evaluate_per_perturbation(y, y_pred)
        averaged = ev.evaluate(y, y_pred)

        for metric in METRICS:
            self.assertEqual(per_pert[metric].shape, (N_PERTS,))
            self.assertAlmostEqual(per_pert[metric].mean(), averaged[metric])


if __name__ == "__main__":
    unittest.main()
