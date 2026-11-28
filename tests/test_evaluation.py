"""Tests for evaluation metrics and boxplot visualizations."""

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.evaluate import Evaluate
from src.evaluation.visualize import (
    plot_per_fold_boxplots,
    plot_per_perturbation_boxplots,
)


class TestEvaluatePerPerturbation(unittest.TestCase):
    def setUp(self):
        self.ctrl = np.array([1.0, 2.0, 3.0, 4.0])
        self.y_true = np.array(
            [
                [1.5, 2.5, 2.0, 5.0],
                [2.0, 1.0, 4.0, 4.5],
                [0.5, 3.0, 3.5, 3.0],
            ]
        )
        self.y_pred = np.array(
            [
                [1.4, 2.6, 2.1, 4.9],
                [1.8, 1.2, 3.9, 4.4],
                [0.6, 2.8, 3.6, 3.1],
            ]
        )

    def test_per_perturbation_matches_aggregate_mean(self):
        ev = Evaluate(self.ctrl, metrics=["mse", "pearson_delta"])
        per_pert = ev.evaluate_per_perturbation(self.y_true, self.y_pred)
        agg = ev.evaluate(self.y_true, self.y_pred)

        self.assertEqual(set(per_pert.keys()), {"mse", "pearson_delta"})
        self.assertEqual(per_pert["mse"].shape, (3,))
        self.assertEqual(per_pert["pearson_delta"].shape, (3,))
        self.assertAlmostEqual(float(np.mean(per_pert["mse"])), agg["mse"], places=10)
        self.assertAlmostEqual(
            float(np.mean(per_pert["pearson_delta"])), agg["pearson_delta"], places=10
        )

    def test_accepts_2d_single_row_control_mean(self):
        ev = Evaluate(self.ctrl.reshape(1, -1))
        report = ev.report(self.y_true, self.y_pred, self.y_true, self.y_pred)
        self.assertIn("train", report)
        self.assertIn("test", report)

    def test_rejects_mismatched_control_mean_shape(self):
        ev = Evaluate(np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            ev.evaluate(self.y_true, self.y_pred)

    def test_handles_nan_in_pearson_gracefully(self):
        y_pred_const = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [1.8, 1.2, 3.9, 4.4],
                [0.6, 2.8, 3.6, 3.1],
            ]
        )
        ev = Evaluate(self.ctrl, metrics=["pearson"])
        per_pert = ev.evaluate_per_perturbation(self.y_true, y_pred_const)
        self.assertTrue(np.isnan(per_pert["pearson"][0]))
        agg = ev.evaluate(self.y_true, y_pred_const)
        self.assertAlmostEqual(agg["pearson"], float(np.nanmean(per_pert["pearson"])))


class TestVisualizeBoxplots(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        ctrl = rng.normal(size=10)
        y_true = rng.normal(size=(12, 10))
        ev = Evaluate(ctrl, metrics=["mse", "pearson_delta"])

        self.per_pert_results = {
            "ridge": ev.evaluate_per_perturbation(
                y_true, y_true + rng.normal(scale=0.2, size=y_true.shape)
            ),
            "knn": ev.evaluate_per_perturbation(
                y_true, y_true + rng.normal(scale=0.4, size=y_true.shape)
            ),
            "pca_ridge": ev.evaluate_per_perturbation(
                y_true, y_true + rng.normal(scale=0.3, size=y_true.shape)
            ),
        }

        self.per_fold_list_results = {
            "ridge": [
                {"mse": 0.04, "pearson_delta": 0.61},
                {"mse": 0.05, "pearson_delta": 0.58},
                {"mse": 0.03, "pearson_delta": 0.64},
            ],
            "knn": [
                {"mse": 0.07, "pearson_delta": 0.45},
                {"mse": 0.06, "pearson_delta": 0.50},
                {"mse": 0.08, "pearson_delta": 0.42},
            ],
        }

    def tearDown(self):
        plt.close("all")

    def test_plot_per_perturbation_boxplots_from_dict_and_saves(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "per_pert.png"
            fig, axes = plot_per_perturbation_boxplots(
                self.per_pert_results,
                save_path=out_file,
            )
            self.assertEqual(len(axes), 2)
            self.assertTrue(out_file.exists())
            self.assertGreater(out_file.stat().st_size, 0)
            self.assertEqual(axes[0].get_title(), "MSE")
            self.assertEqual(axes[1].get_title(), "Pearson Delta")
            self.assertIsNotNone(fig)

    def test_plot_per_perturbation_boxplots_from_dataframe(self):
        df = pd.DataFrame(
            {
                "model": ["ridge", "ridge", "mlp", "mlp"],
                "mse": [0.05, 0.06, 0.04, 0.05],
                "pearson_delta": [0.55, 0.60, 0.62, 0.58],
            }
        )
        fig, axes = plot_per_perturbation_boxplots(df, show_points=False)
        self.assertEqual(len(axes), 2)
        self.assertIsNotNone(fig)

    def test_plot_per_fold_boxplots_from_fold_dicts_and_metric_lists(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_a = Path(tmpdir) / "per_fold_a.png"
            out_b = Path(tmpdir) / "per_fold_b.png"

            _, axes_a = plot_per_fold_boxplots(
                self.per_fold_list_results, save_path=out_a
            )
            _, axes_b = plot_per_fold_boxplots(
                {
                    "ridge": {"mse": [0.04, 0.05], "pearson_delta": [0.61, 0.58]},
                    "mlp": {"mse": [0.03, 0.04], "pearson_delta": [0.65, 0.63]},
                },
                save_path=out_b,
            )
            self.assertEqual(len(axes_a), 2)
            self.assertEqual(len(axes_b), 2)
            self.assertTrue(out_a.exists())
            self.assertTrue(out_b.exists())


if __name__ == "__main__":
    unittest.main()
