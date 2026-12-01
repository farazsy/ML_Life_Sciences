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


# Tests: metrics
# ==============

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


# Tests: boxplots
# ===============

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


# Tests: results table and baselines
# ==================================

class TestTidyResultsAndBaselines(unittest.TestCase):
    """Results table, per-fold summary, baselines and NaN-safe plotting."""

    def setUp(self):
        rng = np.random.default_rng(3)
        self.ctrl = rng.normal(size=20)
        self.y = self.ctrl + rng.normal(scale=0.5, size=(15, 20))
        self.names = [f"GENE{i}" for i in range(15)]
        self.folds = np.repeat([0, 1, 2], 5)
        self.ev = Evaluate(self.ctrl, metrics=["mse", "pearson_delta"])

    def tearDown(self):
        plt.close("all")

    def _table(self, models):
        parts = []
        for name, model in models.items():
            for k in range(3):
                test = self.folds == k
                model.fit(self.y[~test], self.y[~test])
                pred = model.predict(self.y[test])
                parts.append(
                    self.ev.evaluate_table(
                        self.y[test],
                        pred,
                        perturbations=np.array(self.names)[test],
                        model=name,
                        fold=k,
                    )
                )
        return pd.concat(parts, ignore_index=True)

    def test_evaluate_table_columns_and_values(self):
        table = self.ev.evaluate_table(
            self.y, self.y + 0.1, perturbations=self.names, model="m", fold=0
        )
        self.assertEqual(
            list(table.columns),
            ["model", "fold", "perturbation", "mse", "pearson_delta"],
        )
        self.assertEqual(len(table), 15)
        np.testing.assert_allclose(table["mse"], 0.01)
        np.testing.assert_allclose(table["pearson_delta"], 1.0)

    def test_evaluate_table_rejects_wrong_name_count(self):
        with self.assertRaises(ValueError):
            self.ev.evaluate_table(self.y, self.y, perturbations=["a", "b"])

    def test_summarize_per_fold_matches_evaluate(self):
        from src.evaluation.baselines import MeanBaseline
        from src.evaluation.evaluate import summarize_per_fold

        table = self._table({"mean": MeanBaseline()})
        summary = summarize_per_fold(table)
        self.assertEqual(len(summary), 3)
        self.assertTrue((summary["n_perturbations"] == 5).all())
        fold0 = table[table["fold"] == 0]
        expected = self.ev.evaluate(
            self.y[self.folds == 0],
            np.tile(self.y[self.folds != 0].mean(axis=0), (5, 1)),
        )
        self.assertAlmostEqual(summary.loc[0, "mse"], expected["mse"])
        self.assertAlmostEqual(summary.loc[0, "mse"], fold0["mse"].mean())

    def test_no_change_baseline_predicts_control(self):
        from src.evaluation.baselines import NoChangeBaseline

        pred = NoChangeBaseline(self.ctrl).fit(None, self.y).predict(self.y[:4])
        self.assertEqual(pred.shape, (4, 20))
        np.testing.assert_allclose(pred, np.tile(self.ctrl, (4, 1)))

    def test_no_change_pearson_delta_is_undefined(self):
        from src.evaluation.baselines import NoChangeBaseline

        table = self._table({"no_change": NoChangeBaseline(self.ctrl)})
        self.assertTrue(table["pearson_delta"].isna().all())
        self.assertTrue(np.isfinite(table["mse"]).all())

    def test_plots_handle_undefined_metric_without_crashing(self):
        from src.evaluation.baselines import MeanBaseline, NoChangeBaseline

        table = self._table(
            {"mean": MeanBaseline(), "no_change": NoChangeBaseline(self.ctrl)}
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            for plot, name in [
                (plot_per_perturbation_boxplots, "pert.png"),
                (plot_per_fold_boxplots, "fold.png"),
            ]:
                out = Path(tmpdir) / name
                with self.assertWarns(UserWarning):
                    _, axes = plot(table, save_path=out)
                self.assertTrue(out.exists())
                texts = [t.get_text() for t in axes[1].texts]
                self.assertIn("undefined", texts)

    def test_per_fold_plot_from_tidy_table_has_one_point_per_fold(self):
        from src.evaluation.baselines import MeanBaseline

        table = self._table({"mean": MeanBaseline()})
        _, axes = plot_per_fold_boxplots(table)
        offsets = axes[0].collections[0].get_offsets()
        self.assertEqual(len(offsets), 3)

    def test_evaluate_ridge_wrapper_keeps_keys(self):
        from src.evaluation.evaluate_ridge import evaluate_ridge

        out = evaluate_ridge(self.y, self.y + 0.1, self.ctrl)
        self.assertEqual(set(out), {"rmse", "mae", "pers", "pers_delta"})
        self.assertAlmostEqual(out["rmse"], 0.1)
        self.assertAlmostEqual(out["pers_delta"], 1.0)


if __name__ == "__main__":
    unittest.main()
