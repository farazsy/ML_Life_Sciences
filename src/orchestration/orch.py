"""
TBD
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_ingestion.load_target import LoadTarget
from src.data_ingestion.load_train import LoadTrain
from src.data_preparation.data_preparation import (
    DataPreparation,
    attach_embeddings,
    load_dataset,
    save_dataset,
)
from src.evaluation.evaluate import Evaluate
from src.training.trainer import Trainer

TORCH_MODELS = {"mlp", "transformer"}


class Orch:
    def __init__(
        self,
        train_data_path,
        target_data_path,
        model="ridge",
        params=None,
        param_grid=None,
        target_config=None,
        train_config=None,
        target_cache="data/processed/targets_adamson.npz",
    ):
        self.train_data_path = train_data_path
        self.target_data_path = target_data_path
        self.model = model
        self.params = params or {}
        self.param_grid = param_grid

        self.preparation = DataPreparation(train_config=train_config, target_config=target_config)
        self.target_cache = Path(target_cache) if target_cache else None

        self.dataset = None
        self.folds = None
        self.report = None

    def load_dataset(self, rebuild=False):
        """
        Build X/Y. The single-cell preprocessing (~2 min) is cached as a target bundle,
        so switching embeddings or models doesn't rerun it. rebuild=True forces the full
        ingestion -> preparation path from the raw h5ad.
        """
        embeddings = LoadTrain().load_data(self.train_data_path, mode="embd").data

        if rebuild or self.target_cache is None or not self.target_cache.exists():
            raw = LoadTarget().load_data(self.target_data_path).data
            self.dataset = self.preparation.build_dataset(embeddings, raw)
            if self.target_cache is not None:
                save_dataset(self.preparation.target_bundle(), self.target_cache)
        else:
            print(f"Using cached targets: {self.target_cache}")
            bundle = load_dataset(self.target_cache)
            self.dataset = attach_embeddings(
                bundle, embeddings, normalize=self.preparation.train_config.get("normalize", True)
            )
        return self.dataset

    def run(self, n_splits=5, seed=0, rebuild=False):
        if self.dataset is None:
            self.load_dataset(rebuild=rebuild)

        params = dict(self.params)
        if self.model in TORCH_MODELS:
            params.setdefault("seed", seed)

        fold_metrics, per_pert, preds, folds = cross_validate_model(
            self.dataset, self.model, params, self.param_grid, n_splits=n_splits, seed=seed
        )
        self.folds = folds
        test = fold_metrics[fold_metrics["split"] == "test"].drop(columns=["fold", "split"])
        self.report = {
            "train": fold_metrics[fold_metrics["split"] == "train"].mean(numeric_only=True).to_dict(),
            "test": test.mean(numeric_only=True).to_dict(),
        }
        print(self.report)
        return self.report


def cross_validate_model(dataset, model_name, params, param_grid, n_splits=5, seed=0):
    """
    K-fold CV of one model on one seed.

    Returns (fold_metrics DataFrame, per-perturbation test metrics DataFrame,
    out-of-fold test predictions (n_perts x n_genes), list of fold dicts).
    """
    X, Y, ctrl, de_idx = dataset["X"], dataset["Y"], dataset["ctrl"], dataset["de_idx"]
    evaluator = Evaluate(ctrl)
    trainer = Trainer(model_name, params, ctrl=ctrl)

    rows, pert_rows, folds = [], [], []
    oof = np.zeros_like(Y)

    for fold in trainer.cross_validate(X, Y, n_splits=n_splits, seed=seed, param_grid=param_grid):
        tr, te = fold["train_idx"], fold["test_idx"]
        oof[te] = fold["y_pred_test"]
        report = evaluator.report(
            Y[tr], fold["y_pred_train"], Y[te], fold["y_pred_test"], de_idx[tr], de_idx[te]
        )
        for split, metrics in report.items():
            rows.append({"fold": fold["fold"], "split": split, **metrics, "params": str(fold["params"])})

        for i, m in zip(te, evaluator.per_row(Y[te], fold["y_pred_test"], de_idx[te])):
            pert_rows.append({"pert": dataset["perts"][i], "fold": fold["fold"], **m})

        model = fold["model"]
        folds.append(
            {
                "fold": fold["fold"],
                "params": fold["params"],
                "inner_scores": fold["inner_scores"],
                "loss_history": getattr(model, "loss_history", None),
                "val_history": getattr(model, "val_history", None),
                "best_epoch": getattr(model, "best_epoch", None),
            }
        )
        print(
            f"  [{model_name} seed={seed} fold={fold['fold']}] params={fold['params']} "
            f"test mse={report['test']['mse']:.5f} pearson_delta={report['test']['pearson_delta']:.3f}"
        )

    return pd.DataFrame(rows), pd.DataFrame(pert_rows), oof, folds


def run_experiment(dataset, model_configs, models, seeds=(0,), n_splits=5, device=None):
    """
    Run every model in ``models`` for every seed with the same outer folds per seed.

    model_configs: {name: {"params": {...}, "grid": {...}}} (src/training/config/models.json)
    Returns dict with DataFrames 'folds', 'perts', 'summary', plus 'predictions' and 'histories'.
    """
    all_folds, all_perts, predictions, histories = [], [], {}, {}

    for name in models:
        cfg = model_configs.get(name, {"params": {}, "grid": {}})
        for seed in seeds:
            params = dict(cfg.get("params", {}))
            if name in TORCH_MODELS:
                params["seed"] = seed
                if device:
                    params["device"] = device
            fm, pm, oof, folds = cross_validate_model(
                dataset, name, params, cfg.get("grid"), n_splits=n_splits, seed=seed
            )
            all_folds.append(fm.assign(model=name, seed=seed))
            all_perts.append(pm.assign(model=name, seed=seed))
            predictions[f"{name}__seed{seed}"] = oof
            histories[f"{name}__seed{seed}"] = folds

    folds_df = pd.concat(all_folds, ignore_index=True)
    perts_df = pd.concat(all_perts, ignore_index=True)
    return {
        "folds": folds_df,
        "perts": perts_df,
        "summary": summarize(folds_df),
        "predictions": predictions,
        "histories": histories,
    }


def summarize(folds_df, split="test"):
    """Mean and std over folds x seeds of each test metric, one row per model."""
    df = folds_df[folds_df["split"] == split]
    metrics = [c for c in df.columns if c not in ("fold", "split", "params", "model", "seed")]
    agg = df.groupby("model", sort=False)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
    return agg
