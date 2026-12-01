"""
End-to-end evaluation run on the Adamson dataset.

5-fold cross-validation over perturbations; for every fold and model it
computes MSE and Pearson delta per perturbation and saves:

    results/evaluation/<dataset>/per_perturbation.csv   one row per (model, fold, perturbation)
    results/evaluation/<dataset>/per_fold.csv           one row per (model, fold)
    results/evaluation/<dataset>/summary.csv            one row per model
    results/evaluation/<dataset>/boxplot_per_perturbation.png
    results/evaluation/<dataset>/boxplot_per_fold.png

Usage:
    python run_evaluation.py
    python run_evaluation.py --n-hvg 0          # use all genes instead of 5000 HVGs

Preprocessing uses the team's BuildTarget steps (label cleanup, MAD + QC
filtering, normalize, log1p). Mean profiles are computed with the sparse
``group_means`` helper because BuildTarget.mean_expressions densifies the
whole matrix (~65k cells x 33k genes), which does not fit in memory.
Model hyperparameters are fixed here (no tuning); tuning on a validation
split belongs to the training/validation stage.
"""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor

from src.data_preparation.build_target import BuildTarget
from src.data_preparation.build_target_1 import group_means
from src.evaluation.baselines import MeanBaseline, NoChangeBaseline
from src.evaluation.evaluate import Evaluate, summarize_per_fold
from src.evaluation.visualize import (
    plot_per_fold_boxplots,
    plot_per_perturbation_boxplots,
)

# Settings
# ========

METRICS = ["mse", "pearson_delta"]


# Step 1: Preprocess data
# =======================

def build_targets(h5ad_path, n_hvg):
    """Return (mean expression per perturbation, control mean) as DataFrame/Series."""
    adata = sc.read_h5ad(h5ad_path)
    adata.X = adata.X.tocsr()

    bt = BuildTarget().set_data(adata)
    bt.filter_cells().format_control().add_pert_column()
    bt.mad_filter(max_mad=5).quality_control(min_cells=5, min_counts=200)
    bt.normalize(mode="target", target_sum=1e6).log_transform()
    adata = bt.data

    # Keep the most variable genes (chosen on control cells only)
    if n_hvg:
        # Pick genes on control cells only, so the gene set does not depend
        # on which perturbations land in the train or test folds.
        ctrl_cells = adata[adata.obs["pert"] == "ctrl"].copy()
        sc.pp.highly_variable_genes(ctrl_cells, n_top_genes=n_hvg, flavor="seurat")
        adata = adata[:, ctrl_cells.var["highly_variable"].values].copy()
        print(f"Kept {adata.n_vars} highly variable genes")

    # Average all cells of each perturbation (memory-friendly)
    means = group_means(adata.X, adata.obs["pert"], adata.var_names)
    ctrl = means.loc["ctrl"]
    return means.drop(index="ctrl"), ctrl


# Step 2: Load gene embeddings
# ============================

def load_embeddings(path, genes):
    with open(path, "rb") as fh:
        emb = pickle.load(fh)
    kept = [g for g in genes if g in emb]
    dropped = sorted(set(genes) - set(kept))
    if dropped:
        print(f"No embedding for {len(dropped)} perturbation(s), dropped: {dropped}")
    X = np.stack([np.asarray(emb[g], dtype=float) for g in kept])
    X /= np.linalg.norm(X, axis=1, keepdims=True)  # unit norm, as in GenePert
    return X, kept


# Step 3: Models
# ==============

def make_models(ctrl):
    return {
        "no_change": lambda: NoChangeBaseline(ctrl),
        "mean": MeanBaseline,
        "knn_5": lambda: KNeighborsRegressor(n_neighbors=5),
        "ridge": lambda: Ridge(alpha=1.0),
    }


# Main
# ====

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", default="data/AdamsonWeissman2016_GSM2406681_10X010.h5ad"
    )
    parser.add_argument(
        "--embeddings", default="data/embeddings/GenePT_gene_embedding_ada_text.pickle"
    )
    parser.add_argument("--name", default="adamson")
    parser.add_argument("--n-hvg", type=int, default=5000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Output folder
    out_dir = Path("results/evaluation") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build X and Y
    means, ctrl = build_targets(args.data, args.n_hvg)
    X, perts = load_embeddings(args.embeddings, list(means.index))
    Y = means.loc[perts].to_numpy()
    perts = np.array(perts)
    print(f"Dataset: {len(perts)} perturbations x {Y.shape[1]} genes")


    # Step 4: 5-fold cross-validation
    # ===============================
    evaluator = Evaluate(ctrl.to_numpy(), metrics=METRICS)
    models = make_models(ctrl.to_numpy())
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    tables = []
    for fold, (train_idx, test_idx) in enumerate(kf.split(perts)):
        for name, make in models.items():
            model = make().fit(X[train_idx], Y[train_idx])
            pred = model.predict(X[test_idx])
            tables.append(
                evaluator.evaluate_table(
                    Y[test_idx], pred, perturbations=perts[test_idx], model=name, fold=fold
                )
            )

    # Step 5: Results tables
    # ======================
    per_pert = pd.concat(tables, ignore_index=True)
    per_fold = summarize_per_fold(per_pert, metrics=METRICS)
    summary = per_pert.groupby("model", sort=False)[METRICS].agg(["mean", "median"])

    # Save tables as CSV
    per_pert.to_csv(out_dir / "per_perturbation.csv", index=False)
    per_fold.to_csv(out_dir / "per_fold.csv", index=False)
    summary.to_csv(out_dir / "summary.csv")


    # Step 6: Boxplots
    # ================
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # no_change pearson_delta is undefined by design
        # Boxplot per perturbation
        plot_per_perturbation_boxplots(
            per_pert,
            metrics=METRICS,
            title=f"{args.name}: per-perturbation metrics ({args.folds}-fold CV)",
            save_path=out_dir / "boxplot_per_perturbation.png",
        )
        # Boxplot per fold
        plot_per_fold_boxplots(
            per_pert,
            metrics=METRICS,
            title=f"{args.name}: per-fold metrics ({args.folds}-fold CV)",
            save_path=out_dir / "boxplot_per_fold.png",
        )


    # Print results to the terminal
    pd.set_option("display.float_format", "{:.4f}".format)
    print("\nPer-fold results:\n", per_fold.to_string(index=False))
    print("\nOverall (over all test perturbations):\n", summary)
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
