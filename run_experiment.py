"""
Compare regressors on GenePT embeddings -> Adamson perturbation profiles.
And then perform model comparison, 5-fold CV over perturbations x 3 seeds.

Outputs:
    summary.csv        mean/std of test metrics over folds x seeds, per model
    fold_metrics.csv   train/test metrics per model, seed, fold (with selected params)
    pert_metrics.csv   test metrics per perturbation
    predictions.npz    out-of-fold predictions per model/seed, plus Y, ctrl, perts, genes, de_idx
    histories.json     selected params, inner-CV scores, loss curves (neural models)
    config.json        the command line and model configs used
    boxplot_per_fold.png          test MSE / Pearson delta, one point per (fold, seed)
    boxplot_per_perturbation.png  test MSE / Pearson delta, one point per perturbation (mean over seeds)
"""

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_preparation.data_preparation import as_plain_arrays
from src.evaluation.visualize import plot_per_fold_boxplots, plot_per_perturbation_boxplots
from src.orchestration.orch import Orch, run_experiment
from src.training.model_factory import ModelFactory

ROOT = Path(__file__).resolve().parent
EMB_DIR = ROOT / "data" / "embeddings" / "GenePT_emebdding_v2"
EMBEDDINGS = {
    "ada": EMB_DIR / "GenePT_gene_embedding_ada_text.pickle",
    "model3": EMB_DIR / "GenePT_gene_protein_embedding_model_3_text.pickle",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embedding", default="ada", help=f"one of {list(EMBEDDINGS)} or a .pickle path")
    p.add_argument("--target", default=str(ROOT / "AdamsonWeissman2016_GSM2406681_10X010.h5ad"))
    p.add_argument("--models", nargs="+", default=["no_change", "mean_baseline", "ridge", "mlp", "transformer"],
                   choices=sorted(ModelFactory.models))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--rebuild-data", action="store_true", help="rerun single-cell preprocessing from raw h5ad")
    p.add_argument("--model-config", default=str(ROOT / "src" / "training" / "config" / "models.json"))
    p.add_argument("--target-config", default=str(ROOT / "src" / "data_preparation" / "config" / "target_prepare_config.json"))
    p.add_argument("--no-grid", action="store_true", help="skip inner-CV search; use first grid value")
    p.add_argument("--device", default=None, help="torch device for mlp/transformer (cpu, cuda, mps)")
    p.add_argument("--out", default=str(ROOT / "results"))
    return p.parse_args(argv)


def first_grid_values(model_configs):
    out = {}
    for name, cfg in model_configs.items():
        if name.startswith("_"):
            continue
        grid = cfg.get("grid") or {}
        out[name] = {"params": {**cfg.get("params", {}), **{k: v[0] for k, v in grid.items()}}, "grid": {}}
    return out


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def save_boxplots(results, out, n_folds, seeds, metrics=("mse", "pearson_delta"), name="adamson"):
    """Per-fold and per-perturbation boxplots of the test metrics (src/evaluation/visualize.py)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = list(metrics)
    cv = f"{n_folds}-fold CV" + (f" x {len(seeds)} seeds" if len(seeds) > 1 else "")

    # one point per (fold, seed): the fold's test metrics
    per_fold = results["folds"].query("split == 'test'")[["model", "seed", "fold", *metrics]]
    # one point per perturbation: its out-of-fold test metric, averaged over seeds
    per_pert = results["perts"].groupby(["model", "pert"], sort=False)[metrics].mean().reset_index()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # no_change pearson_delta is undefined by design
        plot_per_fold_boxplots(
            per_fold, metrics=metrics, title=f"{name}: per-fold metrics ({cv})",
            save_path=out / "boxplot_per_fold.png",
        )
        plot_per_perturbation_boxplots(
            per_pert, metrics=metrics, title=f"{name}: per-perturbation metrics ({cv})",
            save_path=out / "boxplot_per_perturbation.png",
        )
    plt.close("all")


def main(argv=None):
    args = parse_args(argv)
    emb_path = Path(EMBEDDINGS.get(args.embedding, args.embedding))
    emb_name = args.embedding if args.embedding in EMBEDDINGS else emb_path.stem

    model_configs = json.loads(Path(args.model_config).read_text())
    if args.no_grid:
        model_configs = first_grid_values(model_configs)
    target_config = json.loads(Path(args.target_config).read_text())

    orch = Orch(train_data_path=emb_path, target_data_path=args.target, target_config=target_config)
    dataset = orch.load_dataset(rebuild=args.rebuild_data)
    print(f"Dataset: X {dataset['X'].shape}, Y {dataset['Y'].shape}, {len(dataset['perts'])} perturbations")

    results = run_experiment(
        dataset, model_configs, args.models, seeds=args.seeds, n_splits=args.folds, device=args.device
    )

    out = Path(args.out) / f"{datetime.now():%Y%m%d_%H%M%S}_{emb_name}"
    out.mkdir(parents=True, exist_ok=True)
    results["summary"].to_csv(out / "summary.csv")
    results["folds"].to_csv(out / "fold_metrics.csv", index=False)
    results["perts"].to_csv(out / "pert_metrics.csv", index=False)
    np.savez_compressed(
        out / "predictions.npz",
        **as_plain_arrays({
            **results["predictions"],
            "Y": dataset["Y"], "ctrl": dataset["ctrl"], "perts": dataset["perts"],
            "genes": dataset["genes"], "de_idx": dataset["de_idx"],
        }),
    )
    (out / "histories.json").write_text(json.dumps(to_jsonable(results["histories"]), indent=1))
    (out / "config.json").write_text(json.dumps(
        {"argv": sys.argv, "args": vars(args), "models": {m: model_configs.get(m) for m in args.models},
         "target_config": target_config}, indent=2, default=str))
    save_boxplots(results, out, args.folds, args.seeds, name=target_config.get("dataset", "adamson"))

    cols = [c for c in ["mse", "pearson_delta", "mse_de", "pearson_delta_de"] if f"{c}_mean" in results["summary"]]
    table = pd.DataFrame({
        c: results["summary"][f"{c}_mean"].map("{:.4f}".format) + " ± " + results["summary"][f"{c}_std"].map("{:.4f}".format)
        for c in cols
    })
    print(f"\n=== Test metrics ({args.folds}-fold CV x seeds {args.seeds}, embedding={emb_name}) ===")
    print(table.to_string())
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()
