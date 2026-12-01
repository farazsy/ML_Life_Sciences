"""
Turn ingested data (embeddings dict + raw single-cell AnnData) into the ML dataset:

    X        (n_perts, emb_dim)   L2-normalised gene embeddings of the perturbed genes
    Y        (n_perts, n_genes)   mean log1p expression per perturbation
    ctrl     (n_genes,)           mean log1p expression of control cells
    de_idx   (n_perts, n_de)      column indices of each perturbation's top DE genes
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

from src.data_preparation import adamson
from src.data_preparation.align_data import align_data
from src.data_preparation.build_train import BuildTrain

PIPELINES = {"adamson": adamson.run_pipeline}


class DataPreparation:
    def __init__(
        self, train_mode="load", train_model=None, train_config=None, target_config=None
    ):
        self.train_build = BuildTrain(mode=train_mode, model=train_model)

        self.train_config = dict(train_config or {})
        self.target_config = dict(target_config or {})

        self.train_data = None
        self.target_build = None
        self.target_data = None  # AnnData: perturbations x genes
        self.guide_qc = None
        self.de_genes = None  # {perturbation: [top DE genes]}
        self.dataset = None

    def prepare_train(self, data):
        self.train_build.build(data)
        self.train_data = self.train_build.embeddings
        return self.train_data

    def prepare_target(self, data):
        config = dict(self.target_config)
        dataset = config.pop("dataset", "adamson")
        n_de = config.pop("n_de_genes", 20)

        if dataset not in PIPELINES:
            raise ValueError(f"No target pipeline for dataset '{dataset}'")

        self.target_build, self.guide_qc = PIPELINES[dataset](data, **config)
        self.target_data = self.target_build.targets
        self.de_genes = top_de_genes(self.target_build.adata, n=n_de)
        return self.target_data

    def target_bundle(self):
        """Everything embedding-independent, as arrays (cacheable with save_dataset)."""
        targets = self.target_data
        var_index = pd.Index(targets.var_names)
        de_idx = np.stack(
            [var_index.get_indexer(self.de_genes[c]) for c in targets.obs["condition"]]
        )
        return {
            "Y": targets.X.astype(np.float32),
            "ctrl": targets.var["ctrl_mean"].to_numpy(dtype=np.float32),
            "perts": np.array(targets.obs_names, dtype=str),
            "genes": np.array(targets.var_names, dtype=str),
            "de_idx": de_idx,
            "n_cells": targets.obs["n_cells"].to_numpy(),
        }

    def build_dataset(self, train_data, target_data):
        """Raw embeddings dict + raw AnnData -> dataset dict (see module docstring)."""
        self.prepare_train(train_data)
        self.prepare_target(target_data)
        self.dataset = attach_embeddings(
            self.target_bundle(), self.train_data, normalize=self.train_config.get("normalize", True)
        )
        return self.dataset


def attach_embeddings(bundle, embeddings, normalize=True):
    """Align a cached target bundle with an embeddings dict; drops perturbations without one."""
    Y_df = pd.DataFrame(bundle["Y"], index=bundle["perts"], columns=bundle["genes"])
    X, Y, perts = align_data(embeddings, Y_df, aliases=adamson.GENE_ALIASES, normalize=normalize)

    rows = pd.Index(bundle["perts"]).get_indexer(perts)
    dataset = dict(bundle)
    dataset.update(
        X=X, Y=Y, perts=np.array(perts, dtype=str), de_idx=bundle["de_idx"][rows], n_cells=bundle["n_cells"][rows]
    )
    return dataset


def top_de_genes(adata, n=20, column="condition", ctrl_label="ctrl", method="wilcoxon"):
    """Top-n DE genes (by |score|) of each perturbation vs control, on log1p X."""
    sc.tl.rank_genes_groups(
        adata, column, reference=ctrl_label, method=method, rankby_abs=True,
        n_genes=n, key_added="de",
    )
    names = adata.uns.pop("de")["names"]
    return {group: list(names[group]) for group in names.dtype.names}


def save_dataset(dataset, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **as_plain_arrays(dataset))
    print(f"Saved dataset to {path}")


def as_plain_arrays(arrays):
    """Object arrays (e.g. gene names from pandas) -> unicode, so they load without pickle."""
    return {
        key: np.asarray(value).astype(str) if np.asarray(value).dtype == object else value
        for key, value in arrays.items()
    }


def load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
