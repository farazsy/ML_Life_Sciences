import numpy as np
import pandas as pd


def align_data(embeddings, targets, aliases=None, normalize=True):
    """
    align pretrained gene embeddings with expression targets.

    embeddings : dict
        gene symbol -> embedding vector
    targets : pd.DataFrame
        perturbations (index = perturbed gene symbol) x readout genes
    aliases : dict, optional
        old symbol -> current symbol. Used in reverse when an embedding is only
        stored under the old symbol (e.g. GenePT has 'AARS', targets use 'AARS1').
    normalize : bool
        L2-normalise each embedding (GenePert does this before ridge).

    Returns:
    X : np.ndarray
        embeddings
    Y : np.ndarray
        targets
    genes : list
        gene symbols in matching row order
    """
    if not targets.index.is_unique:
        raise ValueError("target gene names must be unique")

    reverse = {new: old for old, new in (aliases or {}).items()}

    def lookup(gene):
        if gene in embeddings:
            return gene
        old = reverse.get(gene)
        if old is not None and old in embeddings:
            return old
        return None

    keys = {gene: lookup(gene) for gene in targets.index}
    genes = [gene for gene, key in keys.items() if key is not None]

    if not genes:
        raise ValueError("no matching genes found")

    missing = targets.index.difference(genes).tolist()
    via_alias = sorted(gene for gene in genes if keys[gene] != gene)

    X = np.stack([np.asarray(embeddings[keys[gene]], dtype=np.float32) for gene in genes])
    if normalize:
        X = X / np.linalg.norm(X, axis=1, keepdims=True)

    Y = targets.loc[genes].to_numpy(dtype=np.float32)

    print(f"Matched genes: {len(genes)}")
    if via_alias:
        print(f"Matched via old symbol: {via_alias}")
    print(f"Missing embeddings: {len(missing)} {missing}")
    print(f"X shape: {X.shape}")
    print(f"Y shape: {Y.shape}")

    return X, Y, genes
