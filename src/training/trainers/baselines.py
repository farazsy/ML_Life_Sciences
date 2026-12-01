"""
Baseline models.

The Trainer fits every model on the *delta* target (Y - control mean) and adds the
control mean back, so in delta space:
    NoChange      predicts 0        -> control expression (negative control)
    MeanResponse  predicts mean of training deltas -> naive "average perturbation"
"""

import numpy as np

from src.training.trainers.base_model import BaseModel


class NoChange(BaseModel):
    def fit(self, X, y):
        self.n_outputs_ = np.asarray(y).shape[1]
        return self

    def predict(self, X):
        return np.zeros((len(X), self.n_outputs_), dtype=np.float32)


class MeanResponse(BaseModel):
    def __init__(self, strategy="mean"):
        if strategy not in ("mean", "median"):
            raise ValueError("strategy must be 'mean' or 'median'")
        self.strategy = strategy

    def fit(self, X, y):
        y = np.asarray(y)
        self.value_ = y.mean(axis=0) if self.strategy == "mean" else np.median(y, axis=0)
        return self

    def predict(self, X):
        return np.tile(self.value_, (len(X), 1))
