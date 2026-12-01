"""
Reference baselines required by the course (fit/predict like scikit-learn).

- NoChangeBaseline (negative control): predicts that a perturbation changes
  nothing, i.e. every prediction equals the control mean expression.
- MeanBaseline (naive baseline): predicts the average response of all training
  perturbations, ignoring which gene was perturbed.

A real model is only useful if it beats both.
"""

import numpy as np


# No-change baseline
# ==================

class NoChangeBaseline:
    def __init__(self, control_mean):
        self.control_mean = np.asarray(control_mean, dtype=float).ravel()

    def fit(self, X, y):
        y = np.asarray(y)
        if y.shape[1] != self.control_mean.shape[0]:
            raise ValueError(
                f"control_mean has {self.control_mean.shape[0]} genes, "
                f"targets have {y.shape[1]}."
            )
        return self

    def predict(self, X):
        return np.tile(self.control_mean, (len(X), 1))


# Mean baseline
# =============

class MeanBaseline:
    def __init__(self):
        self.mean_ = None

    def fit(self, X, y):
        self.mean_ = np.asarray(y, dtype=float).mean(axis=0)
        return self

    def predict(self, X):
        if self.mean_ is None:
            raise RuntimeError("MeanBaseline has not been fitted yet.")
        return np.tile(self.mean_, (len(X), 1))
