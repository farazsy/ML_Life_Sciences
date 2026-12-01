import itertools

import numpy as np
from sklearn.model_selection import KFold, train_test_split

from src.training.model_factory import ModelFactory


def expand_grid(grid):
    """{'a': [1, 2], 'b': [3]} -> [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]; a list is returned as is."""
    if not grid:
        return [{}]
    if isinstance(grid, list):
        return grid
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


class Trainer:
    """
    Fit one model type on (X, Y).

    With ``ctrl`` given, every model is fit on the delta target ``Y - ctrl`` and
    ``ctrl`` is added back in ``predict``, so outputs are always expression values.
    (Ridge with an intercept is unaffected; it centres the targets for the neural nets
    and turns ``no_change`` into "predict control".)
    """

    def __init__(self, model_name, model_params=None, test_size=0.2, random_state=42, ctrl=None):
        self.model_name = model_name
        self.model_params = model_params or {}

        self.test_size = test_size
        self.random_state = random_state
        self.ctrl = None if ctrl is None else np.asarray(ctrl, dtype=np.float32)

        self.model = None

    def split_data(self, X, y):
        return train_test_split(X, y, test_size=self.test_size, random_state=self.random_state)

    def load_model(self, **override):
        params = {**self.model_params, **override}
        self.model = ModelFactory.create_model(self.model_name, **params)
        return self.model

    def _offset(self):
        return 0.0 if self.ctrl is None else self.ctrl

    def train(self, X, y):
        if self.model is None:
            self.load_model()

        self.model.fit(X, np.asarray(y, dtype=np.float32) - self._offset())
        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Model has not been trained yet.")

        return np.asarray(self.model.predict(X)) + self._offset()

    # ------------------------------------------------------------ CV
    def select_params(self, X, Y, param_grid, n_splits=3, seed=0, score=None):
        """
        Pick the params with the lowest mean inner-CV score (default: MSE).
        Only ever sees the outer training fold.
        """
        candidates = expand_grid(param_grid)
        if len(candidates) == 1:
            return candidates[0], None

        score = score or (lambda y_true, y_pred: float(np.mean((y_true - y_pred) ** 2)))
        inner = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        scores = []
        for params in candidates:
            fold_scores = []
            for tr, va in inner.split(X):
                trainer = Trainer(self.model_name, {**self.model_params, **params}, ctrl=self.ctrl)
                trainer.train(X[tr], Y[tr])
                fold_scores.append(score(Y[va], trainer.predict(X[va])))
            scores.append(float(np.mean(fold_scores)))

        best = int(np.argmin(scores))
        return candidates[best], list(zip(candidates, scores))

    def cross_validate(self, X, Y, n_splits=5, seed=0, param_grid=None, inner_splits=3):
        """
        K-fold CV over perturbations (rows). Yields one dict per outer fold with the
        test indices, train/test predictions and the selected hyperparameters.
        """
        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)
        outer = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

        for fold, (tr, te) in enumerate(outer.split(X)):
            best, scores = self.select_params(
                X[tr], Y[tr], param_grid, n_splits=inner_splits, seed=seed
            )
            trainer = Trainer(self.model_name, {**self.model_params, **best}, ctrl=self.ctrl)
            trainer.train(X[tr], Y[tr])

            yield {
                "fold": fold,
                "train_idx": tr,
                "test_idx": te,
                "y_pred_train": trainer.predict(X[tr]),
                "y_pred_test": trainer.predict(X[te]),
                "params": best,
                "inner_scores": scores,
                "model": trainer.model,
            }
