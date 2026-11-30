"""
Torch base regressor trainer
"""

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.trainers.base_model import BaseModel


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class TorchRegressor(BaseModel):
    def __init__(
        self,
        epochs=300,
        batch_size=16,
        learning_rate=1e-3,
        weight_decay=1e-4,
        val_fraction=0.15,
        patience=30,
        standardize_y=False,
        seed=0,
        device=None,
        verbose=False,
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction
        self.patience = patience
        self.standardize_y = standardize_y
        self.seed = seed
        self.device = device or default_device()
        self.verbose = verbose

        self.model = None
        self.loss_history = []
        self.val_history = []
        self.best_epoch = None
        self._y_mean = None
        self._y_std = None

    def build_network(self, input_dim, output_dim):
        raise NotImplementedError

    def _to_tensor(self, a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.device)

    def _scale_y(self, y):
        return (y - self._y_mean) / self._y_std

    def _unscale_y(self, y):
        return y * self._y_std + self._y_mean

    def _split(self, n, rng):
        n_val = int(round(self.val_fraction * n)) if self.val_fraction else 0
        if n_val < 1 or n - n_val < 2:
            return np.arange(n), None
        perm = rng.permutation(n)
        return perm[n_val:], perm[:n_val]

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim == 1:
            y = y[:, None]

        train_idx, val_idx = self._split(len(X), rng)

        if self.standardize_y:
            self._y_mean = y[train_idx].mean(axis=0)
            self._y_std = y[train_idx].std(axis=0) + 1e-6
        else:
            self._y_mean = np.zeros(y.shape[1], dtype=np.float32)
            self._y_std = np.ones(y.shape[1], dtype=np.float32)
        y_scaled = self._scale_y(y)

        self.model = self.build_network(X.shape[1], y.shape[1]).to(self.device)

        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X[train_idx]), torch.from_numpy(y_scaled[train_idx])),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )
        if val_idx is not None:
            X_val = self._to_tensor(X[val_idx])
            y_val = self._to_tensor(y_scaled[val_idx])

        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

        self.loss_history, self.val_history = [], []
        best_loss, best_state, bad_epochs = np.inf, None, 0

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(X_batch), y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(X_batch)
            self.loss_history.append(epoch_loss / len(train_idx))

            if val_idx is None:
                continue

            self.model.eval()
            with torch.no_grad():
                val_loss = criterion(self.model(X_val), y_val).item()
            self.val_history.append(val_loss)

            if val_loss < best_loss - 1e-7:
                best_loss, bad_epochs = val_loss, 0
                best_state = copy.deepcopy(self.model.state_dict())
                self.best_epoch = epoch
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        else:
            self.best_epoch = len(self.loss_history) - 1

        if self.verbose:
            print(
                f"{type(self).__name__}: {len(self.loss_history)} epochs, "
                f"best epoch {self.best_epoch}, train loss {self.loss_history[-1]:.5f}"
            )
        return self

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Model has not been trained yet.")

        self.model.eval()
        with torch.no_grad():
            pred = self.model(self._to_tensor(X)).cpu().numpy()
        return self._unscale_y(pred)
