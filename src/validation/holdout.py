import numpy as np
from sklearn.model_selection import train_test_split
from src.validation.utils import aggregate_results, DEFAULT_VALIDATION_CONFIG

from src.training.trainer import Trainer


class HoldoutValidator:
    def __init__(
            self, 
            trainer: Trainer,
            test_size=DEFAULT_VALIDATION_CONFIG["test_size"],
            shuffle=DEFAULT_VALIDATION_CONFIG["shuffle"],
            random_state=DEFAULT_VALIDATION_CONFIG["random_state"],
        ):
        self.trainer = trainer
        self.test_size = test_size
        self.shuffle = shuffle
        self.random_state = random_state

    def split_folds(self, X):
        indices = np.arange(len(X))

        train_idx, test_idx = train_test_split(
            indices,
            test_size=self.test_size,
            shuffle=self.shuffle,
            random_state=self.random_state if self.shuffle else None,
        )

        return [(train_idx, test_idx)]

    def run(self, X, y, ids, evaluator, folds=None):
        ids = np.asarray(ids)

        provided_folds = folds is not None

        if folds is None:
            folds = self.split_folds(X)

        if len(folds) != 1:
            raise ValueError("Holdout validation requires exactly one split.")
         
        train_idx, test_idx = folds[0]
        
        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        self.trainer.load_model()
        self.trainer.train(X_train, y_train)

        y_pred_train = self.trainer.predict(X_train)
        y_pred_test = self.trainer.predict(X_test)

        metrics = evaluator.report(y_train, y_pred_train, y_test, y_pred_test)

        fold_details = [
            {
                "fold": 1,
                "train_indices": train_idx,
                "test_indices": test_idx,
                "train_ids": ids[train_idx].tolist(),
                "test_ids": ids[test_idx].tolist(),
                "predictions": {
                    "train": y_pred_train,
                    "test": y_pred_test,
                },
                "metrics": metrics,
                "metadata": {},
            }
        ]

        validation = {
            "method": "holdout",
            "n_splits": 1,
            "fold_source": "provided" if provided_folds else "generated",
            "shuffle": None if provided_folds else self.shuffle,
            "random_state": (
                None if provided_folds or not self.shuffle
                else self.random_state
            ),
            "test_size": (
                len(test_idx) / len(X)
                if provided_folds else self.test_size
            ),
            "tuning_enabled": False,
        }

        summary = aggregate_results([metrics])

        return {
            "validation": validation,
            "folds": fold_details,
            "summary": summary,
        }
