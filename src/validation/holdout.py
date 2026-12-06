import numpy as np
from sklearn.model_selection import train_test_split
from src.validation.utils import aggregate_results

from src.evaluation.evaluate import Evaluate
from src.training.trainer import Trainer


class HoldoutValidator:
    def __init__(self, trainer: Trainer, eval_config=None):
        self.trainer = trainer
        self.eval_config = eval_config or {}

    def run(self, X, y, ctrl, ids):
        indices = np.arange(len(X))
        
        train_idx, test_idx = train_test_split(indices, test_size=self.trainer.test_size, 
                                               random_state=self.trainer.random_state)
        
        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        self.trainer.load_model()
        self.trainer.train(X_train, y_train)

        y_pred_train = self.trainer.predict(X_train)
        y_pred_test = self.trainer.predict(X_test)

        evaluator = Evaluate(ctrl, **self.eval_config)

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
            "fold_source": "generated",
            "shuffle": True,
            "random_state": self.trainer.random_state,
            "test_size": self.trainer.test_size,
            "tuning_enabled": False,
        }

        summary = aggregate_results([metrics])

        return {
            "validation": validation,
            "folds": fold_details,
            "summary": summary,
        }
