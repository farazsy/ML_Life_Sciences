from src.training.trainer import Trainer
from src.validation.cross_validation import CrossValidator
from src.validation.holdout import HoldoutValidator
from src.validation.utils import DEFAULT_VALIDATION_CONFIG


class Validator:
    def __init__(
        self,
        trainer: Trainer,
        method=DEFAULT_VALIDATION_CONFIG["method"],
        n_splits=DEFAULT_VALIDATION_CONFIG["n_splits"],
        shuffle=DEFAULT_VALIDATION_CONFIG["shuffle"],
        random_state=DEFAULT_VALIDATION_CONFIG["random_state"],
        test_size=DEFAULT_VALIDATION_CONFIG["test_size"],
    ):
        self.trainer = trainer
        self.method = method
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        self.test_size = test_size

    def select_strategy(self):
        if self.method == "holdout":
            return HoldoutValidator(
                trainer=self.trainer,
                test_size=self.test_size,
                shuffle=self.shuffle,
                random_state=self.random_state,
            )

        elif self.method == "cross_validation":
            return CrossValidator(
                trainer=self.trainer,
                n_splits=self.n_splits,
                shuffle=self.shuffle,
                random_state=self.random_state,
            )

        else:
            raise ValueError(f"Unknown validation method: {self.method}")

    def generate_splits(self, X):
        """Generate validation splits using the selected strategy."""
        strategy = self.select_strategy()

        return list(strategy.split_folds(X))
    
    def get_split_config(self):
        """Return the effective settings used for split generation."""

        return {
            "method": self.method,
            "n_splits": (
                1 if self.method == "holdout" else self.n_splits
            ),
            "shuffle": self.shuffle,
            "random_state": (
                self.random_state if self.shuffle else None
            ),
            "test_size": (
                self.test_size if self.method == "holdout" else None
            ),
        }
    
    def run(self, X, y, ids, evaluator, folds=None):
        strategy = self.select_strategy()

        return strategy.run(X, y, ids, evaluator, folds=folds)
