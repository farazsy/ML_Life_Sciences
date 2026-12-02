import json

import numpy as np

from src.data_ingestion.data_ingestion import DataIngestion
from src.data_preparation.data_preparation import DataPreparation
from src.evaluation.evaluate import Evaluate
from src.training.trainer import Trainer
from src.validation.validation import Validator


class Orch:
    def __init__(self, config):
        self.config = config

        # Data
        self.X_raw = None
        self.y_raw = None
        self.X_processed = None
        self.y_processed = None
        self.ctrl = None
        self.ids = None

        # Training
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        # Predictions
        self.y_pred_train = None
        self.y_pred_test = None

        # Results
        self.report = None

        # Components
        self.ingestion = DataIngestion()
        self.preparation = DataPreparation(**config.get("DataPreparation", {}))
        self.trainer = Trainer(**config["Trainer"])

        self.validator = Validator(
            trainer=self.trainer,
            eval_config=config.get("Evaluate", {}),
            **config.get("Validator", {}),
        )

        self.evaluate = None

    @classmethod
    def from_json(cls, path):
        with open(path, "r") as f:
            config = json.load(f)

        return cls(config)

    def prepare_data(self):
        """Load and prepare the dataset."""

        # Ingestion
        self.ingestion.load(**self.config["DataIngestion"])

        self.X_raw = self.ingestion.train_data
        self.y_raw = self.ingestion.target_data

        # Data preparation
        self.preparation.build_dataset(self.X_raw, self.y_raw)

        dataset = self.preparation.dataset

        # Build X and y
        self.X_processed = np.stack(dataset["embedding"].values)

        self.y_processed = dataset.drop(columns=["pert", "embedding"]).to_numpy(
            dtype=float
        )

        # Control and perturbation IDs
        self.ctrl = self.preparation.ctrl.drop(columns=["pert"]).to_numpy(dtype=float)

        self.ids = dataset["pert"].to_numpy()

    def run_training(self):
        """Run one holdout training and evaluation experiment."""

        # Split data
        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test,
        ) = self.trainer.split_data(self.X_processed, self.y_processed)

        # Train model
        self.trainer.load_model()
        self.trainer.train(self.X_train, self.y_train)

        # Generate predictions
        self.y_pred_train = self.trainer.predict(self.X_train)

        self.y_pred_test = self.trainer.predict(self.X_test)

        # Evaluate
        self.evaluate = Evaluate(self.ctrl, **self.config.get("Evaluate", {}))

        self.report = self.evaluate.report(
            self.y_train, self.y_pred_train, self.y_test, self.y_pred_test
        )

        return self.report

    def run_cross_validation(self, folds=None):
        """Run cross-validation."""

        self.report = self.validator.run(
            X=self.X_processed,
            y=self.y_processed,
            ctrl=self.ctrl,
            ids=self.ids,
            folds=folds,
        )

        return self.report

    def run_multi_model_comparison(self):
        """
        Input: Array of configs
        Output: dict Predictions, dict evalutation reports
        """
        pass

    def run(self, mode="train", folds=None):
        """Execute the selected experiment workflow."""

        self.prepare_data()

        if mode == "train":
            self.run_training()

        elif mode == "cross_validation":
            self.run_cross_validation(folds=folds)

        else:
            raise ValueError(f"Unknown experiment mode: {mode}")

        return self.report
