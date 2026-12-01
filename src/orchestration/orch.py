"""
TBD
"""

import json
import numpy as np

from src.data_ingestion.data_ingestion import DataIngestion
from src.data_preparation.data_preparation import DataPreparation
from src.validation.validation import Validator
from src.training.trainer import Trainer


class Orch:
    def __init__(self, config):
        self.config = config

        self.X_raw = None
        self.y_raw = None
        self.X_processed = None
        self.y_processed = None

        self.ingestion = DataIngestion()
        self.preparation = DataPreparation(**config["DataPreparation"])
        self.trainer = Trainer(**config["Trainer"])
        self.validator = Validator(
            trainer=self.trainer,
            eval_config=config.get("Evaluate", {}),
            **config.get("Validator", {})
        )

        self.report = None

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            config = json.load(f)

        return cls(config)

    def run(self, folds=None):
        self.ingestion.load(**self.config["DataIngestion"])

        self.X_raw = self.ingestion.train_data
        self.y_raw = self.ingestion.target_data

        self.preparation.build_dataset(self.X_raw, self.y_raw)

        self.X_processed = np.stack(self.preparation.dataset["embedding"].values)
        self.y_processed = self.preparation.dataset.drop(
            columns=["pert", "embedding"]
        ).to_numpy(dtype=float)

        ctrl = self.preparation.ctrl.drop(columns=["pert"]).to_numpy(dtype=float)
        ids = self.preparation.dataset["pert"].to_numpy()

        self.report = self.validator.run(self.X_processed, self.y_processed, ctrl, ids, folds=folds)

        print(self.report)

        return self.report
