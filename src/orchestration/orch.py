import json

import numpy as np
from copy import deepcopy

from src.data_ingestion.data_ingestion import DataIngestion
from src.data_preparation.data_preparation import DataPreparation
from src.evaluation.evaluate import Evaluate
from src.training.trainer import Trainer
from src.validation.validation import Validator
from src.validation.utils import DEFAULT_VALIDATION_CONFIG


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
        self.target_genes = None

        # Results
        self.report = None

        # Components
        self.ingestion = DataIngestion()
        self.preparation = DataPreparation(**config.get("DataPreparation", {}))
        self.trainer = Trainer(**config["Trainer"])

        self.validator = Validator(
            trainer=self.trainer,
            **config.get("Validator", {}),
        )

        self.evaluate = None

    @classmethod
    def from_json(cls, path):
        with open(path, "r") as f:
            config = json.load(f)

        return cls(config)
    
    @staticmethod
    def load_benchmark_configs(benchmark_path):
        """Load individual experiment configs and apply shared settings."""

        with open(benchmark_path, "r") as f:
            benchmark_config = json.load(f)

        experiments = {}

        shared_validation = DEFAULT_VALIDATION_CONFIG.copy()

        shared_validation.update(
            benchmark_config.get("Validator", {})
        )

        for model in benchmark_config["models"]:
            experiment_id = model['id']

            if experiment_id in experiments:
                raise ValueError(f"Duplicate experiment ID: {experiment_id}")
            
            with open(model["config"], "r") as f:
                config = json.load(f)

            config.setdefault("Validator", {})
            config["Validator"].update(shared_validation)

            config.setdefault("Evaluate", {})
            config["Evaluate"].update(
                benchmark_config.get("Evaluate", {})
            )

            experiments[experiment_id] = config

        return experiments
    
    @staticmethod
    def get_data_key(config):
        """Generate a cache key based on the data configuration"""

        data_config = {
            "DataIngestion": config["DataIngestion"],
            "DataPreparation": config.get("DataPreparation", {}),
        }

        return json.dumps(data_config, sort_keys=True)

    def prepare_data(self, data_cache=None):
        """Load and prepare the dataset."""

        if data_cache is not None:
            data_key = self.get_data_key(self.config)

            if data_key in data_cache:
                cached_data = data_cache[data_key]

                self.X_processed = cached_data["X_processed"]
                self.y_processed = cached_data["y_processed"]
                self.ids = cached_data["ids"]
                self.target_genes = cached_data["target_genes"]
                self.ctrl = cached_data["ctrl"]

                print("Reusing prepared data.")
                return

        # Ingestion
        self.ingestion.load(**self.config["DataIngestion"])

        self.X_raw = self.ingestion.train_data
        self.y_raw = self.ingestion.target_data

        # Data preparation
        self.preparation.build_dataset(self.X_raw, self.y_raw)

        dataset = self.preparation.dataset

        # Build X and y
        self.X_processed = np.stack(dataset["embedding"].values)

        targets = dataset.drop(columns=["pert", "embedding"])

        self.target_genes = targets.columns.tolist()
        self.y_processed = targets.to_numpy(dtype=float)

        # Control and perturbation IDs
        self.ctrl = self.preparation.ctrl[self.target_genes].to_numpy(dtype=float)

        self.ids = dataset["pert"].to_numpy()

        if data_cache is not None:
            data_cache[data_key] = {
                "X_processed": self.X_processed,
                "y_processed": self.y_processed,
                "ids": self.ids,
                "target_genes": self.target_genes,
                "ctrl": self.ctrl,
            }

    @staticmethod
    def check_data_compatibility(reference, current):
        """check whether two prepared datasets are compatible."""

        if not np.array_equal(reference.ids, current.ids):
            raise ValueError(
                "Incompatible datasets: perturbation IDs or ordering differ."
            )
        
        if reference.target_genes != current.target_genes:
            raise ValueError(
                "Incompatible datasets: target genes or ordering differ."
            )
        
        if not np.array_equal(reference.y_processed, current.y_processed):
            raise ValueError(
                "Incompatible datasets: target values differ."
            )
        
        if not np.array_equal(reference.ctrl, current.ctrl):
            raise ValueError(
                "Incompatible datasets: control values differ."
            )

    def run_validation(self, folds=None):
        """Run the configured validation strategy."""

        self.evaluate = Evaluate(
            self.ctrl,
            **self.config.get("Evaluate", {})
        )

        return self.validator.run(
            X=self.X_processed,
            y=self.y_processed,
            ids=self.ids,
            evaluator = self.evaluate,
            folds=folds,
        )
    
    def run_prepared_experiment(self, folds=None):
        """Validate an already prepared dataset and assemble standardized results."""
        validation_results = self.run_validation(folds=folds)

        data = {
            "perturbation_ids": self.ids,
            "target_genes": self.target_genes,
            "y_true": self.y_processed,
            "control": self.ctrl,
        }

        self.report = {
            "config": deepcopy(self.config),
            "validation": validation_results["validation"],
            "data": data,
            "folds": validation_results["folds"],
            "summary": validation_results["summary"],
        }

        return self.report
    
    def run_training(self):
        """Train a model on the entire prepared dataset."""

        self.prepare_data()

        self.trainer.load_model()
        self.trainer.train(self.X_processed, self.y_processed)

        return self.trainer

    def run(self, experiment_id=None, folds=None):
        """Execute an individual experiment."""

        if experiment_id is None:
            experiment_id = self.config["Trainer"]["model_name"]

        self.prepare_data()

        experiment_results = self.run_prepared_experiment(folds=folds)

        results = {experiment_id: experiment_results}

        return results
    
    @classmethod
    def run_multi_model_comparison(cls, benchmark_path):
        """Run multiple experiments and collect standardized results."""

        experiments = cls.load_benchmark_configs(benchmark_path)

        results = {}
        data_cache = {}
        prepared_experiments = {}
        reference = None

        for experiment_id, config in experiments.items():
            print(f"\nPreparing experiment: {experiment_id}")

            orch = cls(config)
            orch.prepare_data(data_cache=data_cache)

            if reference is None:
                reference = orch
            else:
                cls.check_data_compatibility(reference, orch)

            prepared_experiments[experiment_id] = orch

        if reference is None:
                raise ValueError("Benchmark contains no experiments")

        shared_folds = reference.validator.generate_splits(
            reference.X_processed
        )

        shared_split_config = reference.validator.get_split_config()

        for experiment_id, orch in prepared_experiments.items():
            print(f"\nRunning experiment: {experiment_id}")

            results[experiment_id] = orch.run_prepared_experiment(
                folds=shared_folds
            )

            results[experiment_id]["validation"].update(
                shared_split_config
            )

            results[experiment_id]["validation"]["fold_source"] = "shared"

        return results
