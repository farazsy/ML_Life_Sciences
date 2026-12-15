```python
    results = {
        "ridge_baseline": {
            "config": {
                "DataIngestion": {...},
                "DataPreperation": {...},
                "Trainer": {...},
                "Validator": {...},
                "Evaluate": {...}
            },

            "validation": {
                "method": "cross_validation",
                "n_splits": 5,
                "shuffle": True,
                "random_state": 42,
                "fold_source": "shared",
                "test_size": None,
                "tuning_enabled": False
            },

            "data": {
                "perturbation_ids": ids,
                "target_genes": target_genes,
                "y_true": y, 
                "control": ctrl
            },

            "folds": [
                {
                    "fold": 1,
                    "train_indices": train_idx,
                    "test_indices": test_idx,
                    "train_ids": trains_ids,
                    "test_ids": test_ids,
                    "predictions": {
                        "train": y_pred_train,
                        "test": y_pred_test
                    },
                    "metrics":{
                        "train": {
                            "mse": ...,
                            "rmse": ...,
                            "mae": ...,
                            "pearson": ...,
                            "pearson_delta": ...
                        },
                        "test": {
                            "mse": ...,
                            "rmse": ...,
                            "mae": ...,
                            "pearson": ...,
                            "pearson_delta": ...
                        }
                    },

                    "metadata": {}
                    # hyperparmeter info, model info ect. 
                },

                # additional folds...
            ],

            "summary": {
                "train": {
                    "pearson_delta": {
                        "mean": ...,
                        "std": ...,
                        "n_valid": ...
                    }
                    # additional metrics...
                },
                "test": {
                    "pearson_delta": {
                        "mean": ...,
                        "std": ...,
                        "n_valid": ...
                    }
                    # additional metrics...
                }
            }
        },

        "knn_baseline": {
            # same structure...
        }
    }
```