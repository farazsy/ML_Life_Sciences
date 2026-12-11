import numpy as np

DEFAULT_VALIDATION_CONFIG = {
    #general settings
    "method": "holdout",
    "shuffle": True,
    "random_state": 42,

    #cross_val settings
    "n_splits": 5,

    #holdout settings
    "test_size": 0.2,
}

def aggregate_results(fold_reports):
    '''Aggregate finite metric values across validation folds.'''

    if not fold_reports:
        raise ValueError("No validation folds to aggregate.")
    
    summary = {}

    for split in ["train", "test"]:
        summary[split] = {}

        for metric in fold_reports[0][split]:
            values = np.array([report[split][metric] for report in fold_reports])

            valid_values = values[np.isfinite(values)]

            n_valid = len(valid_values)

            summary[split][metric] = {
                "mean": float(np.mean(valid_values)) if n_valid > 0 else None,
                "std": float(np.std(valid_values, ddof=1)) if n_valid > 1 else None,
                "n_valid": n_valid,
            }

    return summary