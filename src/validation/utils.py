import numpy as np

def aggregate_results(fold_reports):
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