"""
Backward-compatible wrapper kept for ``run_vertical_slice.py``.

All metric definitions live in ``src.evaluation.evaluate.Evaluate``; this
function only renames the outputs to the keys the vertical slice expects.
"""

from src.evaluation.evaluate import Evaluate


# Old interface (used by run_vertical_slice.py)
# =============================================

def evaluate_ridge(y_true, y_pred, control_mean):
    """Return mean RMSE, MAE, Pearson and Pearson delta across perturbations."""
    results = Evaluate(
        control_mean, metrics=["rmse", "mae", "pearson", "pearson_delta"]
    ).evaluate(y_true, y_pred)

    return {
        "rmse": results["rmse"],
        "mae": results["mae"],
        "pers": results["pearson"],
        "pers_delta": results["pearson_delta"],
    }
