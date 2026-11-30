from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from src.training.trainers.baselines import MeanResponse, NoChange
from src.training.trainers.mlp import MLP
from src.training.trainers.pca_regression import PCARegression
from src.training.trainers.transformer import Transformer


class ModelFactory:
    models = {
        "no_change": NoChange,
        "mean_baseline": MeanResponse,
        "ridge": Ridge,
        "knn": KNeighborsRegressor,
        "pca_ridge": PCARegression,
        "mlp": MLP,
        "transformer": Transformer,
    }

    @classmethod
    def create_model(cls, model_name, **kwargs):
        if model_name not in cls.models:
            raise ValueError(f"Unknown model: {model_name}. Available: {sorted(cls.models)}")

        return cls.models[model_name](**kwargs)
