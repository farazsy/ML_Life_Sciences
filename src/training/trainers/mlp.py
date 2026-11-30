import torch.nn as nn

from src.training.trainers.torch_base import TorchRegressor


class MLP(TorchRegressor):
    def __init__(self, hidden_dims=(512,), dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout

    def build_network(self, input_dim, output_dim):
        layers = []
        previous_dim = input_dim

        for hidden_dim in self.hidden_dims:
            layers.extend([nn.Linear(previous_dim, hidden_dim), nn.ReLU(), nn.Dropout(self.dropout)])
            previous_dim = hidden_dim

        # Output layer: no activation for regression
        layers.append(nn.Linear(previous_dim, output_dim))

        return nn.Sequential(*layers)
