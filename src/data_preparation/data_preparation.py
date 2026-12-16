import pandas as pd

from src.data_preparation.build_target import BuildTarget
from src.data_preparation.build_train import BuildTrain


class DataPreparation:
    def __init__(self, train_mode="load", train_config=None, target_config=None):

        self.train_config = train_config or {}
        self.target_config = target_config or {}

        self.train_build = BuildTrain(
            mode=train_mode, embedding_config=self.train_config
        )

        self.target_build = BuildTarget()

        self.train_data = None
        self.target_data = None
        self.ctrl = None
        self.dataset = None

    def prepare_train(self, data):

        self.train_build.build(data)

        self.train_data = self.train_build.embeddings

        return self.train_data

    def prepare_target(self, data):

        self.target_build.run_pipeline(data, **self.target_config)

        self.target_data = self.target_build.Y

        df = self.target_data.reset_index()
        self.ctrl = df[df["pert"] == "ctrl"].reset_index(drop=True)

        return self.target_data

    def build_dataset(self, train_data, target_data):

        self.prepare_train(train_data)
        self.prepare_target(target_data)

        common = sorted(set(self.train_data.keys()) & set(self.target_data.index))

        X = pd.DataFrame(
            {"pert": common, "embedding": [self.train_data[pert] for pert in common]}
        )

        Y = self.target_data.loc[common].reset_index(drop=True)

        self.dataset = pd.concat([X, Y], axis=1)

        return self.dataset
