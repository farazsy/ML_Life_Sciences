"""
TBD
"""

from src.data_ingestion.load_target import LoadTarget
from src.data_ingestion.load_train import LoadTrain


class DataIngestion:
    def __init__(self):
        self.train_loader = LoadTrain()
        self.target_loader = LoadTarget()

        self.train_data = None
        self.target_data = None
        self.train_data_type = None

    def load(self, train_path, target_path, train_data_type="embd"):
        """
        train_data_type = ["embd", "text"]
        """
        self.train_data_type = train_data_type

        self.train_data = self.train_loader.load_data(
            train_path, data_type=train_data_type
        ).data

        self.target_data = self.target_loader.load_data(target_path).data

        return self
