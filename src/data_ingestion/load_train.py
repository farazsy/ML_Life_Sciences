"""
To be written
"""

from pathlib import Path

from src.data_ingestion.utils import read_embeddings, read_text


class LoadTrain:
    def __init__(self):
        self.data = None
        self.filePath = None
        self.data_type = None

    def load_data(self, path, data_type="embd"):
        """
        data_type = ["embd", "txt"]
        """
        self.filePath = Path(path)
        self.data_type = data_type

        if not self.filePath.exists():
            raise FileNotFoundError(f"Dataset not found: {self.filePath}")

        if self.data_type == "text":
            self.data = read_text(self.filePath)

        elif self.data_type == "embd":
            self.data = read_embeddings(self.filePath)

        else:
            raise ValueError(f"Invalid read mode: {self.mode}.")

        print("Train Data Loaded")
        return self
