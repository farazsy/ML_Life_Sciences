from abc import ABC, abstractmethod


class BaseEncoder(ABC):
    @abstractmethod
    def load_model(self):
        pass

    @abstractmethod
    def generate_embeddings(self, descriptions):
        pass
