"""
Prepare gene embeddings for the training pipeline.
"""

from src.data_preparation.embeddings_generator.huggingface_encoder import (
    HuggingFaceEncoder,
)


class BuildTrain:
    def __init__(self, mode="load", embedding_config=None):

        if mode not in ["load", "generate"]:
            raise ValueError("Mode must be 'load' or 'generate'")

        self.mode = mode
        self.embedding_config = embedding_config or {}

        self.embeddings = None
        self.gene_descriptions = None
        self.model = None

    def load_precomputed(self, embeddings):
        """Use embeddings already loaded by LoadTrain."""
        self.embeddings = embeddings
        return self

    def load_gene_descriptions(self, gene_descriptions):
        """Use gene descriptions already loaded by LoadTrain."""
        # self.gene_descriptions = gene_descriptions
        self.gene_descriptions = (
            gene_descriptions.set_index(gene_descriptions.columns[0])
            .iloc[:, 0]
            .to_dict()
        )
        return self

    def load_model(self):
        """Load or initialize the embedding model."""
        method = self.embedding_config.get("method")

        if method == "sentence_transformers":
            self.model = HuggingFaceEncoder(
                model_name=self.embedding_config["model_name"]
            )

        else:
            raise ValueError(f"Unsupported embedding method: {method}")

        self.model.load_model()

        return self

    def generate_embeddings(self):
        """Generate embeddings from gene descriptions."""
        self.embeddings = self.model.generate_embeddings(self.gene_descriptions)

        return self

    def build(self, data):

        if self.mode == "load":
            self.load_precomputed(data)

        elif self.mode == "generate":
            self.load_gene_descriptions(data)
            self.load_model()
            self.generate_embeddings()

        return self
