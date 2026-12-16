from sentence_transformers import SentenceTransformer

from src.data_preparation.embeddings_generator.base_encoder import BaseEncoder


class HuggingFaceEncoder(BaseEncoder):
    def __init__(self, model_name):

        self.model_name = model_name
        self.model = None

    def load_model(self):

        self.model = SentenceTransformer(self.model_name)

        return self

    def generate_embeddings(self, gene_descriptions):

        if self.model is None:
            self.load_model()

        gene_ids = list(gene_descriptions.keys())
        descriptions = list(gene_descriptions.values())

        vectors = self.model.encode(
            descriptions, batch_size=16, convert_to_numpy=True, show_progress_bar=True
        )

        return dict(zip(gene_ids, vectors))
