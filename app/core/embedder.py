import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import settings


class Embedder:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.model = SentenceTransformer(settings.MODEL_NAME)
        return cls._instance

    def encode(self, text: str) -> np.ndarray:
        return self.model.encode(text, normalize_embeddings=True).astype("float32")


embedder = Embedder()
