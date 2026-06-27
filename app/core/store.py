import json
import pickle
import faiss
import numpy as np
from pathlib import Path
from app.config import settings


class DocumentStore:
    def __init__(self):
        self.data_dir = Path(settings.DATA_DIR)
        self.data_dir.mkdir(exist_ok=True)
        self._idx_path = self.data_dir / "faiss.index"
        self._meta_path = self.data_dir / "metadata.json"
        self._corpus_path = self.data_dir / "corpus.pkl"

        self.index = faiss.IndexFlatIP(settings.EMBEDDING_DIM)
        self.metadata: dict = {}
        self.corpus: list[str] = []
        self.doc_ids: list[str] = []
        self._load()

    def _load(self):
        if self._idx_path.exists():
            self.index = faiss.read_index(str(self._idx_path))
        if self._meta_path.exists():
            self.metadata = json.loads(self._meta_path.read_text())
        if self._corpus_path.exists():
            saved = pickle.loads(self._corpus_path.read_bytes())
            self.corpus = saved["corpus"]
            self.doc_ids = saved["doc_ids"]

    def _save(self):
        faiss.write_index(self.index, str(self._idx_path))
        self._meta_path.write_text(json.dumps(self.metadata))
        self._corpus_path.write_bytes(pickle.dumps({
            "corpus": self.corpus,
            "doc_ids": self.doc_ids,
        }))

    def add(self, doc_id: str, vec: np.ndarray, text: str, metadata: dict):
        self.index.add(vec.reshape(1, -1))
        self.metadata[doc_id] = {"text": text, "metadata": metadata}
        self.corpus.append(text)
        self.doc_ids.append(doc_id)
        self._save()

    def find_similar(self, vec: np.ndarray, top_k: int):
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(vec.reshape(1, -1), k)
        return scores[0], indices[0]

    def get_doc(self, idx: int):
        doc_id = self.doc_ids[idx]
        return doc_id, self.metadata[doc_id]


store = DocumentStore()
