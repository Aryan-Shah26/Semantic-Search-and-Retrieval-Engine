import numpy as np
from rank_bm25 import BM25Okapi
from app.config import settings


_ALPHA_MAP = {"semantic": 1.0, "bm25": 0.0, "hybrid": settings.HYBRID_ALPHA}


def hybrid_search(query: str, query_vec: np.ndarray, store, top_k: int, mode: str) -> list[dict]:
    n = store.index.ntotal
    if n == 0:
        return []

    alpha = _ALPHA_MAP[mode]
    sem_scores = np.zeros(n, dtype=np.float32)
    bm25_scores = np.zeros(n, dtype=np.float32)

    if alpha > 0:
        raw, indices = store.find_similar(query_vec, min(top_k * 3, n))
        for score, idx in zip(raw, indices):
            if idx >= 0:
                sem_scores[int(idx)] = float(score)

    if alpha < 1.0 and store.corpus:
        tokenized = [t.lower().split() for t in store.corpus]
        raw = BM25Okapi(tokenized).get_scores(query.lower().split())
        mx = float(raw.max())
        if mx > 0:
            bm25_scores = (raw / mx).astype(np.float32)

    final = alpha * sem_scores + (1.0 - alpha) * bm25_scores
    top_idx = np.argsort(final)[::-1][:top_k]

    return [
        {
            "doc_id": store.doc_ids[i],
            "score": round(float(final[i]), 4),
            "text": store.metadata[store.doc_ids[i]]["text"],
            "metadata": store.metadata[store.doc_ids[i]]["metadata"],
        }
        for i in top_idx
        if final[i] > 0
    ]
