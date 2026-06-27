from fastapi import FastAPI
from app.api import ingest, search
from app.core.store import store

app = FastAPI(
    title="Semantic Search & Dedup API",
    description="Hybrid BM25 + dense-vector document search with near-duplicate detection.",
    version="1.0.0",
)

app.include_router(ingest.router)
app.include_router(search.router)


@app.get("/health", tags=["Meta"])
def health():
    return {"status": "ok", "indexed_docs": store.index.ntotal}
