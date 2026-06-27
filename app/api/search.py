from fastapi import APIRouter, HTTPException
from app.models import SearchRequest, SearchResult
from app.core.embedder import embedder
from app.core.store import store
from app.core.hybrid import hybrid_search


router = APIRouter(prefix="/search", tags=["Search"])
_VALID_MODES = {"semantic", "bm25", "hybrid"}


@router.post("", response_model=list[SearchResult], summary="Query indexed documents")
def search(req: SearchRequest):
    if store.index.ntotal == 0:
        raise HTTPException(status_code=404, detail="No documents indexed yet.")
    if req.mode not in _VALID_MODES:
        raise HTTPException(status_code=400, detail=f"mode must be one of {_VALID_MODES}")
    query_vec = embedder.encode(req.query)
    return hybrid_search(req.query, query_vec, store, req.top_k, req.mode)
