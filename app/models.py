from pydantic import BaseModel
from typing import Optional


class IngestRequest(BaseModel):
    text: str
    doc_id: Optional[str] = None
    metadata: dict = {}


class IngestResponse(BaseModel):
    doc_id: str
    status: str
    duplicate_of: Optional[str] = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    mode: str = "hybrid"


class SearchResult(BaseModel):
    doc_id: str
    score: float
    text: str
    metadata: dict
