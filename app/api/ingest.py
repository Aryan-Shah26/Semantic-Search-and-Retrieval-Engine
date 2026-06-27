import uuid
import fitz
from fastapi import APIRouter, HTTPException, UploadFile, File
from app.models import IngestRequest, IngestResponse
from app.core.embedder import embedder
from app.core.store import store
from app.config import settings


router = APIRouter(prefix="/ingest", tags=["Ingestion"])


def _ingest(text: str, doc_id: str, metadata: dict) -> IngestResponse:
    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty document text.")

    vec = embedder.encode(text)

    if store.index.ntotal > 0:
        scores, indices = store.find_similar(vec, top_k=1)
        if float(scores[0]) >= settings.DEDUP_THRESHOLD:
            dup_id = store.doc_ids[int(indices[0])]
            return IngestResponse(doc_id=doc_id, status="duplicate", duplicate_of=dup_id)

    store.add(doc_id, vec, text, metadata)
    return IngestResponse(doc_id=doc_id, status="indexed")


@router.post("/text", response_model=IngestResponse, summary="Ingest raw text")
def ingest_text(req: IngestRequest):
    return _ingest(req.text, req.doc_id or str(uuid.uuid4()), req.metadata)


@router.post("/file", response_model=IngestResponse, summary="Ingest .txt or .pdf file")
async def ingest_file(file: UploadFile = File(...)):
    content = await file.read()
    if file.filename and file.filename.endswith(".pdf"):
        pdf = fitz.open(stream=content, filetype="pdf")
        text = "
".join(page.get_text() for page in pdf)
    else:
        text = content.decode("utf-8", errors="ignore")
    return _ingest(text, str(uuid.uuid4()), {"filename": file.filename})
