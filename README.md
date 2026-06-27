# Semantic Search & Dedup API

A microservice for **semantic document search** and **near-duplicate detection** using FastAPI, FAISS, and Sentence Transformers.

## Features

| Feature | Detail |
|---|---|
| Hybrid Search | α-weighted BM25 + cosine vector similarity |
| Near-Duplicate Detection | Cosine gate (default: 0.92) applied on every ingestion |
| Multi-format Ingestion | Raw text or PDF via REST API |
| Disk Persistence | FAISS index + JSON metadata survive restarts |

## Stack

| Layer | Technology |
|---|---|
| API | FastAPI + Uvicorn |
| Embeddings | `all-MiniLM-L6-v2` — 384-dim, Sentence Transformers |
| Vector Index | FAISS `IndexFlatIP` (cosine via L2-normalized vectors) |
| Keyword Search | BM25 (`rank_bm25`) |
| PDF Parsing | PyMuPDF (`fitz`) |

## Quickstart

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Visit `http://localhost:8000/docs` for the interactive Swagger UI.

## API Reference

### `POST /ingest/text`
```json
{ "text": "...", "doc_id": "optional", "metadata": {} }
```
Returns `{"status": "indexed"}` or `{"status": "duplicate", "duplicate_of": "<id>"}`.

### `POST /ingest/file`
Multipart upload of a `.txt` or `.pdf` file.

### `POST /search`
```json
{ "query": "...", "top_k": 5, "mode": "hybrid" }
```
`mode`: `"semantic"` | `"bm25"` | `"hybrid"`

### `GET /health`
Returns server status and total indexed document count.

## Docker

```bash
docker build -t semantic-search .
docker run -p 8000:8000 -v $(pwd)/data:/app/data semantic-search
```

## Architecture

```
POST /ingest ──► Embedder ──► Dedup Check (cosine ≥ 0.92?) ──► FAISS + JSON store
                                     └─ yes ──► return "duplicate"

POST /search ──► Embedder ──► FAISS top-k  ─┐
                          └── BM25 scores  ──┴─► α-blend ──► ranked results
```

## Scaling Notes
- Swap `IndexFlatIP` → `IndexHNSWFlat` for sub-15ms P99 at millions of docs
- Add chunking middleware for long PDFs to improve retrieval granularity
- Add Celery + Redis to decouple slow PDF ingestion from the API response loop
