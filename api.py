import os
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from src.loaders import load_document
from src.chunkers import header_based_chunk
from src.indexing import ingest_chunks, add_documents, dense_retrieve, sparse_retrieve, reciprocal_rank_fusion
from src.reranker import cross_encoder_rerank
from src.pipeline import answer_with_confidence

app = FastAPI(title="RAG Hybrid Search API")

DATA_DIR = Path(__file__).resolve().parent / "data" / "sample_docs"

# in-memory index state -- populated by /v1/ingest, held for the life of the server process
_state = {"bm25": None, "indexed_chunks": None}


class AskRequest(BaseModel):
    query: str
    top_k_retrieve: int = 10
    top_k_rerank: int = 5


class AskResponse(BaseModel):
    answer: str
    confidence: str
    sources: List[dict]
    verification: Optional[dict] = None


def _ensure_indexed():
    if _state["bm25"] is None or _state["indexed_chunks"] is None:
        raise HTTPException(status_code=400, detail="Index not built yet. Call POST /v1/ingest first.")


def _full_rebuild():
    all_chunks = []
    for filename in os.listdir(DATA_DIR):
        filepath = DATA_DIR / filename
        try:
            docs = load_document(str(filepath))
        except ValueError:
            continue  # skip unsupported file types silently, matches load_document's own extension check
        all_chunks.extend(header_based_chunk(docs))
    bm25, indexed_chunks = ingest_chunks(all_chunks)
    _state["bm25"] = bm25
    _state["indexed_chunks"] = indexed_chunks
    return len(all_chunks), len(indexed_chunks)


@app.post("/v1/ingest")
async def ingest(files: List[UploadFile] = File(default=None)):
    """
    No files: full corpus rebuild from data/sample_docs/ (matches notebook's ingest flow).
    Files provided: saves them into data/sample_docs/, then incrementally adds just the
    new content via add_documents() -- dedups against what's already indexed rather than
    re-embedding the whole corpus.
    """
    if files:
        saved_files = []
        new_chunks = []
        for f in files:
            dest = DATA_DIR / f.filename
            with open(dest, "wb") as out:
                shutil.copyfileobj(f.file, out)
            saved_files.append(f.filename)
            try:
                docs = load_document(str(dest))
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {f.filename}")
            new_chunks.extend(header_based_chunk(docs))

        bm25, indexed_chunks = add_documents(new_chunks)
        _state["bm25"] = bm25
        _state["indexed_chunks"] = indexed_chunks
        return {
            "mode": "incremental",
            "uploaded_files": saved_files,
            "total_indexed_chunks": len(indexed_chunks),
        }

    before, after = _full_rebuild()
    return {
        "mode": "full_rebuild",
        "total_chunks_before_dedup": before,
        "total_chunks_after_dedup": after,
    }


@app.get("/v1/documents")
async def list_documents():
    files = os.listdir(DATA_DIR)
    return {
        "files": files,
        "count": len(files),
        "indexed_chunk_count": len(_state["indexed_chunks"]) if _state["indexed_chunks"] is not None else None,
    }


@app.post("/v1/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    _ensure_indexed()

    dense = dense_retrieve(request.query, top_k=request.top_k_retrieve)
    sparse = sparse_retrieve(request.query, _state["bm25"], _state["indexed_chunks"], top_k=request.top_k_retrieve)
    fused = reciprocal_rank_fusion(dense, sparse)[: request.top_k_retrieve * 2]
    reranked = cross_encoder_rerank(request.query, fused, top_k=request.top_k_rerank)

    result = answer_with_confidence(request.query, reranked)

    return AskResponse(
        answer=result["answer"],
        confidence=result["confidence"],
        sources=[{"text": c["text"][:300], "metadata": c.get("metadata", {})} for c in result["sources"]],
        verification=result["verification"],
    )