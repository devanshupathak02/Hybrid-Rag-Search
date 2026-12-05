import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from pathlib import Path





# reuse the same model you already loaded for semantic chunking
model = SentenceTransformer("all-MiniLM-L6-v2")

CHROMA_PATH = Path(__file__).resolve().parent.parent / "chroma_db"
chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = chroma_client.get_or_create_collection(name="rag_chunks")

def add_chunks_to_chroma(chunks):
    """Embeds each chunk and stores it in ChromaDB with metadata."""
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts).tolist()

    ids = [f"{c['source']}_{c['strategy']}_{c['chunk_id']}_{i}" for i, c in enumerate(chunks)]

    metadatas = [
        {
            "source": c["source"],
            "section": c["section"] or "",
            "page": c["page"] if c["page"] is not None else -1,
            "chunk_id": c["chunk_id"],
            "strategy": c["strategy"],
        }
        for c in chunks
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )




def build_bm25_index(chunks):
    """Builds a BM25 keyword index over the same chunks, tokenized by whitespace."""
    tokenized_corpus = [c["text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, chunks  


def ingest_chunks(chunks, dedup=True, similarity_threshold=0.95):
    """Single entry point: resets the index, dedupes, then adds chunks to both ChromaDB and BM25 index together."""
    global collection
    try:
        chroma_client.delete_collection(name="rag_chunks")
    except ValueError:
        pass  # collection doesn't exist yet on first-ever run — fine, nothing to delete
    collection = chroma_client.get_or_create_collection(name="rag_chunks")

    if dedup:
        chunks = deduplicate_chunks(chunks, similarity_threshold)
    add_chunks_to_chroma(chunks)
    bm25, indexed_chunks = build_bm25_index(chunks)
    return bm25, indexed_chunks




def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def deduplicate_chunks(chunks, similarity_threshold=0.95):
    """
    Removes near-duplicate chunks based on embedding similarity.
    Keeps the first occurrence, drops later duplicates.
    """
    if not chunks:
        return []

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts)

    kept_chunks = []
    kept_embeddings = []

    for i, chunk in enumerate(chunks):
        is_duplicate = False

        for kept_emb in kept_embeddings:
            sim = cosine_similarity(embeddings[i], kept_emb)
            if sim > similarity_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            kept_chunks.append(chunk)
            kept_embeddings.append(embeddings[i])

    print(f"Dedup: {len(chunks)} -> {len(kept_chunks)} chunks ({len(chunks) - len(kept_chunks)} duplicates removed)")
    return kept_chunks

def deduplicate_against_existing(chunks, similarity_threshold=0.95):
    """Dedup new chunks against both each other and what's already stored in ChromaDB."""
    if not chunks:
        return []
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts)

    existing = collection.get(include=["embeddings"])
    existing_embeddings = list(existing["embeddings"]) if existing.get("embeddings") is not None else []

    kept_chunks, kept_embeddings = [], []
    for i, chunk in enumerate(chunks):
        is_duplicate = any(
            cosine_similarity(embeddings[i], emb) > similarity_threshold
            for emb in existing_embeddings + kept_embeddings
        )
        if not is_duplicate:
            kept_chunks.append(chunk)
            kept_embeddings.append(embeddings[i])

    print(f"Incremental dedup: {len(chunks)} -> {len(kept_chunks)} new chunks kept "
          f"({len(chunks) - len(kept_chunks)} duplicates vs existing index)")
    return kept_chunks


def add_documents(chunks, dedup=True, similarity_threshold=0.95):
    """Adds new chunks to the existing index without wiping it. BM25 is rebuilt from
    the full corpus stored in ChromaDB (rank_bm25 has no incremental update API)."""
    if dedup:
        chunks = deduplicate_against_existing(chunks, similarity_threshold)
    if chunks:
        add_chunks_to_chroma(chunks)

    all_data = collection.get(include=["documents", "metadatas"])
    all_chunks_now = [
        {"text": doc, **meta} for doc, meta in zip(all_data["documents"], all_data["metadatas"])
    ]
    bm25, indexed_chunks = build_bm25_index(all_chunks_now)
    return bm25, indexed_chunks



def dense_retrieve(query, top_k=10):
    """Retrieves top-k chunks from ChromaDB by embedding similarity."""
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
    )

    retrieved = []
    for i in range(len(results["ids"][0])):
        retrieved.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "score": results["distances"][0][i],
        })

    return retrieved


def sparse_retrieve(query, bm25, indexed_chunks, top_k=10):
    """Retrieves top-k chunks from BM25 by keyword score."""
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    scored_chunks = sorted(
        zip(indexed_chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]

    return [{"text": c["text"], "metadata": c, "score": s} for c, s in scored_chunks]




def reciprocal_rank_fusion(dense_results, sparse_results, k=60):
    """
    Fuses dense and sparse ranked lists into one ranked list using RRF.
    Uses chunk text as the matching key (works since chunks are unique per corpus).
    """
    rrf_scores = {}
    chunk_lookup = {}

    for rank, result in enumerate(dense_results, start=1):
        key = result["text"]
        rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank)
        chunk_lookup[key] = result

    for rank, result in enumerate(sparse_results, start=1):
        key = result["text"]
        rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank)
        chunk_lookup[key] = result

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    return [{"text": key, "rrf_score": score, "metadata": chunk_lookup[key]["metadata"]} for key, score in fused]