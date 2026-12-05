import numpy as np
import re
from sentence_transformers import SentenceTransformer



def fixed_size_chunk(documents, chunk_size=500, overlap=50):
    """Splits each document's text into fixed-size chunks with overlap."""
    chunks = []

    for doc in documents:
        text = doc["text"]
        start = 0
        chunk_id = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            chunks.append({
                "text": chunk_text,
                "source": doc["source"],
                "section": doc["section"],
                "page": doc["page"],
                "chunk_id": chunk_id,
                "strategy": "fixed_size",
            })

            chunk_id += 1
            start += chunk_size - overlap  

    return chunks




def header_based_chunk(documents):
    """Splits each document's text into chunks based on heading markers (#, ##, etc.)."""
    chunks = []
    last_heading_by_source = {}  # carries heading forward across pages of the same source
    for doc in documents:
        text = doc["text"]
        lines = text.split("\n")
        source = doc["source"]
        if doc["section"] is not None:
            # loader already resolved section (e.g. load_md pre-splits by heading)
            current_heading = doc["section"]
        else:
            current_heading = last_heading_by_source.get(source, "Untitled")
        buffer = []
        chunk_id = 0
        for line in lines:
            stripped = line.strip()
            if re.match(r"^#{1,6}\s*", stripped) or re.match(r"^#[A-Za-z]", stripped):
                if buffer:
                    chunks.append({
                        "text": "\n".join(buffer).strip(),
                        "source": doc["source"],
                        "section": current_heading,
                        "page": doc["page"],
                        "chunk_id": chunk_id,
                        "strategy": "header_based",
                    })
                    chunk_id += 1
                    buffer = []
                current_heading = stripped.lstrip("#").strip()
            else:
                buffer.append(line)
        if buffer:
            chunks.append({
                "text": "\n".join(buffer).strip(),
                "source": doc["source"],
                "section": current_heading,
                "page": doc["page"],
                "chunk_id": chunk_id,
                "strategy": "header_based",
            })
        last_heading_by_source[source] = current_heading
    return chunks



model = SentenceTransformer("all-MiniLM-L6-v2")


def split_sentences(text):
    # split on sentence punctuation OR newlines (catches bullet points, headings)
    raw = re.split(r'(?<=[.!?])\s+|\n+', text.strip())
    return [s.strip() for s in raw if s.strip()]

def semantic_chunk(documents, similarity_threshold=0.28, max_sentences_per_chunk=10):
    """Splits each document into chunks based on drops in sentence-to-sentence embedding similarity."""
    chunks = []

    for doc in documents:
        sentences = split_sentences(doc["text"])
        if not sentences:
            continue

        embeddings = model.encode(sentences)

        current_chunk = [sentences[0]]
        chunk_id = 0

        for i in range(1, len(sentences)):
            sim = np.dot(embeddings[i-1], embeddings[i]) / (
                np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i])
            )

            if sim < similarity_threshold or len(current_chunk) >= max_sentences_per_chunk:
                chunks.append({
                    "text": " ".join(current_chunk),
                    "source": doc["source"],
                    "section": doc["section"],
                    "page": doc["page"],
                    "chunk_id": chunk_id,
                    "strategy": "semantic",
                })
                chunk_id += 1
                current_chunk = [sentences[i]]
            else:
                current_chunk.append(sentences[i])

        if current_chunk:
            chunks.append({
                "text": " ".join(current_chunk),
                "source": doc["source"],
                "section": doc["section"],
                "page": doc["page"],
                "chunk_id": chunk_id,
                "strategy": "semantic",
            })

    return chunks

