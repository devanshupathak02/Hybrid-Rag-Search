# Hybrid RAG Search

A document question-answering app that searches your files using both **meaning** and **keywords**, cites where every answer comes from, and checks whether each claim is actually backed by the source text.

---

## What This Project Does

Most basic AI chatbots just grab a few text chunks and guess an answer. This project adds safeguards so you can see **how trustworthy** each answer is:

- **Supports 4 file types:** `.txt`, `.md`, `.pdf`, and `.html`
- **Removes duplicates:** Automatically detects and skips near-duplicate text across different file formats
- **Hybrid search:** Combines **semantic search** (ChromaDB) and **keyword search** (`BM25`), merges them with **Reciprocal Rank Fusion (RRF)**, and reorders the best matches with a **Cross-Encoder reranker**
- **Cited answers:** Every answer is written using only the retrieved sources, with inline citations like `[1]` and `[2]`
- **Automatic fact-checking:** Each cited sentence is checked against its source and marked as `supported`, `partial`, or `unsupported`
- **Confidence score:** Every answer gets a confidence label (`high`, `medium`, `low`, or `not_applicable` when the files don't contain the answer)

---

## How It Works

```text
Documents (.txt, .md, .pdf, .html)
  └─> Split by headings & remove duplicates
        └─> Save in ChromaDB (meaning) + BM25 (keywords)

User Question
  └─> Search ChromaDB + BM25 ──> Merge (RRF) ──> Rerank (Top 5)
        └─> Generate cited answer (Groq LLM)
              └─> Check if answer was declined
                    └─> Verify each cited claim ──> Confidence score
```

1. **Load & Split** (`src/loaders.py`, `src/chunkers.py`): Reads files and splits them into sections based on headings.
2. **Deduplicate & Index** (`src/indexing.py`): Removes near-duplicate chunks (`cosine similarity > 0.95`), stores embeddings in ChromaDB, and builds a BM25 keyword index.
3. **Search & Rerank** (`src/indexing.py`, `src/reranker.py`): Pulls top candidates from both ChromaDB and BM25, merges the rankings with RRF, and uses a cross-encoder (`ms-marco-MiniLM-L-6-v2`) to pick the top 5 chunks.
4. **Generate Answer** (`src/generation.py`): Sends the top 5 chunks to Groq (`openai/gpt-oss-120b`) with strict rules to answer only from those sources and cite them inline.
5. **Verify & Score** (`src/pipeline.py`, `src/verification.py`): Uses `openai/gpt-oss-20b` to detect refusals and check every cited claim against its source chunk, then computes the final confidence level.

---

## Tech Stack

| Part | Tool / Model | Purpose |
|---|---|---|
| Vector Search | ChromaDB + `all-MiniLM-L6-v2` | Finds chunks with similar meaning |
| Keyword Search | `rank-bm25` (`BM25Okapi`) | Finds exact terms, names, and codes |
| Result Merging | Reciprocal Rank Fusion (RRF) | Combines vector and keyword rankings |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Ranks the best 5 chunks for the question |
| Answer LLM | Groq (`openai/gpt-oss-120b`) | Generates cited answers |
| Verifier LLM | Groq (`openai/gpt-oss-20b`) | Detects refusals and verifies claims |
| Backend API | FastAPI + Uvicorn | REST endpoints (`/v1/ingest`, `/v1/documents`, `/v1/ask`) |
| Web UI | Streamlit | Dashboard to upload files, ask questions, and inspect sources |
| File Parsing | PyMuPDF (`fitz`) + BeautifulSoup4 | Extracts text and headings from PDF and HTML files |

---

## Quick Start

### 1. Clone and set up a virtual environment

```bash
git clone https://github.com/devanshupathak02/Hybrid-Rag-Search.git
cd Hybrid-Rag-Search
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install packages

```bash
pip install -r requirements.txt
```

### 3. Add your Groq API key

Get a free API key from [console.groq.com](https://console.groq.com), then create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the app (2 terminals)

**Terminal 1 — Start the FastAPI backend:**
```bash
uvicorn api:app --reload
```

**Terminal 2 — Start the Streamlit UI:**
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser:
1. Click **"Rebuild full index"** in the sidebar to load the sample documents.
2. *(Optional)* Upload your own `.txt`, `.md`, `.pdf`, or `.html` files under **"Add documents"**.
3. Type a question and click **Ask**.

*(Note: The first run automatically downloads the local `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` models from Hugging Face.)*

---

## Testing & Results

The `data/sample_docs/` folder includes a 16-section sample document saved in all 4 formats (`.txt`, `.md`, `.pdf`, `.html`) to test multi-format parsing and duplicate removal (`71` raw chunks reduced to `23` unique chunks).

The pipeline was tested against 30 hand-written questions in `tests/golden_dataset.json` (results saved in `tests/eval_results.json`):

| Question Type | Count | Retrieval Hit Rate | Citation Accuracy | Correctness (out of 10) |
|---|---:|---:|---:|---:|
| Simple lookup | 10 | 1.00 | 0.80 | 10.0 |
| Multi-hop (combining sections) | 8 | 1.00 | 0.61 | 10.0 |
| Unanswerable (not in docs) | 6 | — | — | 10.0 |
| Ambiguous (open-ended) | 6 | 0.75 | 0.52 | 3.7 |

**Key takeaways:**
- **Unanswerable questions scored 10/10:** The system reliably declines instead of making up facts when the answer isn't in the files.
- **Multi-hop questions have lower citation accuracy (0.61):** When combining two separate facts, the verifier marks bridging inferences as `partial` rather than `supported`.
- **Ambiguous questions vary across runs:** Even at `temperature=0`, hosted LLM responses can vary in how cautiously they hedge open-ended questions.

---

## Known Limitations

- **Index resets on API restart:** ChromaDB saves embeddings to disk (`chroma_db/`), but the BM25 keyword index lives in memory—click **"Rebuild full index"** after restarting the API.
- **BM25 rebuilds on upload:** Uploading new files skips re-embedding duplicates in ChromaDB, but rebuilds the BM25 index over all chunks.
- **Simple PDF & table parsing:** PDF headings rely on fixed font-size rules (`18pt` / `14pt` bold), and HTML/PDF tables are read as plain text lines rather than structured rows.
- **1,500-character chunk limit in prompts:** Very long sections are trimmed to 1,500 characters when sent to the answer and verification models.

---

## Project Structure

```text
Hybrid-Rag-Search/
├── api.py                  # FastAPI backend (/v1/ingest, /v1/documents, /v1/ask)
├── app.py                  # Streamlit web dashboard
├── requirements.txt        # Python dependencies
├── data/
│   └── sample_docs/        # Sample corpus in .txt, .md, .pdf, and .html
├── src/
│   ├── loaders.py          # Multi-format file loaders
│   ├── chunkers.py         # Header-based, fixed-size, and semantic chunkers
│   ├── indexing.py         # Deduplication, ChromaDB, BM25, and RRF fusion
│   ├── reranker.py         # Cross-encoder and LLM rerankers
│   ├── generation.py       # Grounded answer generation with citations
│   ├── verification.py     # Per-claim citation verification
│   ├── pipeline.py         # Full QA + refusal detection + confidence scoring
│   ├── eval.py             # 30-question evaluation script
│   └── groq_utils.py       # Retry helper for Groq API calls
├── tests/
│   ├── golden_dataset.json # 30 test questions and reference answers
│   └── eval_results.json   # Latest evaluation output
└── notebooks/
    └── pro1.ipynb          # Development & evaluation notebook
```
