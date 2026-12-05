# RAG Hybrid Search

A production-style Retrieval-Augmented Generation pipeline demonstrating hybrid search (dense + sparse retrieval), cross-encoder reranking, grounded generation with per-claim citation verification, confidence scoring, and a formal eval harness — built as an AI engineering portfolio project.

## Why this project

Most RAG demos stop at "retrieve chunks, ask an LLM to answer." This one goes further: every generated claim is cited, every citation is independently verified against the source text it points to, and every answer carries a confidence score derived from that verification — not just a vibe. The project also includes a 30-question golden eval dataset with measured accuracy numbers, not just anecdotal testing.

It's also, deliberately, a record of real engineering — bugs found, diagnosed, and fixed along the way are documented below rather than hidden, because the debugging process is as much a demonstration of engineering skill as the working code.

## Architecture

```
Load (4 formats) → Chunk (header-based) → Embed + Index (ChromaDB + BM25)
    → Dense Retrieval ─┐
    → Sparse Retrieval ─┴→ RRF Fusion → Cross-Encoder Rerank → Top-5
        → Grounded Generation (cited answer)
            → Citation Verification (per-claim, LLM-as-judge)
                → Confidence Scoring (high / medium / low / not_applicable)
```

**Access points:**
- Jupyter notebook (`notebooks/pro1.ipynb`) — development and testing environment
- FastAPI service (`api.py`) — `/v1/ingest`, `/v1/documents`, `/v1/ask`
- Streamlit dashboard (`app.py`) — visual UI over the API, with citation-verification display and source inspection

## Tech stack

| Component | Choice | Why |
|---|---|---|
| Dense embeddings | `all-MiniLM-L6-v2` (sentence-transformers) | Fast, well-established baseline; reused across chunking and indexing |
| Sparse retrieval | BM25Okapi (`rank_bm25`) | Standard keyword baseline, complements dense on exact-term queries |
| Vector store | ChromaDB (persistent) | Simple local persistence, no external service dependency |
| Fusion | Reciprocal Rank Fusion (RRF) | Combines dense + sparse rankings without needing score normalization |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Chosen over LLM-as-judge after a head-to-head test showed it correctly ranked the most relevant chunks where the LLM judge did not (see Findings) |
| Generation / judging | Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) | Fast inference; originally built on `llama-3.3-70b-versatile` and `llama-3.1-8b-instant`, migrated after Groq deprecated both mid-project |
| API | FastAPI | Async-friendly, auto-generated docs, standard for this kind of service |
| UI | Streamlit | Fast to build, sufficient for a portfolio-grade dashboard |

## Corpus

A synthetic 16-section "Smart Manufacturing Information Platform" document, deliberately duplicated across all four supported formats (`.txt`, `.md`, `.pdf`, `.html`) to stress-test format-specific parsing and cross-format deduplication.

## Eval results

30-question golden dataset across four categories (simple lookup, multi-hop synthesis, unanswerable, ambiguous), scored on retrieval relevance, citation accuracy (fraction of claims verified as supported), and LLM-judged correctness against a hand-written reference answer.

| Category | N | Retrieval | Citation Accuracy | Correctness |
|---|---|---|---|---|
| Simple | 10 | 1.00 | 0.80 | 10.0 / 10 |
| Multi-hop | 8 | 1.00 | 0.61 | 10.0 / 10 |
| Unanswerable | 6 | n/a | n/a | 10.0 / 10 |
| Ambiguous | 6 | 0.75 | 0.52 | 3.7 / 10 |

**The clearest trend:** citation accuracy still drops as question difficulty increases (0.80 → 0.61 on multi-hop), consistent with the model increasingly stating connections as fact that the source material doesn't explicitly support — the exact failure mode citation verification is designed to catch. Two of the three lowest-scoring multi-hop claims involve the model correctly synthesizing two facts the source states separately, then being marked "partial" rather than "supported" for the bridging inference itself, which is arguably the verifier working as intended on a category that inherently requires synthesis.

**Unanswerable questions score a clean 10/10** — the system never fabricated an answer when the corpus genuinely didn't contain one, across all 6 test cases.

**Ambiguous questions show real run-to-run variance, not just noise.** An earlier run scored this category 8.5/10; this run scored 3.7/10, on the identical prompt and pipeline at `temperature=0`. Inspecting individual cases confirmed the drop reflects genuine output variance, not a scoring bug: on this run, the model answered two ambiguous questions with unhedged confidence it shouldn't have had (e.g. flatly claiming real-time capability the source never states, and prescribing a "most effective" chunking strategy when the source doesn't recommend one). This is a legitimate finding about hosted-LLM non-determinism, not an error to hide — even "deterministic" temperature-0 settings don't guarantee identical hedging behavior across separate API calls to the same model.

## Key findings

**Cross-encoder reranking beats LLM-as-judge, with hard evidence, not just intuition.** On the query *"does the system save money by preventing downtime,"* RRF ranked the two most relevant chunks (predictive maintenance, downtime metrics) at positions #2 and #9 of 20 candidates. The LLM-as-judge reranker excluded both from its final top-5, favoring more general-sounding chunks instead. The cross-encoder, tested side-by-side on the identical candidate list, ranked the maintenance chunk #1 and the downtime-metrics chunk #2. Both rerankers remain in `src/reranker.py` for comparison.

**Chunk granularity directly drives cross-format deduplication effectiveness.** Early in the build, deduplication caught only 2 of 24 duplicate chunks across formats. After fixing heading detection in the HTML and TXT loaders (so all four formats split into comparably-sized sections instead of one giant blob per file), dedup caught 48 of 71 — a measured, not assumed, relationship between chunking consistency and dedup quality.

**Truncation bugs cost real accuracy, twice, in predictable ways.** Both the generation prompt (chunk text truncated to 800 characters) and the citation verifier (600 characters) silently cut off relevant content mid-sentence in two separate real test cases — once causing an incomplete answer (a metrics list cut short at item 1 of 7), once causing a fully-correct claim to be wrongly marked "partial" (a source's mention of "barcode readers" fell 12 characters past the cutoff). Both were diagnosed by directly checking the character offset of the missing text against the truncation limit, then fixed by raising both limits to 1500.

**A silent parsing bug can hide behind a plausible-looking metric.** Mid-project, Groq deprecated the original generation model; the replacement occasionally formats citations with full-width brackets (`【n】`) instead of the ASCII `[n]` the prompt requests. The citation-verification regex only matched ASCII brackets, so affected answers silently produced zero extracted claims — not an error, just an empty result that looked like "nothing to verify" rather than "verification failed to run." This deflated one multi-hop question's citation-accuracy score to 0.0 for reasons entirely unrelated to answer quality, discovered only by manually inspecting a suspiciously low individual score rather than trusting the aggregate number.

**A fixed refusal-phrase list is a fragile way to detect "the model declined to answer."** The original not-found detector checked the generated answer against a list of expected refusal phrases (`"not enough information"`, `"cannot answer"`, etc.). When the model phrased a legitimate decline differently — `"do not specify"` instead of a listed phrase — detection silently failed, the pipeline treated a correct refusal as an attempted answer, and the scoring logic marked a genuinely correct response as entirely wrong. Fixed by replacing the phrase list with a direct LLM judgment call, though the first version of that fix had its own failure mode: the classifier initially misjudged a decline as "attempted" because the answer described surrounding context before stating the specific fact was missing. Tightening the classifier's prompt to explicitly address that case fixed it — a reminder that even a "smarter" LLM-based check needs the same care in prompt design as any other part of the pipeline.

## Known limitations (honest, not hidden)

- **Model outputs aren't perfectly reproducible even at `temperature=0`.** Re-running the identical eval on the identical pipeline produced meaningfully different correctness scores on the "ambiguous" category between two runs (8.5 vs 3.7 out of 10) — the underlying hosted model's hedging behavior varied between calls. Numbers reported here reflect one specific run, not a guaranteed stable baseline.
- **API index state is in-memory per process** — restarting the FastAPI server loses the BM25 index and chunk references, requiring a fresh `/v1/ingest` call. ChromaDB's data itself persists to disk; only the Python-side references are lost.
- **Sentence-splitting for citation verification uses a regex** on `. ! ?`, which mis-splits on numbered lists (e.g. `1.`, `2.`) — discovered when a model swap changed answer formatting from prose to markdown lists. Fixed by constraining the generation prompt to prose output rather than making the regex list-aware, since prose citations are also easier for a human reader to audit.
- **BM25 has no incremental update path** — `add_documents()` supports incremental *embedding* (only new chunks get re-embedded and deduplicated against the existing index), but BM25 itself is always rebuilt from the full corpus on every ingest, since `rank_bm25` has no append API.
- **PDF heading detection uses hard-coded font-size thresholds** (18pt bold = title, 14pt bold = section), tuned to this specific corpus's PDF. A more robust version would compute thresholds relative to the document's own body-text size rather than fixed absolute values.
- **Chunk text truncation (1500 chars)** still exists in both generation and verification prompts — raised from the original limits after two real bugs, but an unusually long chunk could still be cut off. No chunk in the current corpus exceeds this, but it isn't dynamically checked.
- **Multi-page PDF sections rely on state carried across page boundaries** in `header_based_chunk()` — correct for this corpus, but assumes documents are processed in page order, which holds for the current loader but isn't independently validated.

## Setup

```bash
git clone <repo-url>
cd rag-hybrid-search
pip install -r requirements.txt
```

Create a `.env` file in the project root:
```
GROQ_API_KEY=your_key_here
```

### Run via notebook
Open `notebooks/pro1.ipynb`, run all cells top to bottom.

### Run via API + dashboard
Two terminals:
```bash
# Terminal 1
uvicorn api:app --reload

# Terminal 2
streamlit run app.py
```
Visit `http://localhost:8501`, click "Rebuild full index" in the sidebar, then ask a question.

## Repo structure

```
rag-hybrid-search/
├── api.py                  # FastAPI service
├── app.py                  # Streamlit dashboard
├── requirements.txt
├── data/
│   └── sample_docs/        # corpus: same content, 4 formats
├── src/
│   ├── loaders.py          # multi-format document loading + heading detection
│   ├── chunkers.py         # fixed-size, header-based, semantic chunking strategies
│   ├── indexing.py         # ChromaDB + BM25 indexing, retrieval, RRF fusion
│   ├── reranker.py         # cross-encoder + LLM-as-judge reranking
│   ├── generation.py       # grounded answer generation with inline citations
│   ├── verification.py     # per-claim citation verification
│   ├── pipeline.py         # orchestrates generation + verification + confidence scoring
│   ├── eval.py              # golden-dataset eval harness
│   └── groq_utils.py       # retry/backoff wrapper for Groq API calls
├── tests/
│   ├── golden_dataset.json # 30-question eval set
│   └── eval_results.json   # latest eval run output
└── notebooks/
    └── pro1.ipynb
```

## Roadmap

- [ ] Demo recording
- [ ] Investigate multi-hop's lower citation accuracy (0.60) — likely candidate for a dedicated prompt adjustment for multi-source synthesis claims
