import os
import json
from dotenv import load_dotenv
from groq import Groq
from src.groq_utils import call_with_retry
from sentence_transformers import CrossEncoder

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])

# loaded once at import time, reused across calls
cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def llm_rerank(query, candidates, top_k=5, model="openai/gpt-oss-120b"):
    """
    candidates: list of dicts with 'text' key (RRF fusion output, top ~20)
    Returns top_k candidates reranked by LLM relevance score.
    """
    numbered = "\n\n".join(f"[{i}] {c['text'][:500]}" for i, c in enumerate(candidates))
    prompt = f"""Query: {query}
Below are {len(candidates)} candidate text chunks, numbered [0] to [{len(candidates)-1}].
Score each chunk's relevance to the query on a 0-10 scale (10 = directly answers query, 0 = irrelevant).
Chunks:
{numbered}
Respond ONLY with valid JSON, no other text, in this exact format:
{{"scores": [{{"index": 0, "score": 7}}, {{"index": 1, "score": 3}}]}}
"""
    response = call_with_retry(lambda: client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": prompt}],
    temperature=0,
    ))
    raw = response.choices[0].message.content.strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    parsed = json.loads(raw)
    scored = []
    for item in parsed["scores"]:
        idx = item["index"]
        scored.append({**candidates[idx], "llm_score": item["score"]})
    scored.sort(key=lambda x: x["llm_score"], reverse=True)
    return scored[:top_k]


def cross_encoder_rerank(query, candidates, top_k=5):
    """
    candidates: list of dicts with 'text' key (RRF fusion output, top ~20)
    Returns top_k candidates reranked by cross-encoder relevance score.
    Uses ms-marco-MiniLM-L-6-v2, trained specifically on query-passage relevance
    (MS MARCO), unlike llm_rerank's general-purpose LLM judgment.
    """
    pairs = [[query, c["text"]] for c in candidates]
    scores = cross_encoder_model.predict(pairs)
    scored = [{**c, "cross_encoder_score": float(s)} for c, s in zip(candidates, scores)]
    scored.sort(key=lambda x: x["cross_encoder_score"], reverse=True)
    return scored[:top_k]