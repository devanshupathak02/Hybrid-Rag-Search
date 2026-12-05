import re
import json
from src.indexing import dense_retrieve, sparse_retrieve, reciprocal_rank_fusion
from src.reranker import cross_encoder_rerank
from src.pipeline import answer_with_confidence
from src.generation import client  
from src.groq_utils import call_with_retry

def section_number(text):
    """Extracts leading section number ('4.') so matching works regardless of
    casing differences across loaders (txt=UPPERCASE, md/html=Title Case)."""
    if not text:
        return None
    m = re.match(r"^\s*(\d+)\.", text)
    return m.group(1) if m else None


def retrieval_relevance(retrieved_chunks, expected_sections):
    """Fraction of expected sections that appear somewhere in the retrieved chunks.
    Returns None if expected_sections is empty (nothing to check against)."""
    if not expected_sections:
        return None
    expected_nums = {section_number(s) for s in expected_sections}
    retrieved_nums = {section_number(c.get("metadata", {}).get("section", "")) for c in retrieved_chunks}
    retrieved_nums |= {section_number(c.get("section", "")) for c in retrieved_chunks}
    hit = expected_nums & retrieved_nums
    return len(hit) / len(expected_nums)


def judge_correctness(question, generated_answer, reference_answer, model="openai/gpt-oss-20b"):
    """LLM-judged semantic match between generated and reference answer, 0-10 scale."""
    prompt = f"""Question: {question}

Reference answer (ground truth): {reference_answer}

Generated answer: {generated_answer}

Score how well the generated answer matches the reference answer in meaning, on a 0-10 scale
(10 = fully matches the key facts, 0 = completely wrong or missing).
Respond ONLY with a single integer 0-10, nothing else."""
    response = call_with_retry(lambda: client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": prompt}],
    temperature=0,
    ))
    raw = response.choices[0].message.content.strip()
    try:
        return int(re.search(r"\d+", raw).group())
    except (AttributeError, ValueError):
        return None


def run_eval(golden_dataset, bm25, indexed_chunks, top_k_retrieve=10, top_k_rerank=5):
    results = []
    for item in golden_dataset:
        query = item["question"]
        category = item["category"]

        dense = dense_retrieve(query, top_k=top_k_retrieve)
        sparse = sparse_retrieve(query, bm25, indexed_chunks, top_k=top_k_retrieve)
        top20 = reciprocal_rank_fusion(dense, sparse)[:20]
        top5 = cross_encoder_rerank(query, top20, top_k=top_k_rerank)

        retrieval_score = retrieval_relevance(top5, item["expected_sections"])

        pipeline_result = answer_with_confidence(query, top5)
        answer = pipeline_result["answer"]
        confidence = pipeline_result["confidence"]

        # citation accuracy / faithfulness: fraction of claims verified as supported
        if pipeline_result["verification"]:
            claims = pipeline_result["verification"]["claims"]
            citation_accuracy = (sum(1 for c in claims if c["verdict"] == "supported") / len(claims)) if claims else None
        else:
            citation_accuracy = None

        # correctness scoring differs for unanswerable: success = correctly declining
        if category == "unanswerable":
            correctness = 10 if confidence == "not_applicable" else 0
        else:
            correctness = judge_correctness(query, answer, item["reference_answer"])

        results.append({
            "id": item["id"],
            "category": category,
            "question": query,
            "answer": answer,
            "confidence": confidence,
            "retrieval_relevance": retrieval_score,
            "citation_accuracy": citation_accuracy,
            "correctness": correctness,
        })
    return results