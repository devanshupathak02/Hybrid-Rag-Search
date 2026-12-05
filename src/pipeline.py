import re
from src.generation import generate_answer, client
from src.verification import verify_citations
from src.groq_utils import call_with_retry


def _detect_not_found(answer, model="openai/gpt-oss-20b"):
    """Asks the model directly whether the answer actually attempts to answer
    the question or declines due to insufficient source information -- more
    robust than matching a fixed list of refusal phrases, which missed real
    declines phrased differently (e.g. 'do not specify' vs 'not enough information')."""
    prompt = f"""An answer counts as DECLINED if it states that the source material does not contain the specific information needed to answer the question -- even if it also describes related context, background, or what the sources DO cover before saying so.

An answer counts as ATTEMPTED only if it actually provides the specific fact, figure, or information the question is asking for.

Answer: {answer}

Respond with exactly one word: ATTEMPTED or DECLINED."""
    response = call_with_retry(lambda: client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    ))
    verdict = response.choices[0].message.content.strip().upper()
    return "DECLINED" in verdict


def answer_with_confidence(query, chunks):
    """
    Full grounded-QA pipeline: generate -> detect not-found -> verify -> score confidence.
    Returns: {"answer", "sources", "confidence", "verification"}
    confidence: "not_applicable" (no answer given) | "high" | "medium" | "low"
    """
    result = generate_answer(query, chunks)
    answer = result["answer"]

    is_not_found = _detect_not_found(answer)
    if is_not_found:
        return {
            "answer": answer,
            "sources": result["sources"],
            "confidence": "not_applicable",
            "verification": None,
        }

    verification = verify_citations(answer, result["sources"])
    claims = verification["claims"]

    if not claims:
        confidence = "low"
    else:
        supported = sum(1 for c in claims if c["verdict"] == "supported")
        ratio = supported / len(claims)
        if ratio == 1.0:
            confidence = "high"
        elif ratio >= 0.5:
            confidence = "medium"
        else:
            confidence = "low"

    return {
        "answer": answer,
        "sources": result["sources"],
        "confidence": confidence,
        "verification": verification,
    }