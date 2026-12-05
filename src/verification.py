import os
import re
import json
from dotenv import load_dotenv
from groq import Groq
from src.groq_utils import call_with_retry

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])


def verify_citations(answer, sources, model="openai/gpt-oss-20b"):
    """
    answer: the generated answer text (from generate_answer())
    sources: the same chunks list passed into generate_answer() — indices
             must match the [n] numbering used in the answer.
    Returns: {"claims": [...], "all_supported": bool}
    Each claim: {"claim": str, "citations": [n,...], "verdict": "supported"|"partial"|"unsupported", "reason": str}
    """
    # deterministic extraction: split into sentences, pull citation numbers per sentence
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    claims = []
    for sent in sentences:
        nums = [int(n) for n in re.findall(r'[\[【](\d+)[\]】]', sent)]
        if nums:
            claims.append({"claim": sent.strip(), "citations": nums})

    if not claims:
        return {"claims": [], "all_supported": True}

    blocks = []
    for i, c in enumerate(claims):
        src_texts = "\n".join(
            f"[{n}] {sources[n-1]['text'][:1500]}"
            for n in c["citations"] if n - 1 < len(sources)
        )
        blocks.append(f'Claim {i}: "{c["claim"]}"\nCited source(s):\n{src_texts}')

    prompt = f"""For each claim below, judge whether the cited source(s) actually support it.

Verdicts:
- "supported": the source directly states this
- "partial": the source implies this or supports part of it, but the claim adds an inference or connection the source doesn't state
- "unsupported": the source does not support this claim at all

{chr(10).join(blocks)}

Respond ONLY with valid JSON, no other text, in this exact format:
{{"verdicts": [{{"claim_index": 0, "verdict": "supported", "reason": "short reason"}}]}}
"""
    response = call_with_retry(lambda: client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": prompt}],
    temperature=0,
    ))
    raw = response.choices[0].message.content.strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    parsed = json.loads(raw)

    results = []
    for v in parsed["verdicts"]:
        idx = v["claim_index"]
        results.append({**claims[idx], "verdict": v["verdict"], "reason": v.get("reason", "")})

    all_supported = all(r["verdict"] == "supported" for r in results)
    return {"claims": results, "all_supported": all_supported}