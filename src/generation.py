import os
from dotenv import load_dotenv
from groq import Groq
from src.groq_utils import call_with_retry

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])


def generate_answer(query, chunks, model="openai/gpt-oss-120b"):
    """
    chunks: top-k reranked chunks (list of dicts with 'text' key)
    Returns dict: {"answer": str, "sources": chunks} — sources kept alongside
    so the numbered [n] citations in the answer can be traced back to the
    actual chunk text/metadata for verification later.
    """
    numbered = "\n\n".join(f"[{i+1}] {c['text'][:1500]}" for i, c in enumerate(chunks))

    prompt = f"""Answer the question using ONLY the numbered sources below.

Citation rules (follow strictly):
- Write your answer as plain prose sentences, not a numbered or bulleted list. Even if the source content is organized as a list, express it in flowing sentences.
- Cite a source with [n] immediately after the specific claim it supports — not at the end of a sentence that combines multiple ideas.
- Each [n] must point to a source that directly and specifically supports the claim right before it. Do not cite a source just because it's topically related.
- Never cite more than 2 sources for a single claim. If you find yourself citing 3+ sources together, that means the claim is too vague — break it into specific claims instead, or drop it.
- Do not write a closing/summary sentence that cites all sources together. If you have nothing more to add, stop instead.
- If the sources do not contain enough information to answer the question, say so clearly and stop. Do not pad the answer with a generic disclaimer citing everything.

Question: {query}

Sources:
{numbered}

Answer:"""

    response = call_with_retry(lambda: client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    ))

    return {
        "answer": response.choices[0].message.content.strip(),
        "sources": chunks,
    }