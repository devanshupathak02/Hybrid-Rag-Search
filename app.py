import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Hybrid Search", layout="wide")
st.title("RAG Hybrid Search")
st.caption("Dense + sparse retrieval, cross-encoder reranking, grounded generation with citation verification.")

CONFIDENCE_COLORS = {
    "high": "🟢",
    "medium": "🟡",
    "low": "🟠",
    "not_applicable": "⚪",
}

with st.sidebar:
    st.header("Index")
    st.caption("The index resets every time the API server restarts — rebuild it here first if you get an 'Index not built yet' error.")

    if st.button("Rebuild full index", type="primary"):
        with st.spinner("Rebuilding from data/sample_docs/..."):
            try:
                resp = requests.post(f"{API_URL}/v1/ingest", timeout=120)
                resp.raise_for_status()
                data = resp.json()
                st.success(f"Rebuilt: {data['total_chunks_before_dedup']} chunks -> {data['total_chunks_after_dedup']} after dedup")
            except requests.exceptions.RequestException as e:
                st.error(f"Ingest failed: {e}")

    st.divider()
    st.subheader("Add documents")
    uploaded_files = st.file_uploader("Upload .txt/.md/.pdf/.html", accept_multiple_files=True)
    if uploaded_files and st.button("Add to index"):
        with st.spinner("Adding new documents..."):
            try:
                files = [("files", (f.name, f.getvalue())) for f in uploaded_files]
                resp = requests.post(f"{API_URL}/v1/ingest", files=files, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                st.success(f"Added {len(data['uploaded_files'])} file(s). Total indexed chunks: {data['total_indexed_chunks']}")
            except requests.exceptions.RequestException as e:
                st.error(f"Upload failed: {e}")

    st.divider()
    with st.expander("Retrieval settings"):
        top_k_retrieve = st.slider("Candidates per method (dense/sparse)", 5, 20, 10)
        top_k_rerank = st.slider("Final results after rerank", 1, 10, 5)

query = st.text_input("Ask a question about the indexed documents:")

if st.button("Ask", type="primary") and query:
    with st.spinner("Retrieving, reranking, generating, verifying..."):
        try:
            resp = requests.post(
                f"{API_URL}/v1/ask",
                json={"query": query, "top_k_retrieve": top_k_retrieve, "top_k_rerank": top_k_rerank},
                timeout=120,
            )
            resp.raise_for_status()
            result = resp.json()

            confidence = result["confidence"]
            st.markdown(f"### {CONFIDENCE_COLORS.get(confidence, '')} Confidence: `{confidence}`")
            st.markdown(result["answer"])

            if result.get("verification") and result["verification"]["claims"]:
                st.subheader("Citation verification")
                for c in result["verification"]["claims"]:
                    verdict = c["verdict"]
                    icon = {"supported": "✅", "partial": "⚠️", "unsupported": "❌"}.get(verdict, "")
                    with st.expander(f"{icon} {verdict.upper()} — {c['claim'][:80]}..."):
                        st.write("**Claim:**", c["claim"])
                        st.write("**Reason:**", c["reason"])

            st.subheader("Sources used")
            for i, src in enumerate(result["sources"], start=1):
                meta = src.get("metadata", {})
                with st.expander(f"[{i}] {meta.get('source', 'unknown')} — {meta.get('section', '')}"):
                    st.text(src["text"])

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 400:
                st.warning("Index not built yet — click 'Rebuild full index' in the sidebar first.")
            else:
                st.error(f"API error: {e}")
        except requests.exceptions.RequestException as e:
            st.error(f"Could not reach the API. Is `uvicorn api:app --reload` running? ({e})")