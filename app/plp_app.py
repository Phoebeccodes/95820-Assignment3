import os, sys
import json, datetime as dt
import streamlit as st

st.set_page_config(page_title="PLP — Philosophy of Consciousness", layout="wide")

# Ensure repo root is importable
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rag.pipeline import RAGPipeline  # ← import AFTER sys.path is set

def complete_sentence(text, max_chars=1200):
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_period = cut.rfind('.')
    if last_period != -1:
        return cut[:last_period+1]
    return cut + "…"

st.title("Personal Learning Portal (PLP) — The Philosophy of Consciousness")
st.caption("Ask about consciousness theories, NCCs, thought experiments, and AI consciousness.")

repo_root = os.path.dirname(os.path.dirname(__file__))
pipe = RAGPipeline(repo_root)
status = st.empty()
try:
    pipe.build(os.path.join(repo_root, "data", "corpus.csv"))
    status.success("Index ready.")
except Exception as e:
    status.error(str(e))

col1, col2 = st.columns([2, 1])
with col1:
    query = st.text_input(
        "Your question:",
        placeholder="What’s the difference between the easy and hard problems of consciousness?"
    )
    k = st.slider("Top-K retrieval", 3, 10, 5)
    if st.button("Ask", type="primary") and query.strip():
        out = pipe.ask(query, k=k)
        st.subheader("Answer")
        answer_text = complete_sentence(out["answer"], max_chars=2000)
        st.write(answer_text)

        st.subheader("Citations")
        for c in out["citations"]:
            st.write(f"- **{c['doc_id']}** — {c['title']} ({c['source']}) — score={c['score']}")
        st.caption(f"Support score (proxy): {out['support_score']:.3f}")

        # Save log
        log_dir = os.path.join(repo_root, "evaluation")
        os.makedirs(log_dir, exist_ok=True)
        ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        with open(os.path.join(log_dir, f"log_{ts}.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

with col2:
    st.subheader("Progress Tracker")
    qfile = os.path.join(repo_root, "data", "questions.jsonl")
    ofile = os.path.join(repo_root, "data", "objectives.jsonl")
    qs  = [json.loads(x) for x in open(qfile, encoding="utf-8").read().splitlines()]  if os.path.exists(qfile) else []
    os_ = [json.loads(x) for x in open(ofile, encoding="utf-8").read().splitlines()]  if os.path.exists(ofile) else []
    for o in os_:
        st.checkbox(o["objective"], key=o["oid"])
    st.subheader("Feedback")
    st.text_area("Did this help you learn? Why/why not?", "")