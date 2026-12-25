"""Streamlit front end for Echo. Run with: streamlit run streamlit_app.py"""
import sys
import time
from pathlib import Path

import streamlit as st

# Works whether this file sits in the repository root or in src/
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else HERE
sys.path.insert(0, str(ROOT))

from src.cli import build_from_beir, load_indexes
from src.fusion import fuse_scores, rrf_fuse
from src.rerank import Reranker
from src.snippets import highlight, make_snippet
from src.utils import load_corpus

INDEX_DIR = ROOT / "indexes"
CORPUS = ROOT / "data" / "corpus.txt"
# Same settings as src/evaluate.py, so the app matches the benchmark
DEPTH = 100
RERANK_DEPTH = 50
STYLE = ("<style>div{line-height:1.7;overflow-wrap:anywhere}"
         "mark{background:#ffe58a;color:#222;border-radius:3px;padding:0 2px}</style>")

st.set_page_config(page_title="Echo - Hybrid Search", page_icon="🔎")


@st.cache_resource(show_spinner="Loading models (the first start also builds the indexes)...")
def load():
    """Runs once per server process and is shared by all visitors."""
    needed = [INDEX_DIR / "bm25.pkl", INDEX_DIR / "faiss.index",
              INDEX_DIR / "dense_meta.json", CORPUS]
    if not all(p.exists() for p in needed):
        build_from_beir("scifact", str(INDEX_DIR), str(CORPUS))
    bm25, dense = load_indexes(str(INDEX_DIR))
    documents = dict(zip(*load_corpus(str(CORPUS))))
    return bm25, dense, Reranker(), documents


bm25, dense, reranker, documents = load()

st.title("Echo")
st.caption("Hybrid Neural–Lexical Search Engine · BEIR SciFact (scientific abstracts)")

with st.sidebar:
    method = st.selectbox("Method", ["Weighted", "RRF", "RRF + Rerank"], index=2)
    alpha = st.slider("Fusion α (0 = dense, 1 = BM25)", 0.0, 1.0, 0.2, 0.1,
                      disabled=method != "Weighted")
    topk = st.selectbox("Results", [5, 10, 20, 50], index=1)

query = st.text_input("Search", placeholder="Search corpus...").strip()
if not query:
    st.stop()

start = time.time()
lexical = bm25.retrieve(query, topk=DEPTH)
neural = dense.retrieve(query, topk=DEPTH)
if method == "Weighted":
    results = fuse_scores(lexical, neural, alpha=alpha)
else:
    results = rrf_fuse(lexical, neural)
if method == "RRF + Rerank":
    results = reranker.rerank(query, results, documents, RERANK_DEPTH)
results = results[:topk]
st.caption(f"Top {len(results)} documents in {time.time() - start:.2f}s")

top_tab, compare_tab = st.tabs(["Hybrid Results", "Compare Methods"])

with top_tab:
    for rank, (doc_id, score) in enumerate(results, 1):
        with st.container(border=True):
            st.markdown(f"**#{rank} · Document {doc_id}** · score {score:.4f}")
            text = documents.get(doc_id, "")
            st.html(f"{STYLE}<div>{make_snippet(text, query)}</div>")
            with st.expander("View document"):
                st.html(f"{STYLE}<div>{highlight(text, query)}</div>")

with compare_tab:
    columns = st.columns(3)
    for column, (name, ranked) in zip(columns, [("BM25", lexical), ("Dense", neural),
                                                (method, results)]):
        with column:
            st.subheader(name)
            st.dataframe([{"Document": d, "Score": round(s, 4)} for d, s in ranked[:topk]],
                         hide_index=True)