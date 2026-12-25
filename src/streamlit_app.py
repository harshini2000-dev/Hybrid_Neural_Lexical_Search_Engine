"""Streamlit front end for Echo. Run with: streamlit run streamlit_app.py"""
import sys
import time
from pathlib import Path

import streamlit as st
from markupsafe import escape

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
# Change the sizes and colors here
CSS = """<style>
html { font-size: 15px; }
.echo-title { font-size: 3.2rem; font-weight: 800; margin: 0;
  background: linear-gradient(90deg, #6366f1, #ec4899, #f59e0b);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.echo-sub { font-size: 1.15rem; opacity: 0.8; margin-bottom: 1rem; }
.echo-text { font-size: 1.1rem; line-height: 1.8; overflow-wrap: anywhere; }
.echo-text mark { background: #ffe58a; color: #222; border-radius: 3px; padding: 0 2px; }
.echo-head { display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
  border-left: 6px solid #6366f1; padding-left: 12px; }
.echo-rank { background: #6366f1; color: white; border-radius: 8px; padding: 2px 10px; font-weight: 700; }
.echo-doc { font-size: 1.25rem; font-weight: 700; }
.echo-score { background: #10b981; color: white; border-radius: 999px; padding: 2px 12px; font-size: 0.95rem; }
[data-testid="stSidebar"] { border-right: 4px solid #6366f1; }
.stTabs button p { font-size: 1.1rem; }
</style>"""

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

st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="echo-title">🔎 Echo</div>'
            '<div class="echo-sub">⚡ Hybrid Neural–Lexical Search Engine · 🔬 BEIR SciFact</div>',
            unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Settings")
    method = st.selectbox("🧠 Method", ["Weighted", "RRF", "RRF + Rerank"], index=0)
    alpha = st.slider("🎚️ Fusion α (0 = dense, 1 = BM25)", 0.0, 1.0, 0.2, 0.1,
                      disabled=method != "Weighted")
    topk = st.selectbox("📄 Results", [5, 10, 20, 50], index=1)

query = st.text_input("🔍 Search", placeholder="Search corpus...").strip()
if not query:
    st.stop()

timings = {}


def timed(label, function, *args, **kwargs):
    start = time.perf_counter()
    output = function(*args, **kwargs)
    timings[label] = time.perf_counter() - start
    return output


lexical = timed("BM25", bm25.retrieve, query, topk=DEPTH)
neural = timed("Dense", dense.retrieve, query, topk=DEPTH)
if method == "Weighted":
    results = timed("Fusion", fuse_scores, lexical, neural, alpha=alpha)
else:
    results = timed("Fusion", rrf_fuse, lexical, neural)
if method == "RRF + Rerank":
    results = timed("Rerank", reranker.rerank, query, results, documents, RERANK_DEPTH)
results = results[:topk]

for column, (label, seconds) in zip(st.columns(len(timings)), timings.items()):
    column.metric(f"⏱️ {label}", f"{seconds:.3f}s", border=True)
st.caption(f"Top {len(results)} documents")

top_tab, compare_tab = st.tabs(["🏆 Hybrid Results", "📊 Compare Methods"])

with top_tab:
    for rank, (doc_id, score) in enumerate(results, 1):
        with st.container(border=True):
            st.markdown(f'<div class="echo-head"><span class="echo-rank">#{rank}</span>'
                        f'<span class="echo-doc">📘 Document {escape(doc_id)}</span>'
                        f'<span class="echo-score">⭐ {score:.4f}</span></div>',
                        unsafe_allow_html=True)
            text = documents.get(doc_id, "")
            st.html(f'<div class="echo-text">{make_snippet(text, query)}</div>')
            with st.expander("📖 View document"):
                st.html(f'<div class="echo-text">{highlight(text, query)}</div>')

with compare_tab:
    columns = st.columns(3)
    for column, (name, ranked) in zip(columns, [("BM25", lexical), ("Dense", neural),
                                                (method, results)]):
        with column:
            icon = {"BM25": "📚", "Dense": "🧠"}.get(name, "🔀")
            st.subheader(f"{icon} {name}")
            st.dataframe([{"Document": d, "Score": round(s, 4)} for d, s in ranked[:topk]],
                         hide_index=True)