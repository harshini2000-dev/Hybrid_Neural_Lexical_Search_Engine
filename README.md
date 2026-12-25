# 🔎 Echo: Hybrid Neural-Lexical Search Engine

Search scientific abstracts by **keywords** and **meaning** at the same time. Echo combines BM25 lexical retrieval with dense neural retrieval, then optionally reranks the results with a cross-encoder.

**▶ Live demo : <https://echo-hybrid-search-engine.streamlit.app/>**

## ✨ Features

- **Three search methods:** weighted score fusion, Reciprocal Rank Fusion (RRF), and RRF with cross-encoder reranking
- **Highlighted snippets** showing where query words match
- **Method comparison:** BM25, dense and fused rankings side by side
- **Step timings** for retrieval, fusion and reranking
- **Two interfaces:** Streamlit and Flask
- **Evaluation script** with an α sweep on BEIR datasets

## ⚙️ How it works

```
                 ┌─► BM25 (top 100) ──────────┐
query ───────────┤                            ├─► fusion ─► rerank top 50 (optional) ─► results
                 └─► Dense + FAISS (top 100) ─┘
```

| Stage | Implementation |
|---|---|
| Lexical retrieval | `rank-bm25` (BM25Okapi) |
| Dense retrieval | `all-MiniLM-L6-v2` embeddings, FAISS inner-product index |
| Weighted fusion | α × BM25 + (1 − α) × dense, after min-max normalization |
| RRF | Sum of 1 / (60 + rank) over both rankings |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

## 📊 Results

BEIR **SciFact**: 5,183 documents, 300 test queries. α was chosen on the train split.

| Method | NDCG@10 | MRR | P@10 | R@10 | R@100 |
|---|---|---|---|---|---|
| BM25 | 0.5597 | 0.5290 | 0.0763 | 0.6862 | 0.7929 |
| Dense | 0.6451 | 0.6110 | 0.0883 | 0.7833 | 0.9250 |
| Weighted (α = 0.2) | 0.6660 | 0.6363 | 0.0893 | 0.7906 | 0.9250 |
| RRF | 0.6374 | 0.6129 | 0.0850 | 0.7588 | 0.9287 |
| **RRF + rerank top 50** | **0.6915** | **0.6652** | **0.0920** | **0.8172** | **0.9287** |

Reranking improves NDCG@10 by **23.5% over BM25** and **7.2% over dense retrieval**. The trade-off is speed, since the cross-encoder is by far the slowest step on a CPU.

## 🚀 Getting started

```bash
git clone https://github.com/harshini2000-dev/Hybrid_Neural_Lexical_Search_Engine.git
cd Hybrid_Neural_Lexical_Search_Engine
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Build the indexes (downloads SciFact and the embedding model):

```bash
python -m src.cli --build --beir scifact
```

Run all commands from the repository root.

| Task | Command |
|---|---|
| Streamlit app | `streamlit run src/streamlit_app.py` |
| Flask app | `python -m src.flask_app` |
| Command-line query | `python -m src.cli --query "vitamin D deficiency"` |
| Evaluation | `python -m src.evaluate --dataset scifact` |

Evaluation tables and the α sweep plot are saved to `results/`.

## 📁 Project structure

```
src/
  flask_app.py        Flask app
  streamlit_app.py    Streamlit app
  cli.py              Index building and command-line search
  lexical.py          BM25 retriever
  neural.py           Dense retriever (FAISS)
  fusion.py           Weighted fusion and RRF
  rerank.py           Cross-encoder reranker
  snippets.py         Snippets and highlighting
  evaluate.py         Method comparison and α sweep
  data_loader.py      BEIR dataset loading
  utils.py            Corpus loading
templates/            Flask HTML pages
static/               CSS and images
requirements.txt
```

## 👥 Team

Built for **CS 547 Information Retrieval** by Sai Harshini Pasupuleti, Kumar Srinivas Bobba.
