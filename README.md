# Hybrid Neural–Lexical Search Engine (Prototype)

This repository contains a minimal Python prototype for a hybrid retrieval system that fuses BM25 (lexical) and dense (neural) retrieval using score fusion. It aims to be an extendable starting point for experiments (MS MARCO / BEIR / learning-to-rank fusion, latency studies, etc.).

Quick features:
- BM25 (rank_bm25) lexical retriever
- Dense retriever using `sentence-transformers` and FAISS
- Score fusion (weighted linear combination with normalization)
- CLI and minimal Flask demo
- Small automated test

Requirements and install (Windows PowerShell):

1) Create and activate a venv (PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2) Install pip requirements:

```powershell
pip install -r requirements.txt
```

Note: For production-scale BM25 with Pyserini you need Java and to install `pyserini` separately. This prototype uses `rank_bm25` for ease of setup.

Basic usage (toy demo):

1) Prepare a corpus file (one document per line) or a TSV with `docid\ttext`.
2) Build indexes and query with the CLI:

```powershell
python -m src.cli --build --corpus data/corpus.txt
python -m src.cli --query "your query here" --topk 5
```

3) Run the Flask demo:

```powershell
python -m src.app
# then open http://127.0.0.1:5000
```

Extending to MS MARCO / BEIR:
- Use the evaluation scripts in `src` as starting points. For large datasets you will want to write streaming indexers, shard FAISS indices, and use GPU for encoding.

License: MIT
