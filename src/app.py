from flask import Flask, render_template, request
from src.cli import load_indexes
from src.fusion import fuse_scores, rrf_fuse
import os
from pathlib import Path
import time
from src.utils import load_corpus
from src.snippets import highlight, make_snippet
from src.rerank import Reranker

# Resolve template and static folders relative to the repository root so Jinja can find files
repo_root = str(Path(__file__).resolve().parent.parent)
template_dir = os.path.join(repo_root, 'templates')
static_dir = os.path.join(repo_root, 'static')
app = Flask(__name__, template_folder=template_dir, static_folder=static_dir, static_url_path='/static')

INDEX_DIR = os.path.join(repo_root, 'indexes')
bm25 = None
dense = None
corpus_documents = {}
reranker = None

# Same settings as src/evaluate.py, so the UI matches the benchmark
DEPTH = 100
RERANK_DEPTH = 50

def load():
    """Load indexes and original documents."""
    global bm25, dense, corpus_documents, reranker

    bm25, dense = load_indexes(INDEX_DIR)
    reranker = Reranker()

    corpus_path = os.path.join(repo_root, 'data', 'corpus.txt')

    if os.path.exists(corpus_path):
        doc_ids, texts = load_corpus(corpus_path)
        corpus_documents = dict(zip(doc_ids, texts))
    else:
        corpus_documents = {}
        print(f"Warning: Corpus file not found: {corpus_path}")


load()  # runs once at import, before any request


@app.route('/', methods=['GET', 'POST'])
def home():
  query = ''
  alpha = 0.2  # best value on the SciFact train split
  topk = 20
  method = 'weighted'
  bm25_results = []
  dense_results = []
  fused_results = []
  timings = {'bm25': None, 'dense': None, 'fusion': None, 'rerank': None}

  if request.method == 'POST':
    query = request.form.get('query', '')
    alpha = float(request.form.get('alpha', '0.2'))
    topk = int(request.form.get('topk', '20'))
    method = request.form.get('method', 'weighted')

    t0 = time.time()
    bm25_results = bm25.retrieve(query, topk=DEPTH)
    timings['bm25'] = time.time() - t0

    t0 = time.time()
    dense_results = dense.retrieve(query, topk=DEPTH)
    timings['dense'] = time.time() - t0

    t0 = time.time()
    if method in ('rrf', 'rerank'):
      fused_results = rrf_fuse(bm25_results, dense_results)
    else:
      fused_results = fuse_scores(bm25_results, dense_results, alpha=alpha)
    timings['fusion'] = time.time() - t0

    if method == 'rerank':
      t0 = time.time()
      fused_results = reranker.rerank(query, fused_results, corpus_documents, RERANK_DEPTH)
      timings['rerank'] = time.time() - t0

    fused_results = fused_results[:topk]

  snippets = {doc_id: make_snippet(corpus_documents.get(doc_id, ''), query)
              for doc_id, _ in fused_results}

  return render_template('index.html',
               snippets=snippets,
               query=query,
               alpha=alpha,
               topk=topk,
               method=method,
               bm25_results=bm25_results,
               dense_results=dense_results,
               fused_results=fused_results,
               timings=timings)

@app.route('/document/<path:doc_id>')
def view_document(doc_id):
    document_text = corpus_documents.get(doc_id)

    if document_text is None:
        return "Document not found in corpus.", 404

    query = request.args.get('q', '')

    return render_template(
        'document.html',
        doc_id=doc_id,
        document_text=document_text,
        doc_text=document_text,
        highlighted_text=highlight(document_text, query),
        query=query
    )


if __name__ == '__main__':
  app.run(debug=True)