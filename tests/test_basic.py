from src.utils import load_corpus
from src.lexical import BM25Lexical
from src.neural import DenseRetriever


def test_basic_retrieval(tmp_path):
    # create tiny corpus
    path = tmp_path / 'corpus.txt'
    texts = ["the cat sits on the mat", "a quick brown fox", "a cat is playing", "dogs and cats"]
    with open(path, 'w', encoding='utf-8') as f:
        for t in texts:
            f.write(t + '\n')

    doc_ids, texts = load_corpus(str(path))
    bm25 = BM25Lexical()
    bm25.index(doc_ids, texts)
    res = bm25.retrieve('cat', topk=3)
    assert len(res) >= 1

    dense = DenseRetriever()
    dense.index(doc_ids, texts)
    dres = dense.retrieve('cat', topk=3)
    assert len(dres) >= 1
