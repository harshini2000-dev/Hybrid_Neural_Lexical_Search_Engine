from typing import List, Tuple
from rank_bm25 import BM25Okapi


class BM25Lexical:
    """Simple BM25 wrapper using rank_bm25.

    Indexes a list of texts and returns top-k documents for a query.
    """

    def __init__(self):
        self.bm25 = None
        self.corpus = None
        self.doc_ids = None

    @staticmethod
    def _tokenize(text: str):
        return text.lower().split()

    def index(self, doc_ids: List[str], texts: List[str]):
        """Index the corpus texts."""
        tokenized = [self._tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)
        self.corpus = texts
        self.doc_ids = doc_ids

    def retrieve(self, query: str, topk: int = 10) -> List[Tuple[str, float]]:
        """Return list of (docid, score) sorted by score desc."""
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built")
        q_tok = self._tokenize(query)
        scores = self.bm25.get_scores(q_tok)
        scored = list(zip(self.doc_ids, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:topk]
