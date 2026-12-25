from typing import List, Tuple, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


class DenseRetriever:
    """Dense retriever using SentenceTransformer embeddings and FAISS.

    Usage:
        dr = DenseRetriever('all-MiniLM-L6-v2')
        dr.index(doc_ids, texts)
        dr.retrieve('query', topk=5)
    """

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', normalize: bool = True):
        self.model = SentenceTransformer(model_name)
        self.normalize = normalize
        self.faiss_index = None
        self.doc_ids = None
        self.embeddings = None

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        emb = self.model.encode(texts, batch_size=batch_size, show_progress_bar=False)
        emb = np.array(emb, dtype='float32')
        if self.normalize:
            # normalize to unit length
            faiss.normalize_L2(emb)
        return emb

    def build_index(self, doc_ids: List[str], texts: List[str], use_gpu: bool = False):
        """Build the FAISS index from doc texts."""
        emb = self.encode(texts)
        self.embeddings = emb
        self.doc_ids = doc_ids
        d = emb.shape[1]
        self.faiss_index = faiss.IndexFlatIP(d) if self.normalize else faiss.IndexFlatL2(d)
        self.faiss_index.add(emb)

    # Backwards-compatible alias
    def index(self, doc_ids: List[str], texts: List[str], use_gpu: bool = False):
        """Alias for build_index to preserve older API."""
        return self.build_index(doc_ids, texts, use_gpu=use_gpu)

    def retrieve(self, query: str, topk: int = 10) -> List[Tuple[str, float]]:
        if self.faiss_index is None:
            raise RuntimeError("Dense index not built")
        q_emb = self.encode([query])
        scores, idxs = self.faiss_index.search(q_emb, topk)
        res = []
        for s, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            res.append((self.doc_ids[i], float(s)))
        return res

    def save(self, path_index: str, path_meta: str):
        if self.faiss_index is None:
            raise RuntimeError("No FAISS index to save")
        faiss.write_index(self.faiss_index, path_index)
        import json
        with open(path_meta, 'w', encoding='utf-8') as f:
            json.dump(self.doc_ids, f)

    def load(self, path_index: str, path_meta: str):
        self.faiss_index = faiss.read_index(path_index)
        import json
        with open(path_meta, 'r', encoding='utf-8') as f:
            self.doc_ids = json.load(f)
