"""Cross-encoder reranking of fused search results."""
from typing import Dict, List, Tuple

from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, results: List[Tuple[str, float]],
               documents: Dict[str, str], depth: int = 50) -> List[Tuple[str, float]]:
        """Reorder the first `depth` results; the rest keep their original order."""
        head, tail = results[:depth], results[depth:]
        if not head:
            return list(results)
        scores = self.model.predict([(query, documents[d]) for d, _ in head],
                                    show_progress_bar=False)
        ranked = sorted(((d, float(s)) for (d, _), s in zip(head, scores)),
                        key=lambda x: x[1], reverse=True)
        # Tail scores are from the fusion step, so only their order is meaningful
        return ranked + tail