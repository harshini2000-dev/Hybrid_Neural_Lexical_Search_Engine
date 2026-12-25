from typing import Dict, List, Tuple
import numpy as np
from sklearn.preprocessing import minmax_scale


def fuse_scores(bm25: List[Tuple[str, float]], dense: List[Tuple[str, float]], alpha: float = 0.5) -> List[Tuple[str, float]]:
    """Fuse BM25 and dense scores via weighted linear combination.

    bm25 and dense are lists of (docid, score). alpha is weight for bm25 (0..1).
    Returns combined sorted list of (docid, fused_score).
    """
    scores: Dict[str, Dict[str, float]] = {}
    for did, s in bm25:
        scores.setdefault(did, {})['bm25'] = float(s)
    for did, s in dense:
        scores.setdefault(did, {})['dense'] = float(s)

    # Prepare arrays for normalization
    dids = list(scores.keys())
    bm25_vals = np.array([scores[d].get('bm25', 0.0) for d in dids], dtype=float)
    dense_vals = np.array([scores[d].get('dense', 0.0) for d in dids], dtype=float)

    # Min-max normalize to [0,1]
    if len(bm25_vals) > 0:
        bm25_norm = minmax_scale(bm25_vals)
        dense_norm = minmax_scale(dense_vals)
    else:
        bm25_norm = bm25_vals
        dense_norm = dense_vals

    fused = []
    for i, d in enumerate(dids):
        fused_score = alpha * bm25_norm[i] + (1 - alpha) * dense_norm[i]
        fused.append((d, float(fused_score)))

    fused.sort(key=lambda x: x[1], reverse=True)
    return fused


def rrf_fuse(bm25: List[Tuple[str, float]], dense: List[Tuple[str, float]], k: int = 60) -> List[Tuple[str, float]]:
    """Fuse two ranked lists with Reciprocal Rank Fusion.

    Uses only ranks, so no score normalization is needed.
    """
    scores: Dict[str, float] = {}
    for results in (bm25, dense):
        for rank, (did, _) in enumerate(results, 1):
            scores[did] = scores.get(did, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)