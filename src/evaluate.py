"""Compare BM25, dense, weighted, RRF and reranked retrieval on a BEIR dataset.

Alpha is chosen on a tuning split and reported on the test split.
Run from the repository root:  python -m src.evaluate --dataset scifact
"""
import argparse
import csv
import os

from beir.datasets.data_loader import GenericDataLoader
from tqdm import tqdm

from src.cli import load_indexes
from src.data_loader import convert_corpus_to_documents, download_beir_dataset
from src.fusion import fuse_scores, rrf_fuse
from src.rerank import Reranker

try:
    from src.benchmark import calculate_metrics
except ModuleNotFoundError:
    from benchmark import calculate_metrics

ALPHAS = [i / 10 for i in range(11)]
COLUMNS = ["NDCG@10", "MRR", "P@10", "R@10", "R@100"]
K_VALUES = [10, 100]


def retrieve(bm25, dense, queries, depth):
    """Run both retrievers once; every fusion method reuses these lists."""
    lexical, neural = {}, {}
    for qid, text in tqdm(queries.items(), desc="Retrieving"):
        lexical[qid] = bm25.retrieve(text, topk=depth)
        neural[qid] = dense.retrieve(text, topk=depth)
    return lexical, neural


def weighted(lexical, neural, alpha, depth):
    return {q: fuse_scores(lexical[q], neural[q], alpha=alpha)[:depth] for q in lexical}


def sweep(lexical, neural, qrels, depth):
    return {a: calculate_metrics(weighted(lexical, neural, a, depth), qrels, K_VALUES)
            for a in ALPHAS}


def write_csv(path, label, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([label] + COLUMNS)
        for name, metrics in rows:
            writer.writerow([name] + [f"{metrics[c]:.4f}" for c in COLUMNS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--indexes_dir", default="indexes")
    parser.add_argument("--tune_split", default="train",
                        help="split used to pick alpha (nfcorpus and fiqa also have 'dev')")
    parser.add_argument("--depth", type=int, default=100, help="results per retriever")
    parser.add_argument("--rerank_depth", type=int, default=50)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    corpus, test_queries, test_qrels = download_beir_dataset(args.dataset)
    doc_ids, texts = convert_corpus_to_documents(corpus)
    documents = dict(zip(doc_ids, texts))
    _, tune_queries, tune_qrels = GenericDataLoader(
        data_folder=os.path.join("datasets", args.dataset)).load(split=args.tune_split)

    bm25, dense = load_indexes(args.indexes_dir)
    if set(dense.doc_ids) != set(doc_ids) or set(bm25.doc_ids) != set(doc_ids):
        raise SystemExit(f"Indexes in '{args.indexes_dir}' don't match {args.dataset}. "
                         f"Build them first: python -m src.cli --build --beir {args.dataset}")

    # 1. Choose alpha on the tuning split
    tune = sweep(*retrieve(bm25, dense, tune_queries, args.depth), tune_qrels, args.depth)
    best = max(ALPHAS, key=lambda a: tune[a]["NDCG@10"])

    # 2. Evaluate on test
    lexical, neural = retrieve(bm25, dense, test_queries, args.depth)
    rrf = {q: rrf_fuse(lexical[q], neural[q])[:args.depth] for q in test_queries}
    reranker = Reranker()
    reranked = {q: reranker.rerank(test_queries[q], rrf[q], documents, args.rerank_depth)
                for q in tqdm(test_queries, desc="Reranking")}

    methods = [
        ("BM25", lexical),
        ("Dense", neural),
        (f"Weighted (alpha={best})", weighted(lexical, neural, best, args.depth)),
        ("RRF", rrf),
        (f"RRF + rerank top {args.rerank_depth}", reranked),
    ]
    rows = [(n, calculate_metrics(r, test_qrels, K_VALUES)) for n, r in methods]
    test_sweep = sweep(lexical, neural, test_qrels, args.depth)

    print(f"\n{args.dataset} test set ({len(test_queries)} queries), "
          f"alpha chosen on '{args.tune_split}'\n")
    print(f"{'Method':28}" + "".join(f"{c:>10}" for c in COLUMNS))
    for name, m in rows:
        print(f"{name:28}" + "".join(f"{m[c]:10.4f}" for c in COLUMNS))

    os.makedirs(args.out, exist_ok=True)
    prefix = os.path.join(args.out, args.dataset)
    write_csv(f"{prefix}_methods.csv", "method", rows)
    write_csv(f"{prefix}_alpha_tune.csv", "alpha", tune.items())
    write_csv(f"{prefix}_alpha_test.csv", "alpha", test_sweep.items())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4.5))
    plt.plot(ALPHAS, [tune[a]["NDCG@10"] for a in ALPHAS], marker="o", label=args.tune_split)
    plt.plot(ALPHAS, [test_sweep[a]["NDCG@10"] for a in ALPHAS], marker="s", label="test")
    plt.axvline(best, linestyle="--", color="gray", label=f"chosen alpha={best}")
    plt.xlabel("alpha (0 = dense only, 1 = BM25 only)")
    plt.ylabel("NDCG@10")
    plt.title(f"Weighted fusion sweep: {args.dataset}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{prefix}_alpha_sweep.png", dpi=150)
    print(f"\nSaved tables and plot to {args.out}/")


if __name__ == "__main__":
    main()