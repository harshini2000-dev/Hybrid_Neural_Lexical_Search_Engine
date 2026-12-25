"""Benchmark the hybrid search engine using BEIR metrics."""
import argparse
import os
import pickle
import json
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm

from src.data_loader import download_beir_dataset, convert_corpus_to_documents
from src.lexical import BM25Lexical
from src.neural import DenseRetriever
from src.fusion import fuse_scores


def calculate_metrics(results: Dict[str, List[Tuple[str, float]]], 
                      qrels: Dict[str, Dict[str, int]], 
                      k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
    """Calculate Precision, Recall, NDCG, and MRR.
    
    Args:
        results: Dict mapping query_id to list of (doc_id, score) tuples
        qrels: Dict mapping query_id to dict of {doc_id: relevance_score}
        k_values: List of k values for metrics@k
        
    Returns:
        Dictionary of metric names to average values
    """
    metrics = {f"P@{k}": [] for k in k_values}
    metrics.update({f"R@{k}": [] for k in k_values})
    metrics.update({f"NDCG@{k}": [] for k in k_values})
    metrics["MRR"] = []
    
    for query_id, top_docs in results.items():
        if query_id not in qrels:
            continue
        
        relevant_docs = set(qrels[query_id].keys())
        if len(relevant_docs) == 0:
            continue
        
        # MRR (Mean Reciprocal Rank)
        mrr = 0.0
        for rank, (doc_id, _) in enumerate(top_docs, 1):
            if doc_id in relevant_docs:
                mrr = 1.0 / rank
                break
        metrics["MRR"].append(mrr)
        
        # Precision, Recall, NDCG at different k
        for k in k_values:
            top_k = [doc_id for doc_id, _ in top_docs[:k]]
            
            # Precision@k
            relevant_in_k = len(set(top_k) & relevant_docs)
            precision = relevant_in_k / k if k > 0 else 0
            metrics[f"P@{k}"].append(precision)
            
            # Recall@k
            recall = relevant_in_k / len(relevant_docs) if len(relevant_docs) > 0 else 0
            metrics[f"R@{k}"].append(recall)
            
            # NDCG@k (Normalized Discounted Cumulative Gain)
            dcg = sum([1.0 / np.log2(i + 2) for i, doc_id in enumerate(top_k) if doc_id in relevant_docs])
            idcg = sum([1.0 / np.log2(i + 2) for i in range(min(k, len(relevant_docs)))])
            ndcg = dcg / idcg if idcg > 0 else 0
            metrics[f"NDCG@{k}"].append(ndcg)
    
    # Average all metrics
    avg_metrics = {metric: np.mean(values) if len(values) > 0 else 0.0 
                   for metric, values in metrics.items()}
    return avg_metrics


def benchmark(dataset_name: str = "scifact", 
              indexes_dir: str = "indexes",
              top_k: int = 100,
              alpha: float = 0.5,
              model_name: str = "all-MiniLM-L6-v2"):
    """Run benchmark on the hybrid search engine.
    
    Args:
        dataset_name: Name of BEIR dataset to use
        indexes_dir: Directory containing the indexes
        top_k: Number of results to retrieve
        alpha: Weight for BM25 in fusion (0.0 = all dense, 1.0 = all BM25)
        model_name: Name of the sentence transformer model
    """
    print(f"="*70)
    print(f"BENCHMARKING ON BEIR DATASET: {dataset_name}")
    print(f"="*70)
    
    # Load dataset
    print(f"\n1. Loading {dataset_name} dataset...")
    corpus, queries, qrels = download_beir_dataset(dataset_name)
    doc_ids, documents = convert_corpus_to_documents(corpus)
    print(f"   - Corpus: {len(corpus)} documents")
    print(f"   - Queries: {len(queries)} queries")
    print(f"   - Relevance judgments: {len(qrels)} query-doc pairs")
    
    # Load indexes
    print(f"\n2. Loading indexes from {indexes_dir}...")
    bm25_path = os.path.join(indexes_dir, 'bm25.pkl')
    dense_index_path = os.path.join(indexes_dir, 'faiss.index')
    dense_meta_path = os.path.join(indexes_dir, 'dense_meta.json')
    
    if not os.path.exists(bm25_path):
        raise FileNotFoundError(f"BM25 index not found at {bm25_path}. Run with --build first.")
    if not os.path.exists(dense_index_path):
        raise FileNotFoundError(f"Dense index not found at {dense_index_path}. Run with --build first.")
    
    # Load BM25
    with open(bm25_path, 'rb') as f:
        bm25 = pickle.load(f)
    print(f"   - BM25 index loaded")
    
    # Load Dense
    dense = DenseRetriever(model_name=model_name)
    dense.load(dense_index_path, dense_meta_path)
    print(f"   - Dense index loaded ({model_name})")
    
    # Run queries
    print(f"\n3. Running queries...")
    bm25_results = {}
    dense_results = {}
    hybrid_results = {}
    
    for query_id, query_text in tqdm(queries.items(), desc="Processing queries"):
        # BM25
        bm25_docs = bm25.retrieve(query_text, topk=top_k)
        bm25_results[query_id] = bm25_docs
        
        # Dense
        dense_docs = dense.retrieve(query_text, topk=top_k)
        dense_results[query_id] = dense_docs
        
        # Hybrid (Fusion)
        hybrid_docs = fuse_scores(bm25_docs, dense_docs, alpha=alpha)
        hybrid_results[query_id] = hybrid_docs[:top_k]
    
    # Calculate metrics
    print(f"\n4. Calculating metrics...")
    print(f"\n{'='*70}")
    print(f"RESULTS (alpha={alpha} for hybrid, top_k={top_k})")
    print(f"{'='*70}")
    
    k_values = [1, 5, 10, 20] if top_k >= 20 else [1, 5, 10]
    
    for name, results in [("BM25", bm25_results), 
                          ("Dense (E5)", dense_results), 
                          ("Hybrid", hybrid_results)]:
        print(f"\n{name}:")
        print("-" * 50)
        metrics = calculate_metrics(results, qrels, k_values=k_values)
        for metric in ["MRR"] + [f"NDCG@{k}" for k in k_values] + [f"P@{k}" for k in k_values] + [f"R@{k}" for k in k_values]:
            if metric in metrics:
                print(f"  {metric:15s}: {metrics[metric]:.4f}")
    
    print(f"\n{'='*70}")
    print("Benchmark complete!")
    print(f"{'='*70}\n")


def build_indexes_from_beir(dataset_name: str = "scifact",
                            indexes_dir: str = "indexes",
                            corpus_path: str = "data/corpus.txt",
                            model_name: str = "all-MiniLM-L6-v2"):
    """Download BEIR dataset and build indexes.
    
    Args:
        dataset_name: Name of BEIR dataset
        indexes_dir: Directory to save indexes
        corpus_path: Path to save corpus file
        model_name: Sentence transformer model name
    """
    print(f"Building indexes from BEIR dataset: {dataset_name}")
    print(f"="*70)
    
    # Download and prepare data
    print("\n1. Downloading dataset...")
    corpus, queries, qrels = download_beir_dataset(dataset_name)
    doc_ids, documents = convert_corpus_to_documents(corpus)
    
    print(f"\n2. Saving corpus to {corpus_path}...")
    from src.data_loader import save_corpus_to_file
    save_corpus_to_file(doc_ids, documents, corpus_path)
    
    # Build indexes
    os.makedirs(indexes_dir, exist_ok=True)
    
    print("\n3. Building BM25 index...")
    bm25 = BM25Lexical()
    bm25.index(doc_ids, documents)
    bm25_path = os.path.join(indexes_dir, 'bm25.pkl')
    with open(bm25_path, 'wb') as f:
        pickle.dump(bm25, f)
    print(f"   - BM25 index saved to {bm25_path}")
    
    print(f"\n4. Building Dense index with {model_name}...")
    print("   (This may take a few minutes...)")
    dense = DenseRetriever(model_name=model_name)
    dense.build_index(doc_ids, documents)
    dense_index_path = os.path.join(indexes_dir, 'faiss.index')
    dense_meta_path = os.path.join(indexes_dir, 'dense_meta.json')
    dense.save(dense_index_path, dense_meta_path)
    print(f"   - Dense index saved to {dense_index_path}")
    
    # Save metadata about the dataset
    meta_path = os.path.join(indexes_dir, 'dataset_meta.json')
    with open(meta_path, 'w') as f:
        json.dump({
            'dataset_name': dataset_name,
            'num_docs': len(doc_ids),
            'num_queries': len(queries),
            'model_name': model_name
        }, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Indexes built successfully!")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description="Benchmark hybrid search engine with BEIR")
    parser.add_argument("--dataset", default="scifact", 
                       help="BEIR dataset name (scifact, nfcorpus, arguana, fiqa, etc.)")
    parser.add_argument("--build", action="store_true",
                       help="Build indexes from BEIR dataset before benchmarking")
    parser.add_argument("--indexes_dir", default="indexes",
                       help="Directory containing/for indexes")
    parser.add_argument("--top_k", type=int, default=100,
                       help="Number of results to retrieve per query")
    parser.add_argument("--alpha", type=float, default=0.5,
                       help="BM25 weight for fusion (0.0=all dense, 1.0=all BM25)")
    parser.add_argument("--model", default="all-MiniLM-L6-v2",
                       help="Sentence transformer model name (use intfloat/e5-small-v2 for E5)")
    parser.add_argument("--corpus", default="data/corpus.txt",
                       help="Path to save corpus file when building")
    
    args = parser.parse_args()
    
    if args.build:
        build_indexes_from_beir(
            dataset_name=args.dataset,
            indexes_dir=args.indexes_dir,
            corpus_path=args.corpus,
            model_name=args.model
        )
    
    # Run benchmark
    benchmark(
        dataset_name=args.dataset,
        indexes_dir=args.indexes_dir,
        top_k=args.top_k,
        alpha=args.alpha,
        model_name=args.model
    )


if __name__ == "__main__":
    main()
