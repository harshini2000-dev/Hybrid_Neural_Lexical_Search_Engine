import argparse
from src.utils import load_corpus
from src.lexical import BM25Lexical
from src.neural import DenseRetriever
from src.fusion import fuse_scores
from src.data_loader import download_beir_dataset, convert_corpus_to_documents, save_corpus_to_file
import os
import json


def build_indexes(corpus_path: str, out_dir: str):
    doc_ids, texts = load_corpus(corpus_path)
    os.makedirs(out_dir, exist_ok=True)

    # BM25
    bm25 = BM25Lexical()
    bm25.index(doc_ids, texts)
    with open(os.path.join(out_dir, 'bm25_meta.json'), 'w', encoding='utf-8') as f:
        json.dump({'doc_ids': doc_ids}, f)
    # For rank_bm25 we don't have a persistent index file; you can pickle if needed
    import pickle
    with open(os.path.join(out_dir, 'bm25.pkl'), 'wb') as f:
        pickle.dump(bm25, f)

    # Dense
    dense = DenseRetriever()
    dense.build_index(doc_ids, texts)
    dense.save(os.path.join(out_dir, 'faiss.index'), os.path.join(out_dir, 'dense_meta.json'))

    print('Indexes written to', out_dir)


def load_indexes(out_dir: str):
    # load BM25
    import pickle
    with open(os.path.join(out_dir, 'bm25.pkl'), 'rb') as f:
        bm25 = pickle.load(f)
    dense = DenseRetriever()
    dense.load(os.path.join(out_dir, 'faiss.index'), os.path.join(out_dir, 'dense_meta.json'))
    return bm25, dense


def interactive_query(bm25, dense, alpha: float, topk: int):
    while True:
        q = input('\nQuery (ENTER to quit): ').strip()
        if not q:
            break
        b = bm25.retrieve(q, topk=topk)
        d = dense.retrieve(q, topk=topk)
        fused = fuse_scores(b, d, alpha=alpha)

        print('\nBM25 top:')
        for did, s in b:
            print(f"{did}\t{s:.4f}")
        print('\nDense top:')
        for did, s in d:
            print(f"{did}\t{s:.4f}")
        print('\nFused top:')
        for did, s in fused[:topk]:
            print(f"{did}\t{s:.4f}")


def build_from_beir(dataset_name: str, out_dir: str, corpus_path: str = 'data/corpus.txt'):
    """Download BEIR dataset and build indexes."""
    print(f'Downloading BEIR dataset: {dataset_name}')
    corpus, queries, qrels = download_beir_dataset(dataset_name)
    
    doc_ids, documents = convert_corpus_to_documents(corpus)
    save_corpus_to_file(doc_ids, documents, corpus_path)
    
    print(f'Building indexes from {len(documents)} documents...')
    os.makedirs(out_dir, exist_ok=True)

    # BM25
    bm25 = BM25Lexical()
    bm25.index(doc_ids, documents)
    with open(os.path.join(out_dir, 'bm25_meta.json'), 'w', encoding='utf-8') as f:
        json.dump({'doc_ids': doc_ids}, f)
    import pickle
    with open(os.path.join(out_dir, 'bm25.pkl'), 'wb') as f:
        pickle.dump(bm25, f)

    # Dense
    dense = DenseRetriever()
    dense.build_index(doc_ids, documents)
    dense.save(os.path.join(out_dir, 'faiss.index'), os.path.join(out_dir, 'dense_meta.json'))

    print('Indexes written to', out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', action='store_true', help='Build indexes from a corpus')
    parser.add_argument('--corpus', type=str, help='Path to corpus file (one doc per line or TSV docid\ttext)')
    parser.add_argument('--beir', type=str, help='Build from BEIR dataset (e.g., scifact, nfcorpus, arguana, fiqa)')
    parser.add_argument('--out', type=str, default='indexes', help='Output directory for indexes')
    parser.add_argument('--query', type=str, help='Run a single query')
    parser.add_argument('--alpha', type=float, default=0.5, help='BM25 weight for fusion')
    parser.add_argument('--topk', type=int, default=10)
    args = parser.parse_args()

    if args.build:
        if args.beir:
            # Build from BEIR dataset
            build_from_beir(args.beir, args.out)
        elif args.corpus:
            # Build from local corpus file
            build_indexes(args.corpus, args.out)
        else:
            raise SystemExit('Must provide either --corpus or --beir when using --build')
        return

    # load indexes
    bm25, dense = load_indexes(args.out)

    if args.query:
        b = bm25.retrieve(args.query, topk=args.topk)
        d = dense.retrieve(args.query, topk=args.topk)
        fused = fuse_scores(b, d, alpha=args.alpha)
        print('\nFused results:')
        for did, s in fused[:args.topk]:
            print(f"{did}\t{s:.4f}")
        return

    # interactive
    interactive_query(bm25, dense, alpha=args.alpha, topk=args.topk)


if __name__ == '__main__':
    main()
