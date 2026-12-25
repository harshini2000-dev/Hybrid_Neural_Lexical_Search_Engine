"""Load and prepare datasets from BEIR."""
import os
from typing import Tuple, List, Dict
from beir import util
from beir.datasets.data_loader import GenericDataLoader


def download_beir_dataset(dataset_name: str = "scifact", data_path: str = "./datasets"):
    """
    Download a BEIR dataset.
    
    Recommended datasets for limited resources:
    - scifact: ~5K documents (smallest, good for testing)
    - nfcorpus: ~3.6K documents  
    - arguana: ~8.7K documents
    - fiqa: ~57K documents
    
    Args:
        dataset_name: Name of the BEIR dataset
        data_path: Path to store the dataset
        
    Returns:
        corpus: Dict[doc_id, {'title': str, 'text': str}]
        queries: Dict[query_id, query_text]
        qrels: Dict[query_id, Dict[doc_id, relevance_score]]
    """
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip"
    data_path = util.download_and_unzip(url, data_path)
    
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
    
    return corpus, queries, qrels


def convert_corpus_to_documents(corpus: Dict) -> Tuple[List[str], List[str]]:
    """Convert BEIR corpus format to list of documents.
    
    Args:
        corpus: BEIR corpus dict {doc_id: {'title': str, 'text': str}}
        
    Returns:
        doc_ids: List of document IDs
        documents: List of document texts (title + text combined)
    """
    documents = []
    doc_ids = []
    
    for doc_id, doc_data in corpus.items():
        # Combine title and text
        title = doc_data.get("title", "")
        text = doc_data.get("text", "")
        combined = (title + " " + text).strip()
        documents.append(combined)
        doc_ids.append(doc_id)
    
    return doc_ids, documents


def save_corpus_to_file(doc_ids: List[str], documents: List[str], filepath: str = "data/corpus.txt"):
    """Save documents to corpus.txt file in TSV format (docid\\ttext).
    
    Args:
        doc_ids: List of document IDs
        documents: List of document texts
        filepath: Path to save the corpus file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for doc_id, doc in zip(doc_ids, documents):
            # Replace newlines and tabs to keep format clean
            doc_clean = doc.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
            f.write(f"{doc_id}\t{doc_clean}\n")
    print(f"Saved {len(documents)} documents to {filepath}")


if __name__ == "__main__":
    # Quick test: Download a small dataset
    print("Downloading BEIR scifact dataset...")
    corpus, queries, qrels = download_beir_dataset("scifact")
    
    print(f"Corpus size: {len(corpus)}")
    print(f"Queries: {len(queries)}")
    print(f"Query-relevance pairs: {len(qrels)}")
    
    # Convert and save
    doc_ids, documents = convert_corpus_to_documents(corpus)
    save_corpus_to_file(doc_ids, documents)
    
    print("\nFirst document:")
    print(f"ID: {doc_ids[0]}")
    print(f"Text: {documents[0][:200]}...")
    
    print("\nFirst query:")
    first_qid = list(queries.keys())[0]
    print(f"ID: {first_qid}")
    print(f"Text: {queries[first_qid]}")
    print(f"Relevant docs: {qrels.get(first_qid, {})}")
