import os
from typing import List, Tuple


def load_corpus(path: str) -> Tuple[List[str], List[str]]:
    """Load a corpus. Supports two formats:
    - TSV with `docid\ttext` per line
    - Plain text with one document per line (docids will be generated as incremental strings)

    Returns (doc_ids, texts)
    """
    doc_ids = []
    texts = []
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if "\t" in line:
                docid, text = line.split('\t', 1)
            else:
                docid = str(i)
                text = line
            doc_ids.append(docid)
            texts.append(text)
    return doc_ids, texts
