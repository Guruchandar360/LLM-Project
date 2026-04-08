# ============================================================
# chunker.py — Document Loading & Chunking
# INT450 — Retrieval Optimisation Study
# Week 1: Baseline pipeline
# ============================================================

import os
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import BEIR_DATA_PATH, BASELINE_CHUNK_SIZE, BASELINE_OVERLAP


def load_beir_corpus(data_path: str = BEIR_DATA_PATH) -> dict:
    """
    Loads the BEIR SciFact corpus from corpus.jsonl.
    Returns a dict: { doc_id: {"title": ..., "text": ...} }
    """
    corpus_path = os.path.join(data_path, "corpus.jsonl")
    if not os.path.exists(corpus_path):
        raise FileNotFoundError(
            f"corpus.jsonl not found at {corpus_path}\n"
            "Run: python -c \"from beir import util; util.download_and_unzip('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip', 'data')\""
        )

    corpus = {}
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line.strip())
            doc_id = doc["_id"]
            corpus[doc_id] = {
                "title": doc.get("title", ""),
                "text": doc.get("text", "")
            }

    print(f"[chunker] Loaded {len(corpus)} documents from BEIR SciFact corpus.")
    return corpus


def load_beir_queries(data_path: str = BEIR_DATA_PATH, split: str = "test") -> dict:
    """
    Loads queries from queries.jsonl.
    Returns a dict: { query_id: query_text }
    """
    queries_path = os.path.join(data_path, "queries.jsonl")
    if not os.path.exists(queries_path):
        raise FileNotFoundError(f"queries.jsonl not found at {queries_path}")

    queries = {}
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line.strip())
            queries[q["_id"]] = q["text"]

    print(f"[chunker] Loaded {len(queries)} queries.")
    return queries


def load_beir_qrels(data_path: str = BEIR_DATA_PATH, split: str = "test") -> dict:
    """
    Loads ground-truth relevance labels from qrels/{split}.tsv.
    Returns a dict: { query_id: set(relevant_doc_ids) }
    """
    qrels_path = os.path.join(data_path, "qrels", f"{split}.tsv")
    if not os.path.exists(qrels_path):
        raise FileNotFoundError(f"qrels/{split}.tsv not found at {qrels_path}")

    qrels = {}
    with open(qrels_path, "r", encoding="utf-8") as f:
        next(f)  # skip header: query-id \t corpus-id \t score
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            query_id, doc_id, score = parts[0], parts[1], int(parts[2])
            if score > 0:  # only relevant docs
                qrels.setdefault(query_id, set()).add(doc_id)

    print(f"[chunker] Loaded qrels for {len(qrels)} queries.")
    return qrels


def chunk_corpus(
    corpus: dict,
    chunk_size: int = BASELINE_CHUNK_SIZE,
    overlap: int = BASELINE_OVERLAP
) -> list:
    """
    Chunks all documents in the corpus using RecursiveCharacterTextSplitter.

    Each chunk is a dict:
    {
        "chunk_id":    "doc123_chunk_0",
        "doc_id":      "doc123",
        "text":        "...",
        "chunk_size":  512,
        "overlap":     64
    }

    Returns a list of chunk dicts.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []
    for doc_id, doc in corpus.items():
        # Combine title + text for richer context
        full_text = f"{doc['title']}. {doc['text']}".strip() if doc["title"] else doc["text"]

        raw_chunks = splitter.split_text(full_text)

        for i, chunk_text in enumerate(raw_chunks):
            all_chunks.append({
                "chunk_id": f"{doc_id}_chunk_{i}",
                "doc_id": doc_id,
                "text": chunk_text,
                "chunk_size": chunk_size,
                "overlap": overlap
            })

    print(f"[chunker] Chunked corpus → {len(all_chunks)} chunks "
          f"(chunk_size={chunk_size}, overlap={overlap})")
    return all_chunks


if __name__ == "__main__":
    # Quick smoke test
    corpus = load_beir_corpus()
    queries = load_beir_queries()
    qrels = load_beir_qrels()
    chunks = chunk_corpus(corpus)

    # Show sample
    print("\n--- Sample chunk ---")
    print(chunks[0])
    print(f"\nTotal docs: {len(corpus)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Avg chunks per doc: {len(chunks) / len(corpus):.2f}")