# ============================================================
# evaluator.py — Recall@5 & MRR Evaluation + SQLite Logging
# INT450 — Retrieval Optimisation Study
# Week 1: Baseline pipeline
# ============================================================

import os
import time
import sqlite3
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from config import (
    SQLITE_DB_PATH,
    RESULTS_DIR,
    TOP_K_EVAL,
    NUM_EVAL_QUERIES,
    BEIR_SPLIT,
    BEIR_DATA_PATH,
)
from chunker import load_beir_queries, load_beir_qrels
from embedder import retrieve


def init_db(db_path: str = SQLITE_DB_PATH):
    """
    Creates the SQLite results.db and ablation_results table if not exists.
    Schema matches blueprint exactly.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS ablation_results (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            config_id       TEXT NOT NULL,
            chunk_size      INTEGER,
            overlap         INTEGER,
            model_name      TEXT,
            reranker        INTEGER DEFAULT 0,
            recall_at_5     REAL,
            mrr             REAL,
            embed_time_sec  REAL,
            memory_mb       REAL,
            query_latency_ms REAL,
            num_queries     INTEGER,
            created_at      TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()
    conn.close()
    print(f"[evaluator] DB initialised at {db_path}")


def log_result(
    config_id: str,
    chunk_size: int,
    overlap: int,
    model_name: str,
    recall_at_5: float,
    mrr: float,
    embed_time_sec: float = 0.0,
    memory_mb: float = 0.0,
    query_latency_ms: float = 0.0,
    num_queries: int = NUM_EVAL_QUERIES,
    reranker: bool = False,
    db_path: str = SQLITE_DB_PATH
):
    """Logs a single ablation result to SQLite."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO ablation_results
        (config_id, chunk_size, overlap, model_name, reranker,
         recall_at_5, mrr, embed_time_sec, memory_mb, query_latency_ms, num_queries)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        config_id, chunk_size, overlap, model_name, int(reranker),
        recall_at_5, mrr, embed_time_sec, memory_mb, query_latency_ms, num_queries
    ))
    conn.commit()
    conn.close()
    print(f"[evaluator] Logged → {config_id} | Recall@5={recall_at_5:.4f} | MRR={mrr:.4f}")


def compute_recall_at_k(retrieved_doc_ids: list, relevant_doc_ids: set, k: int = 5) -> float:
    """
    Recall@K: was any relevant doc in the top-K retrieved doc_ids?
    Returns 1.0 if yes, 0.0 if no.
    """
    top_k = retrieved_doc_ids[:k]
    return 1.0 if any(doc_id in relevant_doc_ids for doc_id in top_k) else 0.0


def compute_mrr(retrieved_doc_ids: list, relevant_doc_ids: set, k: int = 5) -> float:
    """
    MRR: reciprocal rank of the first relevant doc in top-K.
    Returns 1/rank if found, else 0.
    """
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def evaluate(
    index: faiss.IndexFlatIP,
    chunks: list,
    model: SentenceTransformer,
    queries: dict,
    qrels: dict,
    top_k: int = TOP_K_EVAL,
    max_queries: int = NUM_EVAL_QUERIES
) -> dict:
    """
    Runs evaluation over all test queries.
    Returns dict with recall_at_5, mrr, avg_query_latency_ms.
    """
    query_ids = list(qrels.keys())[:max_queries]  # only queries that have ground truth

    recall_scores = []
    mrr_scores = []
    latencies = []

    for i, qid in enumerate(query_ids):
        if qid not in queries:
            continue
        query_text = queries[qid]
        relevant_docs = qrels[qid]

        start = time.time()
        results = retrieve(query_text, index, chunks, model, top_k=top_k)
        latency_ms = (time.time() - start) * 1000

        retrieved_doc_ids = [r["doc_id"] for r in results]

        recall = compute_recall_at_k(retrieved_doc_ids, relevant_docs, k=top_k)
        mrr = compute_mrr(retrieved_doc_ids, relevant_docs, k=top_k)

        recall_scores.append(recall)
        mrr_scores.append(mrr)
        latencies.append(latency_ms)

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(query_ids)}] Running Recall@5={np.mean(recall_scores):.4f} | MRR={np.mean(mrr_scores):.4f}")

    results_summary = {
        "recall_at_5": float(np.mean(recall_scores)),
        "mrr": float(np.mean(mrr_scores)),
        "avg_query_latency_ms": float(np.mean(latencies)),
        "num_queries": len(recall_scores)
    }

    print(f"\n[evaluator] ===== RESULTS =====")
    print(f"  Recall@{top_k}:         {results_summary['recall_at_5']:.4f}")
    print(f"  MRR:               {results_summary['mrr']:.4f}")
    print(f"  Avg Latency:       {results_summary['avg_query_latency_ms']:.1f} ms")
    print(f"  Queries evaluated: {results_summary['num_queries']}")
    print(f"========================\n")

    return results_summary


if __name__ == "__main__":
    from chunker import load_beir_corpus, chunk_corpus
    from embedder import build_faiss_index
    from config import BASELINE_CHUNK_SIZE, BASELINE_OVERLAP

    MODEL = "all-MiniLM-L6-v2"
    CHUNK_SIZE = BASELINE_CHUNK_SIZE
    OVERLAP = BASELINE_OVERLAP
    CONFIG_ID = f"baseline_chunk{CHUNK_SIZE}_ov{OVERLAP}_{MODEL.split('-')[2]}"

    # Init DB
    init_db()

    # Load data
    print("Loading corpus, queries, qrels...")
    corpus = load_beir_corpus()
    queries = load_beir_queries()
    qrels = load_beir_qrels()
    chunks = chunk_corpus(corpus, chunk_size=CHUNK_SIZE, overlap=OVERLAP)

    # Build / load index
    index, chunks, model, embed_time = build_faiss_index(
        chunks, model_name=MODEL, chunk_size=CHUNK_SIZE, overlap=OVERLAP
    )

    # Evaluate
    results = evaluate(index, chunks, model, queries, qrels)

    # Log to SQLite
    log_result(
        config_id=CONFIG_ID,
        chunk_size=CHUNK_SIZE,
        overlap=OVERLAP,
        model_name=MODEL,
        recall_at_5=results["recall_at_5"],
        mrr=results["mrr"],
        embed_time_sec=embed_time,
        query_latency_ms=results["avg_query_latency_ms"],
        num_queries=results["num_queries"],
        reranker=False
    )

    print(f"Baseline result logged to SQLite. Config: {CONFIG_ID}")