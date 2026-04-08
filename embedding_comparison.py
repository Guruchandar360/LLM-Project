# ============================================================
# embedding_comparison.py — Week 3: Embedding Model Comparison
# INT450 — Retrieval Optimisation Study
# Fixes chunk config to Week 2 winner, compares 3 models
# ============================================================

import os
import time
import psutil
import sqlite3
import pandas as pd
from config import (
    EMBEDDING_MODELS, BEST_CHUNK_SIZE, BEST_OVERLAP,
    SQLITE_DB_PATH, RESULTS_DIR, TOP_K_EVAL, NUM_EVAL_QUERIES
)
from chunker import load_beir_corpus, load_beir_queries, load_beir_qrels, chunk_corpus
from embedder import build_faiss_index
from evaluator import evaluate, log_result, init_db


def get_memory_usage_mb() -> float:
    """Returns current process memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def run_embedding_comparison():
    """
    Runs all 3 embedding models on the best chunk config (Week 2 winner).
    Measures: Recall@5, MRR, embed_time_sec, memory_mb, query_latency_ms
    """
    print("=" * 60)
    print("WEEK 3 — EMBEDDING MODEL COMPARISON")
    print(f"Chunk config fixed: size={BEST_CHUNK_SIZE}, overlap={BEST_OVERLAP}")
    print(f"Models to compare: {EMBEDDING_MODELS}")
    print("=" * 60)

    init_db()

    print("\nLoading corpus, queries, qrels...")
    corpus = load_beir_corpus()
    queries = load_beir_queries()
    qrels = load_beir_qrels()

    # Pre-chunk once with best config — same chunks for all 3 models
    chunks = chunk_corpus(corpus, chunk_size=BEST_CHUNK_SIZE, overlap=BEST_OVERLAP)
    print(f"[embedding_comparison] {len(chunks)} chunks ready.\n")

    results_log = []

    for model_name in EMBEDDING_MODELS:
        short = model_name.replace("all-", "").replace("-v2", "").replace("-v1", "")
        config_id = f"week3_chunk{BEST_CHUNK_SIZE}_ov{BEST_OVERLAP}_{short}"

        print(f"\n{'─'*55}")
        print(f"Model: {model_name}")
        print(f"Config ID: {config_id}")
        print(f"{'─'*55}")

        mem_before = get_memory_usage_mb()

        # Build / load FAISS index — measures embed time
        index, chunks_loaded, model, embed_time = build_faiss_index(
            chunks,
            model_name=model_name,
            chunk_size=BEST_CHUNK_SIZE,
            overlap=BEST_OVERLAP,
            force_rebuild=False
        )

        mem_after = get_memory_usage_mb()
        memory_mb = round(mem_after - mem_before, 1)

        print(f"[embedding_comparison] Memory delta: {memory_mb} MB")

        # Evaluate Recall@5 + MRR + query latency
        result = evaluate(
            index, chunks_loaded, model, queries, qrels,
            top_k=TOP_K_EVAL,
            max_queries=NUM_EVAL_QUERIES
        )

        # Measure query latency separately over 50 queries for stability
        latency_ms = measure_query_latency(model, index, chunks_loaded, queries, n=50)

        # Log to SQLite
        log_result(
            config_id=config_id,
            chunk_size=BEST_CHUNK_SIZE,
            overlap=BEST_OVERLAP,
            model_name=model_name,
            recall_at_5=result["recall_at_5"],
            mrr=result["mrr"],
            embed_time_sec=embed_time,
            memory_mb=memory_mb,
            query_latency_ms=latency_ms,
            num_queries=result["num_queries"],
            reranker=False
        )

        results_log.append({
            "model": short,
            "model_name": model_name,
            "config_id": config_id,
            "recall_at_5": result["recall_at_5"],
            "mrr": result["mrr"],
            "embed_time_sec": round(embed_time, 1),
            "memory_mb": round(memory_mb, 1),
            "query_latency_ms": round(latency_ms, 1),
            "num_chunks": len(chunks_loaded)
        })

    return results_log


def measure_query_latency(model, index, chunks, queries, n: int = 50) -> float:
    """
    Measures average query latency over n queries.
    Returns avg latency in ms.
    """
    from embedder import retrieve
    import numpy as np

    query_list = list(queries.values())[:n]
    latencies = []

    for q in query_list:
        start = time.time()
        retrieve(q, index, chunks, model, top_k=5)
        latencies.append((time.time() - start) * 1000)

    avg = float(np.mean(latencies))
    print(f"[embedding_comparison] Avg query latency over {n} queries: {avg:.1f} ms")
    return avg


def print_comparison_table(results_log: list):
    """Prints a clean comparison table of all 3 models."""
    df = pd.DataFrame(results_log)
    df = df.sort_values("recall_at_5", ascending=False).reset_index(drop=True)
    df.index += 1

    print("\n" + "=" * 75)
    print("EMBEDDING COMPARISON — RESULTS (ranked by Recall@5)")
    print("=" * 75)
    print(df[[
        "model", "recall_at_5", "mrr",
        "embed_time_sec", "memory_mb", "query_latency_ms"
    ]].to_string())
    print("=" * 75)

    best = df.iloc[0]
    print(f"\n✅ BEST MODEL: {best['model_name']}")
    print(f"   Recall@5={best['recall_at_5']:.4f} | MRR={best['mrr']:.4f}")
    print(f"   Embed time={best['embed_time_sec']}s | Memory={best['memory_mb']}MB | Latency={best['query_latency_ms']}ms")
    print(f"\n→ Update config.py: BEST_EMBEDDING_MODEL='{best['model_name']}'")

    return df


def save_results_csv(df: pd.DataFrame):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "week3_embedding_comparison.csv")
    df.to_csv(path, index=False)
    print(f"\n[embedding_comparison] Results saved to {path}")


if __name__ == "__main__":
    results_log = run_embedding_comparison()
    df = print_comparison_table(results_log)
    save_results_csv(df)
    print("\nNext step: run visualize_week3.py to generate the radar chart.")
