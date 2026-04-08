# ============================================================
# ablation_runner.py — Week 2: Chunking Ablation
# INT450 — Retrieval Optimisation Study
# Loops over 9 chunk configs, evaluates each, logs to SQLite
# ============================================================

import os
import time
import sqlite3
import pandas as pd
from config import (
    CHUNK_SIZES, OVERLAPS, BEST_EMBEDDING_MODEL,
    SQLITE_DB_PATH, RESULTS_DIR, TOP_K_EVAL, NUM_EVAL_QUERIES
)
from chunker import load_beir_corpus, load_beir_queries, load_beir_qrels, chunk_corpus
from embedder import build_faiss_index
from evaluator import evaluate, log_result, init_db


def run_chunking_ablation():
    """
    Runs all 9 chunk size × overlap combinations using the baseline
    embedding model (MiniLM). Logs every result to SQLite.
    """
    print("=" * 60)
    print("WEEK 2 — CHUNKING ABLATION")
    print(f"Configs: {len(CHUNK_SIZES)} chunk sizes × {len(OVERLAPS)} overlaps = 9 total")
    print(f"Embedding model fixed: {BEST_EMBEDDING_MODEL}")
    print("=" * 60)

    # Init DB + load data once
    init_db()
    print("\nLoading corpus, queries, qrels...")
    corpus = load_beir_corpus()
    queries = load_beir_queries()
    qrels = load_beir_qrels()

    results_log = []

    for chunk_size in CHUNK_SIZES:
        for overlap in OVERLAPS:

            # Skip invalid config (overlap must be < chunk_size)
            if overlap >= chunk_size:
                print(f"\n[SKIP] overlap={overlap} >= chunk_size={chunk_size}, skipping.")
                continue

            config_id = f"chunk{chunk_size}_ov{overlap}_MiniLM"
            print(f"\n{'─'*50}")
            print(f"Config: {config_id}")
            print(f"{'─'*50}")

            # Chunk corpus
            chunks = chunk_corpus(corpus, chunk_size=chunk_size, overlap=overlap)

            # Build / load FAISS index
            index, chunks, model, embed_time = build_faiss_index(
                chunks,
                model_name=BEST_EMBEDDING_MODEL,
                chunk_size=chunk_size,
                overlap=overlap,
                force_rebuild=False  # loads from disk if already built
            )

            # Evaluate
            result = evaluate(
                index, chunks, model, queries, qrels,
                top_k=TOP_K_EVAL,
                max_queries=NUM_EVAL_QUERIES
            )

            # Log to SQLite
            log_result(
                config_id=config_id,
                chunk_size=chunk_size,
                overlap=overlap,
                model_name=BEST_EMBEDDING_MODEL,
                recall_at_5=result["recall_at_5"],
                mrr=result["mrr"],
                embed_time_sec=embed_time,
                query_latency_ms=result["avg_query_latency_ms"],
                num_queries=result["num_queries"],
                reranker=False
            )

            results_log.append({
                "config_id": config_id,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "recall_at_5": result["recall_at_5"],
                "mrr": result["mrr"],
                "embed_time_sec": round(embed_time, 1),
                "avg_latency_ms": round(result["avg_query_latency_ms"], 1),
                "num_chunks": len(chunks)
            })

    return results_log


def print_summary_table(results_log: list):
    """Prints a ranked summary table of all 9 configs."""
    df = pd.DataFrame(results_log)
    df = df.sort_values("recall_at_5", ascending=False).reset_index(drop=True)
    df.index += 1

    print("\n" + "=" * 70)
    print("CHUNKING ABLATION — RESULTS SUMMARY (ranked by Recall@5)")
    print("=" * 70)
    print(df[["config_id", "chunk_size", "overlap", "recall_at_5", "mrr",
              "num_chunks", "avg_latency_ms"]].to_string())
    print("=" * 70)

    best = df.iloc[0]
    print(f"\n✅ BEST CONFIG: chunk_size={int(best['chunk_size'])}, overlap={int(best['overlap'])}")
    print(f"   Recall@5={best['recall_at_5']:.4f} | MRR={best['mrr']:.4f}")
    print(f"\n→ Update config.py: BEST_CHUNK_SIZE={int(best['chunk_size'])}, BEST_OVERLAP={int(best['overlap'])}")

    return df


def save_results_csv(df: pd.DataFrame):
    """Saves results table to CSV for reference."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "week2_chunking_ablation.csv")
    df.to_csv(path, index=False)
    print(f"\n[ablation] Results saved to {path}")


if __name__ == "__main__":
    results_log = run_chunking_ablation()
    df = print_summary_table(results_log)
    save_results_csv(df)
