# ============================================================
# reranker.py — Week 4: CrossEncoder Reranking Experiment
# Compares retrieval WITH and WITHOUT reranker on best config
# Logs both results to SQLite, saves before/after bar chart
# ============================================================

import os
import time
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    SQLITE_DB_PATH, RESULTS_DIR,
    BEST_CHUNK_SIZE, BEST_OVERLAP, BEST_EMBEDDING_MODEL,
    RERANKER_MODEL, RERANKER_TOP_K_FETCH, RETRIEVAL_TOP_K
)


# ── Data Loaders ──────────────────────────────────────────────────────────────

def load_corpus() -> dict:
    corpus = {}
    with open("data/scifact/corpus.jsonl") as f:
        for line in f:
            doc = json.loads(line)
            corpus[doc["_id"]] = doc["text"]
    return corpus


def load_queries() -> dict:
    queries = {}
    with open("data/scifact/queries.jsonl") as f:
        for line in f:
            q = json.loads(line)
            queries[q["_id"]] = q["text"]
    return queries


def load_qrels() -> dict:
    qrels = {}
    with open("data/scifact/qrels/test.tsv") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            qid, did, score = parts[0], parts[1], int(parts[2])
            if score > 0:
                qrels.setdefault(qid, set()).add(did)
    return qrels


# ── Chunking + Index ──────────────────────────────────────────────────────────

def get_chunks(corpus: dict) -> tuple[list, list]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=BEST_CHUNK_SIZE,
        chunk_overlap=BEST_OVERLAP
    )
    texts, doc_ids = [], []
    for doc_id, text in corpus.items():
        for chunk in splitter.split_text(text):
            texts.append(chunk)
            doc_ids.append(doc_id)
    return texts, doc_ids


def get_index(chunks: list, embedder: SentenceTransformer) -> faiss.IndexFlatIP:
    short = BEST_EMBEDDING_MODEL.split("/")[-1]
    index_path = f"indexes/chunk{BEST_CHUNK_SIZE}_ov{BEST_OVERLAP}_{short}.faiss"

    if os.path.exists(index_path):
        print(f"  Loading existing index: {index_path}")
        return faiss.read_index(index_path)

    print(f"  Building index: {index_path}")
    embeddings = np.array(
        embedder.encode(chunks, batch_size=64, show_progress_bar=True),
        dtype="float32"
    )
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embedder.get_sentence_embedding_dimension())
    index.add(embeddings)
    os.makedirs("indexes", exist_ok=True)
    faiss.write_index(index, index_path)
    return index


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(
    queries: dict,
    qrels: dict,
    embedder: SentenceTransformer,
    index: faiss.IndexFlatIP,
    chunks: list,
    doc_ids: list,
    reranker: CrossEncoder | None = None
) -> dict:
    recall_list, mrr_list, latency_list = [], [], []

    for qid, query in queries.items():
        if qid not in qrels:
            continue
        relevant = qrels[qid]
        t0 = time.perf_counter()

        # Embed + search
        q_vec = np.array(embedder.encode([query]), dtype="float32")
        faiss.normalize_L2(q_vec)
        fetch_k = RERANKER_TOP_K_FETCH if reranker else RETRIEVAL_TOP_K
        _, I = index.search(q_vec, fetch_k)
        candidate_ids = I[0].tolist()

        # Optional reranking
        if reranker:
            scores = reranker.predict([[query, chunks[i]] for i in candidate_ids])
            ranked = sorted(zip(scores, candidate_ids), reverse=True)
            final_ids = [i for _, i in ranked[:RETRIEVAL_TOP_K]]
        else:
            final_ids = candidate_ids[:RETRIEVAL_TOP_K]

        latency_list.append((time.perf_counter() - t0) * 1000)
        retrieved_docs = [doc_ids[i] for i in final_ids]

        # Recall@5
        recall_list.append(int(any(d in relevant for d in retrieved_docs)))

        # MRR
        rr = 0.0
        for rank, d in enumerate(retrieved_docs, 1):
            if d in relevant:
                rr = 1.0 / rank
                break
        mrr_list.append(rr)

    return {
        "recall_at_5": round(float(np.mean(recall_list)), 4),
        "mrr":         round(float(np.mean(mrr_list)), 4),
        "latency_ms":  round(float(np.mean(latency_list)), 2),
        "num_queries": len(recall_list),
    }


# ── SQLite Logging ────────────────────────────────────────────────────────────

def log_result(config_id: str, reranker_name: str, metrics: dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    con = sqlite3.connect(SQLITE_DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS ablation_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            config_id TEXT, chunk_size INTEGER, overlap INTEGER,
            model_name TEXT, reranker TEXT,
            recall_at_5 REAL, mrr REAL, embed_time_sec REAL,
            memory_mb REAL, query_latency_ms REAL, num_queries INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    con.execute("""
        INSERT INTO ablation_results
        (config_id, chunk_size, overlap, model_name, reranker,
         recall_at_5, mrr, embed_time_sec, memory_mb, query_latency_ms, num_queries)
        VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)
    """, (
        config_id, BEST_CHUNK_SIZE, BEST_OVERLAP, BEST_EMBEDDING_MODEL, reranker_name,
        metrics["recall_at_5"], metrics["mrr"],
        metrics["latency_ms"], metrics["num_queries"]
    ))
    con.commit()
    con.close()
    print(f"  [sqlite] Logged: {config_id}")


# ── Chart ─────────────────────────────────────────────────────────────────────

def plot_reranker_chart(m1: dict, m2: dict):
    """
    Before/after bar chart for Recall@5, MRR, and Latency.
    Saves to results/week4_reranker_comparison.png
    """
    labels   = ["Recall@5", "MRR", "Latency (ms)"]
    no_rank  = [m1["recall_at_5"], m1["mrr"], m1["latency_ms"]]
    reranked = [m2["recall_at_5"], m2["mrr"], m2["latency_ms"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width / 2, no_rank,  width, label="No Reranker", color="#3498db", edgecolor="white")
    bars2 = ax.bar(x + width / 2, reranked, width, label="With Reranker", color="#e74c3c", edgecolor="white")

    # Value labels on bars
    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003,
                f"{h:.3f}" if h < 10 else f"{h:.1f}",
                ha="center", va="bottom", fontsize=9)

    # Target lines for Recall and MRR
    ax.axhline(y=0.80, xmin=0.02, xmax=0.36, color="green", linestyle="--",
               linewidth=1.2, label="Recall target (0.80)")
    ax.axhline(y=0.70, xmin=0.36, xmax=0.70, color="purple", linestyle="--",
               linewidth=1.2, label="MRR target (0.70)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_title(
        f"Week 4 — Reranker Impact\n"
        f"(chunk={BEST_CHUNK_SIZE}, overlap={BEST_OVERLAP}, model={BEST_EMBEDDING_MODEL})",
        fontsize=12
    )
    ax.legend(fontsize=9)
    ax.set_ylabel("Score / ms", fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "week4_reranker_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  [chart] Saved → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Week 4 — Reranking Experiment")
    print(f"Config: chunk={BEST_CHUNK_SIZE}, overlap={BEST_OVERLAP}, model={BEST_EMBEDDING_MODEL}")
    print("=" * 60)

    print("\n[1] Loading data...")
    corpus  = load_corpus()
    queries = load_queries()
    qrels   = load_qrels()
    print(f"  corpus={len(corpus)} | queries={len(queries)} | qrels={len(qrels)}")

    print("\n[2] Chunking corpus...")
    chunks, doc_ids = get_chunks(corpus)
    print(f"  {len(chunks)} chunks")

    print(f"\n[3] Loading embedder: {BEST_EMBEDDING_MODEL}")
    embedder = SentenceTransformer(BEST_EMBEDDING_MODEL)
    index    = get_index(chunks, embedder)
    print(f"  Index size: {index.ntotal} vectors")

    # Without reranker
    print("\n[4] Evaluating WITHOUT reranker...")
    m1 = evaluate(queries, qrels, embedder, index, chunks, doc_ids, reranker=None)
    print(f"  Recall@5={m1['recall_at_5']}  MRR={m1['mrr']}  Latency={m1['latency_ms']}ms")
    log_result("week4_no_reranker", "none", m1)

    # With reranker
    print(f"\n[5] Loading reranker: {RERANKER_MODEL}")
    reranker = CrossEncoder(RERANKER_MODEL)

    print(f"  Evaluating WITH reranker (fetch={RERANKER_TOP_K_FETCH} → top={RETRIEVAL_TOP_K})...")
    m2 = evaluate(queries, qrels, embedder, index, chunks, doc_ids, reranker=reranker)
    print(f"  Recall@5={m2['recall_at_5']}  MRR={m2['mrr']}  Latency={m2['latency_ms']}ms")
    log_result("week4_with_reranker", RERANKER_MODEL, m2)

    # Chart
    print("\n[6] Saving chart...")
    plot_reranker_chart(m1, m2)

    # Summary
    recall_gain   = round(m2["recall_at_5"] - m1["recall_at_5"], 4)
    latency_overhead = round(m2["latency_ms"] - m1["latency_ms"], 2)
    use_reranker  = m2["recall_at_5"] >= 0.80 and latency_overhead <= 400

    print("\n" + "=" * 60)
    print("WEEK 4 SUMMARY")
    print("=" * 60)
    print(f"{'Metric':<22} {'No Reranker':>12} {'With Reranker':>14}")
    print("-" * 50)
    print(f"{'Recall@5':<22} {m1['recall_at_5']:>12} {m2['recall_at_5']:>14}")
    print(f"{'MRR':<22} {m1['mrr']:>12} {m2['mrr']:>14}")
    print(f"{'Latency (ms)':<22} {m1['latency_ms']:>12} {m2['latency_ms']:>14}")
    print("-" * 50)
    print(f"{'Recall improvement':<22} {recall_gain:>+12.4f}")
    print(f"{'Latency overhead':<22} {latency_overhead:>+12.2f}ms")
    print(f"\n→ Set USE_RERANKER = {use_reranker} in config.py")

    # Write to report_notes.md
    with open("report_notes.md", "a") as f:
        f.write("\n\n## Week 4 — Reranker Decision\n")
        f.write(f"- Without reranker: Recall@5={m1['recall_at_5']}, MRR={m1['mrr']}, Latency={m1['latency_ms']}ms\n")
        f.write(f"- With reranker:    Recall@5={m2['recall_at_5']}, MRR={m2['mrr']}, Latency={m2['latency_ms']}ms\n")
        f.write(f"- Recall improvement: {recall_gain:+.4f}\n")
        f.write(f"- Latency overhead:   {latency_overhead:+.2f}ms\n")
        f.write(f"- Decision: USE_RERANKER = {use_reranker}\n")
    print("  report_notes.md updated.")