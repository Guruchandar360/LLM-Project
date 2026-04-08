# ============================================================
# embedder.py — Embedding & FAISS Index Builder
# INT450 — Retrieval Optimisation Study
# Week 1: Baseline pipeline
# ============================================================

import os
import json
import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from config import (
    INDEXES_DIR,
    BASELINE_CHUNK_SIZE,
    BASELINE_OVERLAP,
    BEST_EMBEDDING_MODEL,
    RETRIEVAL_TOP_K,
)

# Model name → embedding dimension map
MODEL_DIMS = {
    "all-MiniLM-L6-v2": 384,
    "all-mpnet-base-v2": 768,
    "all-distilroberta-v1": 768,
}


def get_index_path(chunk_size: int, overlap: int, model_name: str) -> str:
    """
    Returns a deterministic path for a FAISS index given its config.
    e.g. indexes/chunk512_ov64_MiniLM/
    """
    short_name = model_name.split("/")[-1].replace("all-", "").replace("-v2", "").replace("-v1", "")
    folder = f"chunk{chunk_size}_ov{overlap}_{short_name}"
    return os.path.join(INDEXES_DIR, folder)


def build_faiss_index(
    chunks: list,
    model_name: str = BEST_EMBEDDING_MODEL,
    chunk_size: int = BASELINE_CHUNK_SIZE,
    overlap: int = BASELINE_OVERLAP,
    batch_size: int = 64,
    force_rebuild: bool = False
) -> tuple:
    """
    Embeds all chunks and builds a FAISS IndexFlatIP index.
    Saves index + metadata to disk. Returns (index, chunks, model, embed_time_sec).

    Uses cosine similarity via normalize_L2 + IndexFlatIP.
    """
    os.makedirs(INDEXES_DIR, exist_ok=True)
    index_dir = get_index_path(chunk_size, overlap, model_name)
    index_file = os.path.join(index_dir, "index.faiss")
    meta_file = os.path.join(index_dir, "chunks_meta.json")

    # Load from disk if already built
    if not force_rebuild and os.path.exists(index_file) and os.path.exists(meta_file):
        print(f"[embedder] Loading existing index from {index_dir}")
        index = faiss.read_index(index_file)
        with open(meta_file, "r", encoding="utf-8") as f:
            saved_chunks = json.load(f)
        model = SentenceTransformer(model_name)
        return index, saved_chunks, model, 0.0

    print(f"[embedder] Building index: model={model_name}, chunk_size={chunk_size}, overlap={overlap}")
    model = SentenceTransformer(model_name)
    dim = MODEL_DIMS.get(model_name, model.get_sentence_embedding_dimension())

    texts = [c["text"] for c in chunks]

    # Embed in batches
    print(f"[embedder] Embedding {len(texts)} chunks in batches of {batch_size}...")
    start = time.time()
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        embs = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        all_embeddings.append(embs)
        if (i // batch_size) % 20 == 0:
            print(f"  ... {i + len(batch)}/{len(texts)} chunks embedded")

    embeddings = np.vstack(all_embeddings).astype("float32")
    embed_time = time.time() - start
    print(f"[embedder] Embedding done in {embed_time:.1f}s")

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    # Build IndexFlatIP
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"[embedder] FAISS index built — {index.ntotal} vectors, dim={dim}")

    # Save to disk
    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, index_file)
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    print(f"[embedder] Saved index to {index_dir}")

    return index, chunks, model, embed_time


def retrieve(
    query: str,
    index: faiss.IndexFlatIP,
    chunks: list,
    model: SentenceTransformer,
    top_k: int = RETRIEVAL_TOP_K
) -> list:
    """
    Retrieves top_k chunks for a given query.
    Returns list of dicts: [{chunk_id, doc_id, text, score}, ...]
    """
    query_emb = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_emb)

    scores, indices = index.search(query_emb, top_k)

    results = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
        if idx == -1:
            continue
        chunk = chunks[idx].copy()
        chunk["score"] = float(score)
        chunk["rank"] = rank + 1
        results.append(chunk)

    return results


if __name__ == "__main__":
    # Smoke test with dummy data
    from chunker import load_beir_corpus, chunk_corpus

    print("Loading corpus and chunking...")
    corpus = load_beir_corpus()
    chunks = chunk_corpus(corpus, chunk_size=BASELINE_CHUNK_SIZE, overlap=BASELINE_OVERLAP)

    index, chunks, model, embed_time = build_faiss_index(
        chunks,
        model_name="all-MiniLM-L6-v2",
        chunk_size=BASELINE_CHUNK_SIZE,
        overlap=BASELINE_OVERLAP,
        force_rebuild=False
    )

    print(f"\nEmbed time: {embed_time:.1f}s")
    print(f"Index size: {index.ntotal} vectors")

    # Test retrieval
    test_query = "What is the role of BRCA1 in DNA repair?"
    results = retrieve(test_query, index, chunks, model, top_k=5)

    print(f"\n--- Top 5 results for: '{test_query}' ---")
    for r in results:
        print(f"[{r['rank']}] Score: {r['score']:.4f} | doc_id: {r['doc_id']}")
        print(f"     {r['text'][:120]}...")