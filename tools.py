
# 4 @tool functions for the Week 5 ReAct agent
# Run directly to test all tools independently
# ============================================================

import time
import json
import os
import numpy as np
import faiss
from langchain.tools import tool
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    BEST_CHUNK_SIZE, BEST_OVERLAP, BEST_EMBEDDING_MODEL,
    RERANKER_MODEL, RERANKER_TOP_K_FETCH, RETRIEVAL_TOP_K
)


# ── Shared corpus (loaded once) ───────────────────────────────────────────────

_corpus = None

def _get_corpus() -> dict:
    global _corpus
    if _corpus is None:
        _corpus = {}
        with open("data/scifact/corpus.jsonl") as f:
            for line in f:
                doc = json.loads(line)
                _corpus[doc["_id"]] = doc["text"]
    return _corpus


def _make_chunks(chunk_size: int, overlap: int) -> tuple[list, list]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap
    )
    texts, doc_ids = [], []
    for doc_id, text in _get_corpus().items():
        for chunk in splitter.split_text(text):
            texts.append(chunk)
            doc_ids.append(doc_id)
    return texts, doc_ids


def _load_index(index_path: str, chunks: list, model_name: str) -> tuple[faiss.IndexFlatIP, SentenceTransformer]:
    embedder = SentenceTransformer(model_name)
    dim = embedder.get_sentence_embedding_dimension()
    if os.path.exists(index_path):
        return faiss.read_index(index_path), embedder
    print(f"  [index] Building {index_path} ...")
    emb = np.array(embedder.encode(chunks, batch_size=64, show_progress_bar=True), dtype="float32")
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(dim)
    index.add(emb)
    os.makedirs("indexes", exist_ok=True)
    faiss.write_index(index, index_path)
    return index, embedder


def _search(query: str, embedder: SentenceTransformer, index: faiss.IndexFlatIP,
            chunks: list, doc_ids: list, top_k: int) -> list[dict]:
    q = np.array(embedder.encode([query]), dtype="float32")
    faiss.normalize_L2(q)
    _, I = index.search(q, top_k)
    return [{"doc_id": doc_ids[i], "text": chunks[i]} for i in I[0]]


def _format_results(results: list[dict], label: str, latency_ms: float) -> str:
    lines = [f"[{label} | latency={latency_ms:.0f}ms]\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] doc_id={r['doc_id']}\n{r['text'][:300]}\n")
    return "\n".join(lines)


# ── Lazy singletons ───────────────────────────────────────────────────────────

_small_state: dict  = {}
_large_state: dict  = {}
_best_state: dict   = {}
_reranker: CrossEncoder | None = None


def _init_small():
    if not _small_state:
        print("[tools] Loading search_small (256/MiniLM)...")
        chunks, doc_ids = _make_chunks(256, 64)
        index, embedder = _load_index(
            "indexes/chunk256_ov64_MiniLM-L6-v2.faiss", chunks, "all-MiniLM-L6-v2"
        )
        _small_state.update(chunks=chunks, doc_ids=doc_ids, embedder=embedder, index=index)


def _init_large():
    if not _large_state:
        print("[tools] Loading search_large (1024/MPNet)...")
        chunks, doc_ids = _make_chunks(1024, 128)
        index, embedder = _load_index(
            "indexes/chunk1024_ov128_mpnet-base-v2.faiss", chunks, "all-mpnet-base-v2"
        )
        _large_state.update(chunks=chunks, doc_ids=doc_ids, embedder=embedder, index=index)


def _init_best():
    global _reranker
    if not _best_state:
        print(f"[tools] Loading search_reranked ({BEST_CHUNK_SIZE}/{BEST_EMBEDDING_MODEL})...")
        chunks, doc_ids = _make_chunks(BEST_CHUNK_SIZE, BEST_OVERLAP)
        short = BEST_EMBEDDING_MODEL.split("/")[-1]
        index_path = f"indexes/chunk{BEST_CHUNK_SIZE}_ov{BEST_OVERLAP}_{short}.faiss"
        index, embedder = _load_index(index_path, chunks, BEST_EMBEDDING_MODEL)
        _best_state.update(chunks=chunks, doc_ids=doc_ids, embedder=embedder, index=index)
    if _reranker is None:
        print(f"[tools] Loading reranker: {RERANKER_MODEL}")
        _reranker = CrossEncoder(RERANKER_MODEL)


# ── 4 Agent Tools ─────────────────────────────────────────────────────────────

@tool
def search_small(query: str) -> str:
    """
    Search for simple factual information — Who, What, When questions.
    Uses 256-token chunks with all-MiniLM-L6-v2 for fast, precise retrieval.
    """
    _init_small()
    t0 = time.perf_counter()
    results = _search(query, _small_state["embedder"], _small_state["index"],
                      _small_state["chunks"], _small_state["doc_ids"], RETRIEVAL_TOP_K)
    return _format_results(results, "search_small", (time.perf_counter() - t0) * 1000)


@tool
def search_large(query: str) -> str:
    """
    Search for complex, multi-part information — explain, compare, describe questions.
    Uses 1024-token chunks with all-mpnet-base-v2 for broad context retrieval.
    """
    _init_large()
    t0 = time.perf_counter()
    results = _search(query, _large_state["embedder"], _large_state["index"],
                      _large_state["chunks"], _large_state["doc_ids"], RETRIEVAL_TOP_K)
    return _format_results(results, "search_large", (time.perf_counter() - t0) * 1000)


@tool
def search_reranked(query: str) -> str:
    """
    Search for high-stakes information — rules, policies, deadlines.
    Uses best config (512/MiniLM) + CrossEncoder: fetches top-20, reranks to top-5.
    """
    _init_best()
    t0 = time.perf_counter()

    # Step 1: FAISS fetches top-20
    q = np.array(_best_state["embedder"].encode([query]), dtype="float32")
    faiss.normalize_L2(q)
    _, I = _best_state["index"].search(q, RERANKER_TOP_K_FETCH)
    candidate_ids = I[0].tolist()

    # Step 2: CrossEncoder re-scores → top-5
    scores = _reranker.predict([[query, _best_state["chunks"][i]] for i in candidate_ids])
    ranked = sorted(zip(scores, candidate_ids), reverse=True)
    top_ids = [i for _, i in ranked[:RETRIEVAL_TOP_K]]

    results = [{"doc_id": _best_state["doc_ids"][i], "text": _best_state["chunks"][i]} for i in top_ids]
    return _format_results(results, "search_reranked", (time.perf_counter() - t0) * 1000)


@tool
def verify_answer(answer_and_context: str) -> str:
    """
    Verify that an answer is faithful to the retrieved context.
    Input format: 'ANSWER | CONTEXT'
    Always call this after every search tool.
    """
    if "|" not in answer_and_context:
        return "[verify_answer] ERROR: Input must be 'ANSWER | CONTEXT'"

    answer, context = answer_and_context.split("|", 1)
    answer, context = answer.strip(), context.strip()

    # Simple keyword overlap faithfulness check (no API needed)
    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())
    
    common = answer_words.intersection(context_words)
    if len(answer_words) == 0:
        score = 0.0
    else:
        score = round(len(common) / len(answer_words), 4)

    verdict = "PASS ✅" if score >= 0.50 else "FAIL ❌"
    return (
        f"[verify_answer]\n"
        f"  Faithfulness : {score:.4f}\n"
        f"  Target       : >= 0.50\n"
        f"  Verdict      : {verdict}"
    )


# ── Independent test runner ───────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Week 4 — Testing all 4 tools independently")
    print("=" * 60)

    print("\n[Tool 1] search_small — simple factual query")
    result_small = search_small.invoke("What is SARS-CoV-2?")
    print(result_small[:500])

    print("\n[Tool 2] search_large — complex query")
    result_large = search_large.invoke("Explain how mRNA vaccines activate the immune system")
    print(result_large[:500])

    print("\n[Tool 3] search_reranked — policy/rule query")
    result_reranked = search_reranked.invoke("What are the eligibility rules for clinical trial enrollment?")
    print(result_reranked[:500])

    print("\n[Tool 4] verify_answer — faithfulness check")
    verification_result = verify_answer.invoke(
        "mRNA vaccines teach cells to produce a spike protein that triggers an immune response | "
        "mRNA vaccines deliver genetic instructions so that cells produce a spike protein, "
        "which the immune system learns to recognise and fight against future infection."
    )
    print(verification_result)
        # Save all outputs to file
    output_text = "Week 4 Output\n"

    output_text += "\n[Tool 1 Results]\n"
    output_text += str(result_small) + "\n"

    output_text += "\n[Tool 2 Results]\n"
    output_text += str(result_large) + "\n"

    output_text += "\n[Tool 3 Results]\n"
    output_text += str(result_reranked) + "\n"

    output_text += "\n[Tool 4 Results]\n"
    output_text += str(verification_result) + "\n"

    with open("output.txt", "w", encoding="utf-8") as f:
        f.write(output_text)

    print("\n" + "=" * 60)
    print("All 4 tools tested. Ready for Week 5 — agent/agent.py")
    print("=" * 60)
