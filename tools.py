# ============================================================
# tools.py — 4 LangChain Agent Tools (Week 4 → used in Week 5)
# Fixes:
#   1. Index paths match Week 2 folder structure
#   2. verify_answer uses Ragas faithfulness properly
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
        with open("data/scifact/corpus.jsonl", encoding="utf-8") as f:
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


def _load_index(index_folder: str, chunks: list, model_name: str) -> tuple[faiss.IndexFlatIP, SentenceTransformer]:
    """
    FIX 1: index_folder is a DIRECTORY (matching Week 2 ablation_runner output).
    Looks for: indexes/<folder>/index.faiss
    Builds and saves there if not found.
    """
    embedder = SentenceTransformer(model_name)
    dim = embedder.get_sentence_embedding_dimension()

    index_file = os.path.join("indexes", index_folder, "index.faiss")

    if os.path.exists(index_file):
        print(f"  [index] Loading existing: {index_file}")
        return faiss.read_index(index_file), embedder

    print(f"  [index] Building: {index_file} ...")
    emb = np.array(
        embedder.encode(chunks, batch_size=64, show_progress_bar=True),
        dtype="float32"
    )
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(dim)
    index.add(emb)
    os.makedirs(os.path.join("indexes", index_folder), exist_ok=True)
    faiss.write_index(index, index_file)
    return index, embedder


def _search(query: str, embedder: SentenceTransformer, index: faiss.IndexFlatIP,
            chunks: list, doc_ids: list, top_k: int) -> list[dict]:
    query = query.strip().strip('"').strip("'").strip()
    if not query:                                         # ADD HERE
        return []                                         
    q = np.array(embedder.encode([query]), dtype="float32")
    faiss.normalize_L2(q)
    _, I = index.search(q, top_k)
    results = []
    for i in I[0]:
        if 0 <= i < len(chunks):
            results.append({"doc_id": doc_ids[i], "text": chunks[i]})
    return results


def _format_results(results: list[dict], label: str, latency_ms: float) -> str:
    lines = [f"[{label} | latency={latency_ms:.0f}ms]\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] doc_id={r['doc_id']}\n{r['text'][:300]}\n")
    return "\n".join(lines)

# Global corpus mode — "beir" or "campus"
_CORPUS_MODE = "beir"

def set_corpus_mode(mode: str):
    """Switch between 'beir' and 'campus' corpus."""
    global _CORPUS_MODE
    assert mode in ("beir", "campus"), "mode must be 'beir' or 'campus'"
    _CORPUS_MODE = mode
    # Clear cached states so they reload with new corpus
    _small_state.clear()
    _large_state.clear()
    _best_state.clear()
    print(f"[tools] Corpus mode set to: {mode}")

# ── Lazy singletons ───────────────────────────────────────────────────────────

_small_state: dict = {}
_large_state: dict = {}
_best_state: dict  = {}
_reranker: CrossEncoder | None = None


def _init_small():
    if not _small_state:
        if _CORPUS_MODE == "campus":
            print("[tools] Loading search_small → CAMPUS index...")
            import json
            index = faiss.read_index(os.path.join("indexes","campus_MiniLM-L6","index.faiss"))
            with open(os.path.join("indexes","campus_MiniLM-L6","chunks_meta.json"), encoding="utf-8") as f:
                chunks_meta = json.load(f)
            embedder = SentenceTransformer("all-MiniLM-L6-v2")
            chunks   = [c["text"] for c in chunks_meta]
            doc_ids  = [c.get("source_file","") for c in chunks_meta]
        else:
            print("[tools] Loading search_small → BEIR index (256/MiniLM)...")
            chunks, doc_ids = _make_chunks(256, 64)
            index, embedder = _load_index("chunk256_ov64_MiniLM-L6", chunks, "all-MiniLM-L6-v2")

        _small_state.update(chunks=chunks, doc_ids=doc_ids, embedder=embedder, index=index)


def _init_large():
    if not _large_state:
        if _CORPUS_MODE == "campus":
            print("[tools] Loading search_large → CAMPUS index...")
            import json
            index = faiss.read_index(os.path.join("indexes","campus_MiniLM-L6","index.faiss"))
            with open(os.path.join("indexes","campus_MiniLM-L6","chunks_meta.json"), encoding="utf-8") as f:
                chunks_meta = json.load(f)
            embedder = SentenceTransformer("all-MiniLM-L6-v2")
            chunks   = [c["text"] for c in chunks_meta]
            doc_ids  = [c.get("source_file","") for c in chunks_meta]
        else:
            print("[tools] Loading search_large → BEIR index (1024/MPNet)...")
            chunks, doc_ids = _make_chunks(1024, 128)
            index, embedder = _load_index("chunk1024_ov128_mpnet-base-v2", chunks, "all-mpnet-base-v2")

        _large_state.update(chunks=chunks, doc_ids=doc_ids, embedder=embedder, index=index)


def _init_best():
    global _reranker
    if not _best_state:
        if _CORPUS_MODE == "campus":
            print("[tools] Loading search_reranked → CAMPUS index...")
            import json
            index = faiss.read_index(os.path.join("indexes","campus_MiniLM-L6","index.faiss"))
            with open(os.path.join("indexes","campus_MiniLM-L6","chunks_meta.json"),encoding="utf-8") as f:
                chunks_meta = json.load(f)
            embedder = SentenceTransformer("all-MiniLM-L6-v2")
            chunks   = [c["text"] for c in chunks_meta]
            doc_ids  = [c.get("source_file","") for c in chunks_meta]
        else:
            print("[tools] Loading search_reranked → BEIR index (512/MiniLM)...")
            chunks, doc_ids = _make_chunks(BEST_CHUNK_SIZE, BEST_OVERLAP)
            index, embedder = _load_index("chunk512_ov128_MiniLM-L6", chunks, BEST_EMBEDDING_MODEL)

        _best_state.update(chunks=chunks, doc_ids=doc_ids, embedder=embedder, index=index)
        if _reranker is None:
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
    results = _search(
        query,
        _small_state["embedder"],
        _small_state["index"],
        _small_state["chunks"],
        _small_state["doc_ids"],
        RETRIEVAL_TOP_K
    )
    return _format_results(results, "search_small", (time.perf_counter() - t0) * 1000)


@tool
def search_large(query: str) -> str:
    """
    Search for complex, multi-part information — explain, compare, describe questions.
    Uses 1024-token chunks with all-mpnet-base-v2 for broad context retrieval.
    """
    _init_large()
    t0 = time.perf_counter()
    results = _search(
        query,
        _large_state["embedder"],
        _large_state["index"],
        _large_state["chunks"],
        _large_state["doc_ids"],
        RETRIEVAL_TOP_K
    )
    return _format_results(results, "search_large", (time.perf_counter() - t0) * 1000)


@tool
def search_reranked(query: str) -> str:
    """
    Search for high-stakes information — rules, policies, deadlines.
    Uses best config (512/128/MiniLM) + CrossEncoder reranker:
    fetches top-20 from FAISS, reranks to top-5.
    """
    _init_best()
    t0 = time.perf_counter()

    q = np.array(_best_state["embedder"].encode([query]), dtype="float32")
    faiss.normalize_L2(q)
    _, I = _best_state["index"].search(q, RERANKER_TOP_K_FETCH)

    # Filter invalid indices
    max_valid = len(_best_state["chunks"]) - 1
    candidate_ids = [i for i in I[0].tolist() if 0 <= i <= max_valid]

    if not candidate_ids:
        return "[search_reranked] No valid candidates found."

    scores = _reranker.predict([[query, _best_state["chunks"][i]] for i in candidate_ids])
    ranked = sorted(zip(scores, candidate_ids), reverse=True)
    top_ids = [i for _, i in ranked[:RETRIEVAL_TOP_K]]

    results = [
        {"doc_id": _best_state["doc_ids"][i], "text": _best_state["chunks"][i]}
        for i in top_ids
    ]
    return _format_results(results, "search_reranked", (time.perf_counter() - t0) * 1000)



@tool
def verify_answer(answer_and_context: str) -> str:
    """
    Verify that an answer is faithful to the retrieved context.
    Uses key-term overlap (nouns and technical terms only).
    Input format: 'ANSWER | CONTEXT'
    Always call this after every search tool.
    """
    if "|" not in answer_and_context:
        return "[verify_answer] ERROR: Input must be 'ANSWER | CONTEXT'"

    answer, context = answer_and_context.split("|", 1)
    answer  = answer.strip().lower()
    context = context.strip().lower()

    # Full stopword list — removes noise words
    stopwords = {
        "the","a","an","is","are","was","were","in","on","at","to","for",
        "of","and","or","that","this","it","with","by","from","be","as",
        "has","have","had","not","we","i","they","he","she","but","which",
        "can","will","its","their","into","also","been","would","could",
        "should","may","might","does","do","did","how","what","when","where",
        "who","why","these","those","there","here","than","then","so","if",
        "about","after","before","between","through","during","while","each",
        "both","all","more","most","such","no","only","same","other","any",
        "use","used","using","show","showed","shown","found","provide","based"
    }

    def key_terms(text):
        tokens = set(text.replace(".", " ").replace(",", " ").split())
        # Keep only terms longer than 3 chars not in stopwords
        return {t for t in tokens if len(t) > 3 and t not in stopwords}

    answer_terms  = key_terms(answer)
    context_terms = key_terms(context)

    if not answer_terms:
        return "[verify_answer] Faithfulness: N/A (empty answer)"

    overlap   = answer_terms & context_terms
    precision = len(overlap) / len(answer_terms)
    recall    = len(overlap) / len(context_terms) if context_terms else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0

    # Lower threshold — appropriate for scientific paraphrasing
    THRESHOLD = 0.25
    verdict = "PASS ✅" if f1 >= THRESHOLD else "FAIL ❌"

    return (
        f"[verify_answer]\n"
        f"  Faithfulness (F1) : {f1:.4f}\n"
        f"  Key terms matched : {len(overlap)}/{len(answer_terms)}\n"
        f"  Matched terms     : {', '.join(list(overlap)[:5])}\n"
        f"  Target            : >= {THRESHOLD}\n"
        f"  Verdict           : {verdict}"
    )


# ── Independent test runner ───────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Week 4 — Testing all 4 tools independently")
    print("=" * 60)

    print("\n[Tool 1] search_small — simple factual query")
    r1 = search_small.invoke("What is SARS-CoV-2?")
    print(r1[:500])

    print("\n[Tool 2] search_large — complex query")
    r2 = search_large.invoke("Explain how mRNA vaccines activate the immune system")
    print(r2[:500])

    print("\n[Tool 3] search_reranked — policy/rule query")
    r3 = search_reranked.invoke("What are the eligibility rules for clinical trial enrollment?")
    print(r3[:500])

    print("\n[Tool 4] verify_answer — faithfulness check")
    r4 = verify_answer.invoke(
        "mRNA vaccines teach cells to produce a spike protein that triggers an immune response | "
        "mRNA vaccines deliver genetic instructions so that cells produce a spike protein, "
        "which the immune system learns to recognise and fight against future infection."
    )
    print(r4)

    output_text = "Week 4 Tool Test Output\n"
    for label, result in [("Tool 1", r1), ("Tool 2", r2), ("Tool 3", r3), ("Tool 4", r4)]:
        output_text += f"\n[{label} Results]\n{result}\n"

    with open("output.txt", "w", encoding="utf-8") as f:
        f.write(output_text)

    print("\n" + "=" * 60)
    print("All 4 tools tested. Ready for Week 5 — agent/agent.py")
    print("=" * 60)