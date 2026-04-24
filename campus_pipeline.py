# ============================================================
# campus_pipeline.py — Week 6: SASTRA Campus Dataset Pipeline
# INT450 — Retrieval Optimisation Study
#
# Loads campus PDFs from data/campus/
# Chunks using best config (512/128 from Week 2)
# Embeds using best model (MiniLM from Week 3)
# Saves FAISS index to indexes/campus_MiniLM-L6/
# ============================================================

import os
import json
import time
import numpy as np
import faiss
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from config import (
    BEST_CHUNK_SIZE, BEST_OVERLAP, BEST_EMBEDDING_MODEL,
    INDEXES_DIR, CAMPUS_DATA_PATH
)

CAMPUS_INDEX_DIR  = os.path.join(INDEXES_DIR, "campus_MiniLM-L6")
CAMPUS_INDEX_FILE = os.path.join(CAMPUS_INDEX_DIR, "index.faiss")
CAMPUS_META_FILE  = os.path.join(CAMPUS_INDEX_DIR, "chunks_meta.json")


def load_campus_pdfs(campus_dir: str = CAMPUS_DATA_PATH) -> list:
    """
    Loads all PDFs from data/campus/ and extracts text per page.
    Returns list of dicts: {doc_id, text, source_file, page_number}
    """
    if not os.path.exists(campus_dir):
        raise FileNotFoundError(
            f"Campus PDF folder not found: {campus_dir}\n"
            f"Create it and place your PDFs there."
        )

    all_docs = []
    pdf_files = [f for f in os.listdir(campus_dir) if f.endswith(".pdf")]

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {campus_dir}")

    print(f"[campus_pipeline] Found {len(pdf_files)} PDF files:")
    for pdf_file in pdf_files:
        print(f"  - {pdf_file}")

    for pdf_file in pdf_files:
        pdf_path = os.path.join(campus_dir, pdf_file)
        try:
            reader = PdfReader(pdf_path)
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text and text.strip():
                    all_docs.append({
                        "doc_id":      f"{pdf_file}_p{page_num}",
                        "text":        text.strip(),
                        "source_file": pdf_file,
                        "page_number": page_num
                    })
        except Exception as e:
            print(f"  [WARNING] Could not read {pdf_file}: {e}")

    print(f"[campus_pipeline] Extracted {len(all_docs)} pages from {len(pdf_files)} PDFs")
    return all_docs


def chunk_campus_docs(docs: list) -> list:
    """
    Chunks campus documents using best config from Week 2.
    Returns list of chunk dicts with metadata preserved.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=BEST_CHUNK_SIZE,
        chunk_overlap=BEST_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []
    for doc in docs:
        raw_chunks = splitter.split_text(doc["text"])
        for i, chunk_text in enumerate(raw_chunks):
            all_chunks.append({
                "chunk_id":    f"{doc['doc_id']}_chunk_{i}",
                "doc_id":      doc["doc_id"],
                "text":        chunk_text,
                "source_file": doc["source_file"],
                "page_number": doc["page_number"],
                "chunk_size":  BEST_CHUNK_SIZE,
                "overlap":     BEST_OVERLAP
            })

    print(f"[campus_pipeline] Chunked → {len(all_chunks)} chunks "
          f"(chunk_size={BEST_CHUNK_SIZE}, overlap={BEST_OVERLAP})")
    return all_chunks


def build_campus_index(chunks: list, force_rebuild: bool = False) -> tuple:
    """
    Embeds campus chunks and builds FAISS index.
    Saves to indexes/campus_MiniLM-L6/
    Returns (index, chunks, model, embed_time)
    """
    os.makedirs(CAMPUS_INDEX_DIR, exist_ok=True)

    if not force_rebuild and os.path.exists(CAMPUS_INDEX_FILE):
        print(f"[campus_pipeline] Loading existing campus index from {CAMPUS_INDEX_DIR}")
        index = faiss.read_index(CAMPUS_INDEX_FILE)
        with open(CAMPUS_META_FILE, "r", encoding="utf-8") as f:
            saved_chunks = json.load(f)
        model = SentenceTransformer(BEST_EMBEDDING_MODEL)
        return index, saved_chunks, model, 0.0

    print(f"[campus_pipeline] Building campus index with {BEST_EMBEDDING_MODEL}...")
    model = SentenceTransformer(BEST_EMBEDDING_MODEL)
    dim   = model.get_sentence_embedding_dimension()

    texts = [c["text"] for c in chunks]

    start = time.time()
    print(f"[campus_pipeline] Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype="float32")
    embed_time = time.time() - start

    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, CAMPUS_INDEX_FILE)
    with open(CAMPUS_META_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    print(f"[campus_pipeline] Campus index built: {index.ntotal} vectors, dim={dim}")
    print(f"[campus_pipeline] Embed time: {embed_time:.1f}s")
    print(f"[campus_pipeline] Saved to {CAMPUS_INDEX_DIR}")

    return index, chunks, model, embed_time


if __name__ == "__main__":
    print("=" * 60)
    print("Week 6 — Campus Pipeline")
    print(f"  PDF folder : data/campus/")
    print(f"  Chunk size : {BEST_CHUNK_SIZE}, Overlap: {BEST_OVERLAP}")
    print(f"  Model      : {BEST_EMBEDDING_MODEL}")
    print("=" * 60)

    docs   = load_campus_pdfs()
    chunks = chunk_campus_docs(docs)
    index, chunks, model, embed_time = build_campus_index(chunks, force_rebuild=False)

    print(f"\n[campus_pipeline] Done.")
    print(f"  Total pages   : {len(docs)}")
    print(f"  Total chunks  : {len(chunks)}")
    print(f"  Index vectors : {index.ntotal}")
    print(f"\nNext: python campus_evaluator.py")