# ============================================================
# config.py — Central Configuration for Project 16
# INT450 — Retrieval Optimisation Study
# ============================================================

import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEXES_DIR = os.path.join(BASE_DIR, "indexes")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
AGENT_DIR = os.path.join(BASE_DIR, "agent")

BEIR_DATA_PATH = os.path.join(DATA_DIR, "scifact")       # BEIR SciFact dataset folder
CAMPUS_DATA_PATH = os.path.join(DATA_DIR, "campus")      # SASTRA campus PDFs (Week 6)
CAMPUS_QA_PATH = os.path.join(DATA_DIR, "campus_qa.csv") # SASTRA QA pairs (Week 6)
SQLITE_DB_PATH = os.path.join(RESULTS_DIR, "results.db") # SQLite DB for all logs

# --- Baseline Chunking Config (Week 1) ---
BASELINE_CHUNK_SIZE = 512
BASELINE_OVERLAP = 128 #from 64 to 128 after Week 1

# --- Ablation Search Space (Week 2 & 3) ---
CHUNK_SIZES = [256, 512, 1024]
OVERLAPS = [0, 64, 128]
EMBEDDING_MODELS = [
    "all-MiniLM-L6-v2",       # dim=384
    "all-mpnet-base-v2",       # dim=768
    "all-distilroberta-v1",    # dim=768
]

# --- Best Config (locked after ablation — updated in Week 2 & 3) ---
BEST_CHUNK_SIZE = 512          # updated after Week 2
BEST_OVERLAP = 128              # updated after Week 3
BEST_EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # updated after Week 3
USE_RERANKER = False           # updated after Week 4

# --- Reranker ---
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_TOP_K_FETCH = 20     # fetch top-20, rerank, return top-5
RETRIEVAL_TOP_K = 5

# --- Evaluation ---
BEIR_SPLIT = "test"
TOP_K_EVAL = 5                 # Recall@5, MRR@5
NUM_EVAL_QUERIES = 300         # BEIR SciFact test queries

# --- Agent ---
GROQ_MODEL = "llama-3.3-70b-versatile"
AGENT_MAX_ITERATIONS = 6

# --- Targets (from blueprint) ---
TARGET_RECALL_AT_5 = 0.80
TARGET_MRR = 0.70
TARGET_AGENT_ACCURACY = 0.75
TARGET_TOOL_SELECTION_RATE = 0.80
TARGET_RAGAS_FAITHFULNESS = 0.80