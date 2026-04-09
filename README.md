# Project 16 — Retrieval Optimisation Study with Retrieval Strategy Agent
**INT450 — LLMs & Agentic AI | SASTRA Deemed University | Even Semester 2025–26**
**Team: 3 Members | Duration: 7 Weeks**

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Project Architecture](#project-architecture)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Setup & Installation](#setup--installation)
6. [Week-by-Week Progress](#week-by-week-progress)
7. [Results So Far](#results-so-far)
8. [Upcoming Work](#upcoming-work)
9. [Target Metrics](#target-metrics)

---

## Problem Statement

Most RAG (Retrieval-Augmented Generation) systems are deployed with default settings — a fixed chunk size, a single embedding model, and no reranking layer. These defaults are never questioned or measured. As a result, retrieval quality is suboptimal and teams have no data to justify their configuration choices.

This project:
1. **Systematically identifies** the optimal retrieval configuration through rigorous ablation across chunk size, overlap, embedding model, and reranking
2. **Packages those findings** into a Retrieval Strategy Agent that dynamically selects the best retrieval approach based on query type — rather than using a one-size-fits-all configuration
3. **Validates findings** on two datasets: BEIR SciFact (industry-standard benchmark) and 200 manually-created SASTRA campus QA pairs

---

## Project Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────┐
│           Retrieval Strategy Agent           │
│         (LangChain ReAct + Groq LLM)        │
│                                             │
│  Query Type Classifier (system prompt)      │
│       │                                     │
│       ├── factual  → search_small()         │
│       ├── complex  → search_large()         │
│       ├── policy   → search_reranked()      │
│       └── always   → verify_answer()        │
└─────────────────────────────────────────────┘
         │              │              │
         ▼              ▼              ▼
   FAISS Index    FAISS Index    FAISS Index
   256 + MiniLM   1024 + MPNet   Best + Reranker
         │
         ▼
   Retrieved Chunks → LLM → Cited Answer + Ragas Score
```

**Data Flow (bottom layer):**
```
corpus.jsonl (5,183 docs)
    → chunker.py      (RecursiveCharacterTextSplitter)
    → embedder.py     (SentenceTransformer + FAISS IndexFlatIP)
    → evaluator.py    (Recall@5 + MRR over 300 queries)
    → results.db      (SQLite — every result logged with config_id)
```

---

## Tech Stack

| Component | Tool | Version | Purpose |
|-----------|------|---------|---------|
| Agent Framework | LangChain | >=0.2 | ReAct loop, @tool decorator, AgentExecutor |
| LLM Backend | Groq API (free) | — | Llama 3.3 70B — no GPU needed |
| Vector Store | FAISS (faiss-cpu) | 1.8.0 | IndexFlatIP + normalize_L2 for cosine similarity |
| Embedding Models | Sentence-Transformers | >=2.7 | MiniLM, MPNet, DistilRoBERTa |
| Reranker | CrossEncoder ms-marco | HuggingFace | Second-pass re-scoring of top-20 results |
| RAG Evaluation | Ragas | >=0.1.9 | Faithfulness metric for agent answer verification |
| Benchmark | BEIR SciFact | latest | 5,183 docs, 300 queries, ground-truth labels |
| Experiment Logging | SQLite (results.db) | built-in | All ablation + agent results, queryable with pandas |
| Dashboard | Streamlit | >=1.34 | 5-panel evaluation dashboard with live agent demo |
| Chunking | langchain-text-splitters | >=0.2 | RecursiveCharacterTextSplitter |
| System Monitoring | psutil | latest | Memory usage measurement per model |

---

## Project Structure

```
LLM-Project/
│
├── config.py                       # All constants, paths, locked best config values
├── chunker.py                      # BEIR loader + RecursiveCharacterTextSplitter
├── embedder.py                     # SentenceTransformer embedder + FAISS IndexFlatIP
├── evaluator.py                    # Recall@5, MRR computation + SQLite logging
├── setup_data.py                   # One-time BEIR SciFact download
├── requirements.txt                # All dependencies
├── README.md                       # This file
│
├── ablation_runner.py              # Week 2: loops 9 chunk configs, logs all results
├── visualize.py                    # Week 2: heatmap + bar chart + scatter plot
│
├── embedding_comparison.py         # Week 3: compares 3 embedding models (4 metrics)
├── visualize_week3.py              # Week 3: radar chart + 4-panel metric bars
│
├── reranker.py                     # Week 4: CrossEncoder reranker (coming)
├── tools.py                        # Week 4: 4 LangChain agent tools (coming)
│
├── agent/
│   └── agent.py                    # Week 5: full ReAct agent (coming)
│
├── data/
│   ├── scifact/
│   │   ├── corpus.jsonl            # 5,183 scientific documents
│   │   ├── queries.jsonl           # 300 test queries
│   │   └── qrels/test.tsv          # Ground-truth relevance labels
│   └── campus/                     # SASTRA campus PDFs (Week 6)
│
├── indexes/                        # FAISS indexes — one per config, saved to disk
│   ├── chunk256_ov0_MiniLM-L6/
│   ├── chunk256_ov64_MiniLM-L6/
│   ├── chunk256_ov128_MiniLM-L6/
│   ├── chunk512_ov0_MiniLM-L6/
│   ├── chunk512_ov64_MiniLM-L6/    ← baseline
│   ├── chunk512_ov128_MiniLM-L6/   ← BEST (Week 2 winner)
│   ├── chunk1024_ov0_MiniLM-L6/
│   ├── chunk1024_ov64_MiniLM-L6/
│   └── chunk1024_ov128_MiniLM-L6/
│
└── results/
    ├── results.db                          # SQLite — all experiment logs
    ├── week2_heatmap_recall_at_5.png       # Chunk ablation heatmap
    ├── week2_heatmap_mrr.png
    ├── week2_bar_chart.png                 # 9 configs ranked
    ├── week2_recall_vs_mrr.png             # Scatter plot
    ├── week2_chunking_ablation.csv
    ├── week3_radar_chart.png               # 3 models on 4 axes
    ├── week3_metric_bars.png               # 4-panel bar chart
    └── week3_embedding_comparison.csv
```

---

## Setup & Installation

### 1. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
pip install langchain-text-splitters psutil
```

### 3. Download BEIR SciFact (run once)
```bash
python setup_data.py
```

### 4. Run in order
```bash
python evaluator.py             # Week 1: baseline
python ablation_runner.py       # Week 2: 9 chunk configs
python visualize.py             # Week 2: charts
python embedding_comparison.py  # Week 3: 3 embedding models
python visualize_week3.py       # Week 3: radar chart
```

---

## Week-by-Week Progress

### ✅ Week 1 — Foundation & Baseline

**What was built:** Full RAG pipeline — `chunker.py`, `embedder.py`, `evaluator.py`, `config.py`, `results.db`

**Baseline Result:**

| Metric | Score | Blueprint Predicted |
|--------|-------|-------------------|
| Recall@5 | **0.7300** | ~0.62 |
| MRR | **0.6122** | ~0.54 |
| Avg Latency | 17.9 ms | <500ms ✅ |
| Vectors indexed | 20,277 | — |

> Beat predicted baseline by +0.11 on Recall@5.

---

### ✅ Week 2 — Chunking Ablation

**What was built:** `ablation_runner.py`, `visualize.py` — automated 9-config loop with heatmap and bar chart

**Full Results (ranked by Recall@5):**

| Rank | Chunk Size | Overlap | Recall@5 | MRR |
|------|-----------|---------|----------|-----|
| 🥇 | 512 | **128** | **0.7367** | 0.6162 |
| 🥈 | 512 | 0 | 0.7333 | 0.6148 |
| 🥉 | 256 | 64 | 0.7300 | 0.6319 |
| 4 | 256 | 128 | 0.7267 | 0.6264 |
| 5 | 512 | 64 | 0.7300 | 0.6122 |
| 6 | 1024 | 128 | 0.7267 | 0.5916 |
| 7 | 1024 | 64 | 0.7200 | 0.5874 |
| 8 | 256 | 0 | 0.7200 | 0.6236 |
| 9 | 1024 | 0 | 0.7167 | 0.5861 |

**Locked:** `BEST_CHUNK_SIZE = 512`, `BEST_OVERLAP = 128`

**Key finding:** chunk_size=1024 consistently underperforms — larger chunks dilute the embedding vector. Overlap=128 helps by preserving context at chunk boundaries.

---

### ✅ Week 3 — Embedding Model Comparison

**What was built:** `embedding_comparison.py`, `visualize_week3.py` — 4-metric comparison with radar chart

**Results:**

| Model | Recall@5 | MRR | Embed Time | Memory | Latency |
|-------|----------|-----|-----------|--------|---------|
| **MiniLM-L6-v2** | **0.7300** | 0.6122 | ~0s (cached) | **68.9 MB** | **13.8 ms** |
| DistilRoBERTa-v1 | 0.7267 | **0.6141** | 1496s | 182.3 MB | 65.1 ms |
| mpnet-base-v2 | 0.7167 | 0.6073 | 2729s | 994.3 MB | 49.8 ms |

**Locked:** `BEST_EMBEDDING_MODEL = "all-MiniLM-L6-v2"` (no change from baseline)

**Key finding:** MiniLM wins on Recall@5 and dominates all efficiency metrics. MPNet uses 14× more memory with lower Recall@5 — larger embedding dimension (768 vs 384) did not help on SciFact. MiniLM's 13.8ms latency is production-ready.

---

### 🔜 Week 4 — Reranking + Tool Definitions

**Goal:** Implement CrossEncoder reranker. Measure quality vs latency. Define all 4 agent tools.

**Planned:** `reranker.py`, `tools.py`

**What will be measured:**
- Recall@5 and latency: reranker ON vs OFF
- recall_improvement and latency_overhead documented

---

### 🔜 Week 5 — Agent Build

**Goal:** Full LangChain ReAct Agent. 30-question evaluation.

**Agent design:**
- LLM: `llama-3.3-70b-versatile` via Groq (free tier)
- 4 tools: `search_small()`, `search_large()`, `search_reranked()`, `verify_answer()`
- `AgentExecutor(max_iterations=4, verbose=True, handle_parsing_errors=True)`
- 30 test questions: 10 simple + 10 complex + 10 policy/rules

---

### 🔜 Week 6 — SASTRA Campus Dataset

**Goal:** 200 SASTRA campus QA pairs. Cross-dataset generalisation test.

| Member | Source | Count |
|--------|--------|-------|
| Member 1 | Syllabus + course handouts | 70 pairs |
| Member 2 | Academic rules, calendar, attendance | 65 pairs |
| Member 3 | Hostel rules, fee structure + unanswerable | 65 pairs |

**CSV format:** `question, answer, source_document, page_number, difficulty`

---

### 🔜 Week 7 — Dashboard, Report & Submission

**5-panel Streamlit dashboard:**
1. Chunking heatmap
2. Embedding radar chart
3. Reranking before/after bar chart
4. BEIR vs Campus cross-dataset comparison
5. Live Agent Demo with tool call log

**Final deliverables:** Streamlit dashboard + report PDF + demo video (5-8 min) + 12-15 slide presentation + GitHub tag `v7-final-submission`

---

## Results So Far

| Stage | Config | Recall@5 | MRR |
|-------|--------|----------|-----|
| ✅ Week 1 Baseline | 512/64, MiniLM | 0.7300 | 0.6122 |
| ✅ Week 2 Best Chunk | 512/128, MiniLM | **0.7367** | 0.6162 |
| ✅ Week 3 Best Embedding | 512/128, MiniLM (confirmed) | 0.7300 | 0.6122 |
| 🔜 Week 4 + Reranker | 512/128, MiniLM + CrossEncoder | TBD | TBD |
| 🔜 Week 6 Campus | 512/128, MiniLM | TBD | TBD |

**Blueprint expected progression:**
```
~0.62 → ~0.73 → ~0.79 → ~0.84+
```
**Actual progression:**
```
0.73 → 0.7367 → 0.73 → TBD (reranker expected to jump significantly)
```

---

## Target Metrics

| Metric | Target | Current Best | Status |
|--------|--------|-------------|--------|
| Recall@5 | > 0.80 | 0.7367 | 🔜 Reranker needed |
| MRR | > 0.70 | 0.6319 | 🔜 Reranker needed |
| Query Latency | < 500ms | 13.8ms | ✅ |
| Reranker Overhead | < 400ms | TBD | 🔜 Week 4 |
| Agent Accuracy | > 75% | TBD | 🔜 Week 5 |
| Tool Selection Rate | > 80% | TBD | 🔜 Week 5 |
| Ragas Faithfulness | > 0.80 | TBD | 🔜 Week 5 |

---

## Key Design Decisions

- **FAISS IndexFlatIP + normalize_L2** — cosine similarity; fast and exact for this dataset size
- **One index per config saved to disk** — ablation runner is fully resumable; no re-embedding
- **config.py as single source of truth** — downstream code reads from it; one place to update after each week
- **Groq free tier** — LLM backend without GPU or compute cost
- **SQLite results.db** — every experiment reproducible and traceable to a config_id
- **langchain-text-splitters** — correct import path for LangChain >=0.2 (not `langchain.text_splitter`)
