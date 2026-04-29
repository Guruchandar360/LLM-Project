# Project 16 — Retrieval Optimisation Study with Retrieval Strategy Agent
**INT450 — LLMs & Agentic AI | SASTRA Deemed University | Even Semester 2025–26**
**Team: 3 Members | Duration: 7 Weeks | Status: COMPLETE ✅**

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Project Architecture](#project-architecture)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Setup & Installation](#setup--installation)
6. [Week-by-Week Progress](#week-by-week-progress)
7. [Final Results](#final-results)
8. [Key Design Decisions](#key-design-decisions)
9. [Running the Dashboard](#running-the-dashboard)

---

## Problem Statement

Most RAG (Retrieval-Augmented Generation) systems are deployed with default settings — a fixed chunk size, a single embedding model, and no reranking layer. These defaults are never questioned or measured. As a result, retrieval quality is suboptimal and teams have no data to justify their configuration choices.

This project:
1. **Systematically identifies** the optimal retrieval configuration through rigorous ablation across chunk size, overlap, embedding model, and reranking
2. **Packages those findings** into a Retrieval Strategy Agent that dynamically selects the best retrieval approach based on query type — rather than using a one-size-fits-all configuration
3. **Validates findings** on two datasets: BEIR SciFact (industry-standard benchmark) and 200 manually-created SASTRA campus QA pairs
4. **Delivers** a 5-panel Streamlit dashboard with live agent demo supporting both BEIR and campus corpora

---

## Project Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────┐
│           Retrieval Strategy Agent               │
│      (LangChain ReAct + Groq Llama 3.3 70B)     │
│                                                 │
│  Query Type Classifier (system prompt)          │
│       │                                         │
│       ├── factual   → search_small()            │
│       ├── complex   → search_large()            │
│       └── policy    → search_reranked()         │
│                                                 │
│  [Corpus Mode Switch: BEIR ↔ Campus]            │
└─────────────────────────────────────────────────┘
         │              │              │
         ▼              ▼              ▼
   FAISS Index    FAISS Index    FAISS Index
   256 + MiniLM   1024 + MPNet   512 + MiniLM
   (factual)      (complex)      + CrossEncoder
                                 (policy)
         │
         ▼
   Retrieved Chunks → LLM → Cited Answer
         │
         ▼
   verify_answer() → Faithfulness Score (F1)
```

**Data Flow:**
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
| Agent Framework | LangChain | 0.2.17 | ReAct loop, @tool decorator, AgentExecutor |
| LLM Backend | Groq API (free) | — | Llama 3.3 70B — no GPU needed |
| Local LLM | Ollama llama3.1 | — | Fallback when Groq rate-limited |
| Vector Store | FAISS (faiss-cpu) | 1.8.0 | IndexFlatIP + normalize_L2 for cosine similarity |
| Embedding Models | Sentence-Transformers | >=2.7 | MiniLM, MPNet, DistilRoBERTa |
| Reranker | CrossEncoder ms-marco-MiniLM-L-6-v2 | HuggingFace | Second-pass re-scoring of top-20 results |
| RAG Evaluation | Token F1 (custom) | — | Lightweight faithfulness proxy in verify_answer() |
| Benchmark | BEIR SciFact | latest | 5,183 docs, 300 queries, ground-truth labels |
| Experiment Logging | SQLite (results.db) | built-in | All ablation + agent results, queryable with pandas |
| Dashboard | Streamlit | >=1.34 | 5-panel evaluation dashboard with live agent demo |
| Chunking | langchain-text-splitters | 0.2.x | RecursiveCharacterTextSplitter |
| PDF Loader | pypdf | latest | Campus PDF text extraction |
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
├── requirements.txt
├── README.md
│
├── ablation_runner.py              # Week 2: 9 chunk configs automated loop
├── visualize.py                    # Week 2: heatmap + bar chart + scatter
│
├── embedding_comparison.py         # Week 3: 3 models × 4 metrics
├── visualize_week3.py              # Week 3: radar chart + 4-panel metric bars
│
├── reranker.py                     # Week 4: CrossEncoder experiment
├── tools.py                        # Week 4: 4 LangChain tools + corpus mode switch
│
├── campus_pipeline.py              # Week 6: campus PDF loader + FAISS builder
├── campus_evaluator.py             # Week 6: campus QA evaluation + cross-dataset
├── campus_visualize.py             # Week 6: cross-dataset charts
│
├── dashboard.py                    # Week 7: 5-panel Streamlit dashboard
│
├── agent/
│   ├── agent.py                    # Week 5: full ReAct agent (Groq + Ollama)
│   └── compute_accuracy.py         # manual accuracy review helper
│
├── data/
│   ├── scifact/
│   │   ├── corpus.jsonl            # 5,183 scientific documents
│   │   ├── queries.jsonl           # 300 test queries
│   │   └── qrels/test.tsv          # Ground-truth relevance labels
│   ├── campus/                     # 7 SASTRA PDFs
│   └── campus_qa.csv               # 200 QA pairs (180 answerable + 20 unanswerable)
│
├── indexes/
│   ├── chunk256_ov64_MiniLM-L6/    # search_small BEIR index
│   ├── chunk512_ov128_MiniLM-L6/   # BEST config (Week 2 winner) + search_reranked
│   ├── chunk1024_ov128_mpnet-base-v2/  # search_large BEIR index
│   └── campus_MiniLM-L6/           # campus index (all 3 tools in campus mode)
│
└── results/
    ├── results.db                          # SQLite — all experiment + agent logs
    ├── week2_heatmap_recall_at_5.png
    ├── week2_heatmap_mrr.png
    ├── week2_bar_chart.png
    ├── week2_recall_vs_mrr.png
    ├── week2_chunking_ablation.csv
    ├── week3_radar_chart.png
    ├── week3_metric_bars.png
    ├── week3_embedding_comparison.csv
    ├── week4_reranker_comparison.png
    ├── week5_agent_results.json
    ├── week6_cross_dataset_comparison.csv
    ├── week6_cross_dataset_bar.png
    ├── week6_difficulty_breakdown.png
    ├── week6_source_breakdown.png
    └── week6_campus_summary.json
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
pip install langchain==0.2.17 langchain-core==0.2.43 langchain-community==0.2.17
pip install langchain-groq==0.1.9 langchain-ollama==0.1.3
pip install faiss-cpu==1.8.0 sentence-transformers>=2.7
pip install beir ragas>=0.1.9 streamlit>=1.34
pip install pypdf psutil pandas numpy matplotlib seaborn
pip install langchain-text-splitters python-dotenv
```

### 3. Configure API keys
```bash
# Create .env file
echo GROQ_API_KEY=your_groq_key_here > .env
# Free key at: https://console.groq.com
```

### 4. Download BEIR SciFact (run once)
```bash
python setup_data.py
```

### 5. Run pipeline in order
```bash
python evaluator.py             # Week 1: baseline
python ablation_runner.py       # Week 2: 9 chunk configs (~6 hrs)
python visualize.py             # Week 2: charts
python embedding_comparison.py  # Week 3: 3 embedding models (~2 hrs)
python visualize_week3.py       # Week 3: radar chart
python reranker.py              # Week 4: reranker experiment
python tools.py                 # Week 4: test all 4 tools
python campus_pipeline.py       # Week 6: build campus index
python campus_evaluator.py      # Week 6: evaluate campus QA
python campus_visualize.py      # Week 6: cross-dataset charts
python agent/agent.py           # Week 5: run 30Q evaluation
streamlit run dashboard.py      # Week 7: launch dashboard
```

---

## Week-by-Week Progress

### ✅ Week 1 — Foundation & Baseline

| Metric | Score | Blueprint Predicted |
|--------|-------|-------------------|
| Recall@5 | **0.7300** | ~0.62 |
| MRR | **0.6122** | ~0.54 |
| Avg Latency | 17.9 ms | <500ms ✅ |
| Vectors indexed | 20,277 | — |

---

### ✅ Week 2 — Chunking Ablation (9 configs)

| Rank | Chunk Size | Overlap | Recall@5 | MRR |
|------|-----------|---------|----------|-----|
| 🥇 | 512 | **128** | **0.7367** | 0.6162 |
| 🥈 | 512 | 0 | 0.7333 | 0.6148 |
| 🥉 | 256 | 64 | 0.7300 | 0.6319 |
| 9th | 1024 | 0 | 0.7167 | 0.5861 |

**Locked:** `BEST_CHUNK_SIZE = 512`, `BEST_OVERLAP = 128`

**Key finding:** chunk_size=1024 consistently underperforms — larger chunks dilute the embedding vector. Overlap=128 preserves context at chunk boundaries.

---

### ✅ Week 3 — Embedding Model Comparison

| Model | Recall@5 | MRR | Memory | Latency |
|-------|----------|-----|--------|---------|
| **MiniLM-L6-v2** | **0.7300** | 0.6122 | **68.9MB** | **13.8ms** |
| DistilRoBERTa-v1 | 0.7267 | 0.6141 | 182.3MB | 65.1ms |
| mpnet-base-v2 | 0.7167 | 0.6073 | 994.3MB | 49.8ms |

**Locked:** `BEST_EMBEDDING_MODEL = "all-MiniLM-L6-v2"`

**Key finding:** MiniLM wins on Recall@5 and dominates all efficiency metrics. MPNet uses 14× more memory with lower Recall@5.

---

### ✅ Week 4 — Reranking + Agent Tools

| Metric | No Reranker | With Reranker |
|--------|-------------|---------------|
| Recall@5 | 0.7300 | **0.7633** |
| MRR | 0.6142 | **0.6416** |
| Latency | 27.7ms | **1238ms** |

**Decision:** `USE_RERANKER = False` — +0.033 Recall@5 but +1210ms latency (3× over 400ms budget). Reranker retained in `search_reranked()` tool for high-stakes policy queries only.

**Tools defined:**
- `search_small()` — 256-chunk + MiniLM (factual: Who/What/When)
- `search_large()` — 1024-chunk + MPNet (complex: explain/compare)
- `search_reranked()` — 512-chunk + MiniLM + CrossEncoder (policy/rules)
- `verify_answer()` — token F1 faithfulness check (threshold 0.25)

**Corpus mode switch** in `tools.py` — `set_corpus_mode("beir")` or `set_corpus_mode("campus")` switches all 3 tools to use the appropriate FAISS index without changing routing logic.

---

### ✅ Week 5 — ReAct Agent

| Metric | Score | Target |
|--------|-------|--------|
| **Tool Selection Rate** | **100%** (30/30) | >80% ✅ |
| Agent Accuracy | 33.33% (10/30) | >75% ❌ |

**Tool breakdown:** Simple 10/10 routing ✅, Complex 10/10 routing ✅, Policy 10/10 routing ✅

**Note on accuracy:** Low accuracy due to BEIR SciFact not containing definitional/policy content — corpus limitation, not system failure. Complex questions (Q11–Q20) answered correctly when corpus had relevant content.

**LLM used:** Groq API Llama 3.3 70B with 5-second API pacing to avoid rate limits. Ollama llama3.1 as local fallback.

---

### ✅ Week 6 — SASTRA Campus Dataset

| Dataset | Recall@5 | MRR | Questions |
|---------|----------|-----|-----------|
| BEIR SciFact | 0.7367 | 0.6162 | 300 |
| **SASTRA Campus** | **0.9833** | **0.8809** | 180 |

**Campus corpus:** 7 PDFs, 30 extractable pages, 186 chunks (512/128/MiniLM — same optimal config)

**PDFs used:**
- AttendanceMalpracticeRules_Amended-Jan2026.pdf
- BTech-MTech-Integ-Rules-Regulation-2018-19_U1.pdf
- ExaminationRegulations_2026.pdf
- Hostel-Rules & Regulations-2025.pdf
- Maintenance_Policy.pdf
- MC_Academic_Calendar_2025-26.pdf
- RULES AND REGULATIONS FOR INMATES.pdf

**Abstention rate:** 5% (1/20 unanswerable questions correctly abstained)

**Key finding:** Optimal config generalises strongly to domain-specific institutional documents. Campus outperforms BEIR because the corpus directly contains answers to the questions.

---

### ✅ Week 7 — Streamlit Dashboard

```bash
streamlit run dashboard.py
# Opens at http://localhost:8501
```

**5 Panels:**
1. **Chunking Ablation** — heatmap + bar chart + SQLite results table
2. **Embedding Comparison** — radar chart + 4-panel metric bars + results table
3. **Reranker Analysis** — before/after chart + metrics + decision rationale
4. **Cross-Dataset Comparison** — BEIR vs Campus bar chart + difficulty breakdown
5. **Live Agent Demo** — corpus mode toggle (BEIR/Campus) + preset questions + real Groq agent + faithfulness verification + full trace expander

---

## Final Results Summary

| Stage | Config | Recall@5 | MRR | Status |
|-------|--------|----------|-----|--------|
| Week 1 Baseline | 512/64, MiniLM | 0.7300 | 0.6122 | ✅ |
| Week 2 Best Chunk | 512/128, MiniLM | **0.7367** | 0.6162 | ✅ |
| Week 3 Best Embedding | 512/128, MiniLM | 0.7300 | 0.6122 | ✅ |
| Week 4 + Reranker | 512/128 + CrossEncoder | 0.7633 | 0.6416 | ✅ (rejected on latency) |
| Week 5 Agent | Tool selection rate | **100%** | — | ✅ |
| Week 6 Campus | 512/128, MiniLM | **0.9833** | **0.8809** | ✅ |

**Target Metrics:**

| Metric | Target | Achieved |
|--------|--------|----------|
| Recall@5 (BEIR) | >0.80 | 0.7367 (reranker needed for full target) |
| Recall@5 (Campus) | >0.80 | **0.9833 ✅** |
| MRR (Campus) | >0.70 | **0.8809 ✅** |
| Query Latency | <500ms | **13.8ms ✅** |
| Tool Selection Rate | >80% | **100% ✅** |

---

## Key Design Decisions

- **FAISS IndexFlatIP + normalize_L2** — cosine similarity; fast and exact
- **One index per config saved to disk** — ablation runner fully resumable
- **config.py as single source of truth** — all code reads from it
- **Groq free tier** — LLM backend without GPU; 5s pacing prevents 429
- **SQLite results.db** — every experiment reproducible and traceable to config_id
- **Corpus mode switch** — same 3 tools, same routing logic, switchable between BEIR and campus corpus without code changes
- **verify_answer decoupled** — removed from agent loop (prevented iteration overflow), shown transparently in dashboard Panel 5
- **langchain-text-splitters** — correct import for LangChain >=0.2

---

## GitHub

```bash
# Final submission tag
git tag v7-final-submission
git push origin v7-final-submission
```