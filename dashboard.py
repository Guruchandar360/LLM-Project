# ============================================================
# dashboard.py — Week 7: 5-Panel Streamlit Dashboard
# INT450 — Retrieval Optimisation Study
# SASTRA Deemed University | Even Semester 2025-26
#
# Panel 1: Chunking Ablation Heatmap
# Panel 2: Embedding Model Radar Chart
# Panel 3: Reranker Before/After Comparison
# Panel 4: Cross-Dataset Comparison (BEIR vs Campus)
# Panel 5: Live Agent Demo
#
# Run: streamlit run dashboard.py
# ============================================================

import os
import sys
# Fix Windows cp1252 encoding issue with Unicode chars in LangChain output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
import json
import sqlite3
import time

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
sys.path.insert(0, BASE_DIR)

from config import SQLITE_DB_PATH, BEST_CHUNK_SIZE, BEST_OVERLAP, BEST_EMBEDDING_MODEL

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="INT450 — Retrieval Optimisation Study",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a2e;
        text-align: center;
        padding: 1rem 0 0.5rem 0;
    }
    .subtitle {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
    }
    .metric-label {
        font-size: 0.85rem;
        opacity: 0.9;
    }
    .panel-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #1a1a2e;
        border-left: 4px solid #667eea;
        padding-left: 0.75rem;
        margin-bottom: 1rem;
    }
    .finding-box {
        background: #f0f4ff;
        border: 1px solid #c7d2fe;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-top: 0.5rem;
        font-size: 0.9rem;
        color: #3730a3;
    }
    .answer-box {
        background: #f0fdf4;
        border: 1px solid #86efac;
        border-radius: 8px;
        padding: 1rem;
        margin-top: 0.5rem;
    }
    .warning-box {
        background: #fefce8;
        border: 1px solid #fde047;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🔍 Retrieval Optimisation Study</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">INT450 — LLMs & Agentic AI | SASTRA Deemed University | Even Semester 2025-26</div>', unsafe_allow_html=True)

# ── Top Metrics Row ───────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">0.7367</div>
        <div class="metric-label">Best Recall@5 (BEIR)</div>
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
        <div class="metric-value">0.9833</div>
        <div class="metric-label">Best Recall@5 (Campus)</div>
    </div>""", unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
        <div class="metric-value">100%</div>
        <div class="metric-label">Tool Selection Rate</div>
    </div>""", unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card" style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);">
        <div class="metric-value">512/128</div>
        <div class="metric-label">Best Chunk Config</div>
    </div>""", unsafe_allow_html=True)

with col5:
    st.markdown("""
    <div class="metric-card" style="background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);">
        <div class="metric-value">MiniLM</div>
        <div class="metric-label">Best Embedding Model</div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://www.sastra.edu/images/sastra-logo.png", width=180) if False else None
    st.markdown("## 📊 Navigation")
    panel = st.radio(
        "Select Panel",
        [
            "Panel 1 — Chunking Ablation",
            "Panel 2 — Embedding Comparison",
            "Panel 3 — Reranker Analysis",
            "Panel 4 — Cross-Dataset Comparison",
            "Panel 5 — Live Agent Demo"
        ]
    )
    st.markdown("---")
    st.markdown("### 🔧 Best Config Locked")
    st.markdown(f"- **Chunk size:** {BEST_CHUNK_SIZE}")
    st.markdown(f"- **Overlap:** {BEST_OVERLAP}")
    st.markdown(f"- **Model:** {BEST_EMBEDDING_MODEL.replace('all-', '')}")
    st.markdown(f"- **Reranker:** OFF (latency >400ms)")
    st.markdown("---")
    st.markdown("### 📁 Dataset")
    st.markdown("- **BEIR SciFact:** 5,183 docs, 300 queries")
    st.markdown("- **SASTRA Campus:** 7 PDFs, 200 QA pairs")


# ═══════════════════════════════════════════════════════════════════════════════
# PANEL 1 — CHUNKING ABLATION
# ═══════════════════════════════════════════════════════════════════════════════
if panel == "Panel 1 — Chunking Ablation":
    st.markdown('<div class="panel-header">Panel 1 — Chunking Ablation (Week 2)</div>', unsafe_allow_html=True)
    st.markdown("Testing 9 configurations: chunk sizes {256, 512, 1024} × overlaps {0, 64, 128} tokens using all-MiniLM-L6-v2.")

    col1, col2 = st.columns(2)

    with col1:
        heatmap_path = os.path.join(RESULTS_DIR, "week2_heatmap_recall_at_5.png")
        if os.path.exists(heatmap_path):
            st.image(heatmap_path, caption="Recall@5 Heatmap — chunk_size × overlap", use_column_width=True)
        else:
            st.warning("Heatmap not found. Run ablation_runner.py and visualize.py first.")

    with col2:
        bar_path = os.path.join(RESULTS_DIR, "week2_bar_chart.png")
        if os.path.exists(bar_path):
            st.image(bar_path, caption="All 9 Configs Ranked by Recall@5", use_column_width=True)
        else:
            st.warning("Bar chart not found.")

    # Results table from SQLite
    st.markdown("#### Results Table")
    try:
        conn = sqlite3.connect(SQLITE_DB_PATH)
        df = pd.read_sql_query("""
            SELECT config_id, chunk_size, overlap, recall_at_5, mrr, query_latency_ms
            FROM ablation_results
            WHERE reranker = 0 AND model_name = 'all-MiniLM-L6-v2'
            AND config_id LIKE 'chunk%'
            ORDER BY recall_at_5 DESC
        """, conn)
        conn.close()
        if not df.empty:
            df.columns = ["Config", "Chunk Size", "Overlap", "Recall@5", "MRR", "Latency (ms)"]
            df["Recall@5"] = df["Recall@5"].round(4)
            df["MRR"] = df["MRR"].round(4)
            st.dataframe(df, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not load from SQLite: {e}")

    st.markdown("""
    <div class="finding-box">
    🔍 <b>Key Finding:</b> chunk_size=512, overlap=128 achieves best Recall@5 (0.7367).
    chunk_size=1024 consistently underperforms — larger chunks dilute the embedding vector.
    Overlap=128 preserves context at chunk boundaries.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PANEL 2 — EMBEDDING COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
elif panel == "Panel 2 — Embedding Comparison":
    st.markdown('<div class="panel-header">Panel 2 — Embedding Model Comparison (Week 3)</div>', unsafe_allow_html=True)
    st.markdown("Comparing 3 Sentence-Transformers models on best chunk config (512/128) across 4 metrics.")

    col1, col2 = st.columns(2)

    with col1:
        radar_path = os.path.join(RESULTS_DIR, "week3_radar_chart.png")
        if os.path.exists(radar_path):
            st.image(radar_path, caption="Radar Chart — 4 metrics per model", use_column_width=True)
        else:
            st.warning("Radar chart not found. Run embedding_comparison.py and visualize_week3.py first.")

    with col2:
        bars_path = os.path.join(RESULTS_DIR, "week3_metric_bars.png")
        if os.path.exists(bars_path):
            st.image(bars_path, caption="4-Panel Metric Comparison", use_column_width=True)
        else:
            st.warning("Metric bars not found.")

    # Results table
    st.markdown("#### Results Table")
    data = {
        "Model": ["all-MiniLM-L6-v2", "all-distilroberta-v1", "all-mpnet-base-v2"],
        "Recall@5": [0.7300, 0.7267, 0.7167],
        "MRR": [0.6122, 0.6141, 0.6073],
        "Embed Time (s)": ["~0 (cached)", "1496", "2729"],
        "Memory (MB)": [68.9, 182.3, 994.3],
        "Latency (ms)": [13.8, 65.1, 49.8]
    }
    st.dataframe(pd.DataFrame(data), use_container_width=True)

    st.markdown("""
    <div class="finding-box">
    🔍 <b>Key Finding:</b> all-MiniLM-L6-v2 wins on Recall@5 and dominates all efficiency metrics.
    MPNet uses 14× more memory with <i>lower</i> Recall@5 — larger embedding dimensions (768 vs 384)
    did not help on SciFact. MiniLM's 13.8ms latency is production-ready.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PANEL 3 — RERANKER ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif panel == "Panel 3 — Reranker Analysis":
    st.markdown('<div class="panel-header">Panel 3 — Reranker Experiment (Week 4)</div>', unsafe_allow_html=True)
    st.markdown("CrossEncoder ms-marco-MiniLM-L-6-v2: FAISS fetches top-20, reranker re-scores to top-5.")

    col1, col2 = st.columns([2, 1])

    with col1:
        chart_path = os.path.join(RESULTS_DIR, "week4_reranker_comparison.png")
        if os.path.exists(chart_path):
            st.image(chart_path, caption="Reranker Impact — Quality vs Latency", use_column_width=True)
        else:
            st.warning("Reranker chart not found. Run reranker.py first.")

    with col2:
        st.markdown("#### Before vs After")
        reranker_data = {
            "Metric": ["Recall@5", "MRR", "Latency (ms)"],
            "No Reranker": [0.7300, 0.6142, 27.7],
            "With Reranker": [0.7633, 0.6416, 1238.0]
        }
        st.dataframe(pd.DataFrame(reranker_data), use_container_width=True)

        st.markdown("#### Impact")
        st.metric("Recall improvement", "+0.0333", delta_color="normal")
        st.metric("Latency overhead", "+1210ms", delta_color="inverse")
        st.metric("Budget (target)", "<400ms", delta_color="off")

    st.markdown("""
    <div class="finding-box">
    🔍 <b>Decision: USE_RERANKER = False</b> for default pipeline.<br>
    The reranker adds +0.033 Recall@5 but costs +1210ms — 3× over the 400ms budget.
    It is still used selectively in <code>search_reranked()</code> tool for high-stakes policy/rule queries
    where accuracy matters more than speed.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PANEL 4 — CROSS-DATASET COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
elif panel == "Panel 4 — Cross-Dataset Comparison":
    st.markdown('<div class="panel-header">Panel 4 — Cross-Dataset Comparison (Week 6)</div>', unsafe_allow_html=True)
    st.markdown("Validating optimal config on SASTRA campus QA pairs vs BEIR SciFact benchmark.")

    col1, col2 = st.columns(2)

    with col1:
        bar_path = os.path.join(RESULTS_DIR, "week6_cross_dataset_bar.png")
        if os.path.exists(bar_path):
            st.image(bar_path, caption="BEIR vs Campus — Recall@5 and MRR", use_column_width=True)
        else:
            st.warning("Cross-dataset bar chart not found. Run campus_evaluator.py and campus_visualize.py.")

    with col2:
        src_path = os.path.join(RESULTS_DIR, "week6_source_breakdown.png")
        if os.path.exists(src_path):
            st.image(src_path, caption="Campus Recall@5 by Source Document", use_column_width=True)

    # Main comparison table
    st.markdown("#### Cross-Dataset Results")
    comparison_path = os.path.join(RESULTS_DIR, "week6_cross_dataset_comparison.csv")
    if os.path.exists(comparison_path):
        df = pd.read_csv(comparison_path)
        st.dataframe(df, use_container_width=True)
    else:
        comparison_data = {
            "Dataset": ["BEIR SciFact", "SASTRA Campus"],
            "Recall@5": [0.7367, 0.9833],
            "MRR": [0.6162, 0.8809],
            "Questions": [300, 180],
            "Config": ["chunk=512, overlap=128, MiniLM"] * 2
        }
        st.dataframe(pd.DataFrame(comparison_data), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Campus Recall@5", "0.9833", "+0.2466 vs BEIR")
    with col2:
        st.metric("Campus MRR", "0.8809", "+0.2647 vs BEIR")
    with col3:
        st.metric("Abstention Rate", "5%", "1/20 unanswerable")

    diff_path = os.path.join(RESULTS_DIR, "week6_difficulty_breakdown.png")
    if os.path.exists(diff_path):
        st.image(diff_path, caption="Campus Recall@5 by Difficulty Level", use_column_width=True)

    st.markdown("""
    <div class="finding-box">
    🔍 <b>Key Finding:</b> The optimal config (512/128/MiniLM) generalises strongly to domain-specific
    institutional documents — achieving Recall@5=0.9833 and MRR=0.8809 on SASTRA campus data.
    Campus outperforms BEIR because the corpus directly contains answers to the questions,
    demonstrating that retrieval quality scales with corpus relevance.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PANEL 5 — LIVE AGENT DEMO
# ═══════════════════════════════════════════════════════════════════════════════
elif panel == "Panel 5 — Live Agent Demo":
    st.markdown('<div class="panel-header">Panel 5 — Live Agent Demo (Week 5)</div>', unsafe_allow_html=True)
    st.markdown("ReAct Agent with Groq LLM (Llama 3.3 70B) — routes queries to optimal retrieval strategy.")
    corpus_mode = st.radio(##
        "Select Knowledge Base:",
        ["BEIR SciFact (Scientific Papers)", "SASTRA Campus Documents"],
        horizontal=True
    )

    mode = "campus" if "Campus" in corpus_mode else "beir"##
    # Agent architecture diagram
    col1, col2 = st.columns([2, 1])

    with col2:
        st.markdown("#### Tool Routing Rules")
        st.markdown("""
        | Trigger | Tool |
        |---------|------|
        | What is, Who, When | `search_small` |
        | Explain, Describe, Compare | `search_large` |
        | rule, policy, eligibility | `search_reranked` |
        | Always after search | `verify_answer` |
        """)
        st.markdown("#### Config")
        st.markdown(f"""
        - **LLM:** Llama 3.3 70B (Groq)
        - **Max iterations:** 4
        - **Tools:** 3 search + verify
        - **Tool sel. rate:** 100%
        """)

    with col1:
        st.markdown("#### Ask a Question")

        # Preset examples
        example = st.selectbox("Try an example or type your own:", [
            "Custom question...",
            "What is the minimum attendance required for exams?",
            "Explain how CGPA is calculated at SASTRA.",
            "What are the hostel rules for students?",
            "What are the eligibility criteria for first class with distinction?",
            "What policies regulate hostel accommodation renewal?",
            "What is the penalty for exam malpractice at SASTRA?",
        ])

        if example == "Custom question...":
            user_question = st.text_input("Enter your question:", placeholder="Type your question here...")
        else:
            user_question = st.text_input("Enter your question:", value=example)

        run_btn = st.button("🚀 Run Agent", type="primary", use_container_width=True)

        if run_btn and user_question.strip():
            with st.spinner("Agent thinking..."):
                try:
                    # Load agent lazily
                    from dotenv import load_dotenv
                    import os as _os
                    load_dotenv()

                    from langchain_groq import ChatGroq
                    from langchain.agents import AgentExecutor, create_react_agent
                    from langchain_core.prompts import PromptTemplate
                    from tools import search_small, search_large, search_reranked, verify_answer
                    from config import GROQ_MODEL, AGENT_MAX_ITERATIONS

                    SYSTEM_PROMPT = """You are a scientific research assistant and SASTRA University guide. Answer questions by retrieving information using exactly ONE search tool.

STRICT TOOL SELECTION RULES:
Use search_small for SHORT FACTUAL questions:
  Trigger words: "What is", "What are", "What does", "Who", "When", "Which", "How many", "Define"

Use search_large for COMPLEX questions needing explanation:
  Trigger words: "Explain", "Describe", "Compare", "How does", "How do", "Why", "Mechanism"

Use search_reranked for POLICY / RULE / REGULATION questions:
  Trigger words: "rule", "policy", "guideline", "requirement", "eligibility", "criteria",
  "regulation", "consent", "monitoring", "reporting", "inclusion", "exclusion", "ethical",
  "attendance", "cgpa", "penalty", "malpractice", "hostel", "distinction", "renewal"

MANDATORY WORKFLOW:
1. Identify the trigger word -> pick ONE search tool
2. Call that tool ONCE with the full question
3. Read the observation
4. Write Final Answer immediately from ONLY the retrieved context.

RULES:
- Call ONLY ONE search tool. Do NOT search again after getting an observation.
- If context is insufficient: Final Answer: Insufficient information in knowledge base.

Tools available:
{tools}

Use this EXACT format:
Question: the input question
Thought: [identify trigger word and pick tool]
Action: [one of: {tool_names}]
Action Input: [the question]
Observation: [tool result]
Thought: I now know the final answer based on the observation.
Final Answer: [answer with doc_id cited]

CRITICAL: After ONE tool call and its Observation, you MUST immediately write Final Answer.
Do NOT call any more tools. Do NOT repeat searches.

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

                    groq_key = _os.getenv("GROQ_API_KEY")
                    if not groq_key:
                        st.error("GROQ_API_KEY not found in .env file.")
                        st.stop()

                    llm   = ChatGroq(model=GROQ_MODEL, temperature=0, api_key=groq_key)
                    tools = [search_small, search_large, search_reranked]
                    tool_names = ", ".join([t.name for t in tools])
                    tools_desc = "\n".join([f"{t.name}: {t.description}" for t in tools])

                    prompt = PromptTemplate.from_template(SYSTEM_PROMPT)
                    prompt = prompt.partial(
                        max_iterations=str(AGENT_MAX_ITERATIONS),
                        tools=tools_desc,
                        tool_names=tool_names
                    )
                    from tools import set_corpus_mode##
                    set_corpus_mode(mode)##
                    agent    = create_react_agent(llm=llm, tools=tools, prompt=prompt)
                    executor = AgentExecutor(
                        agent=agent, tools=tools,
                        max_iterations=AGENT_MAX_ITERATIONS,
                        verbose=False,
                        early_stopping_method="generate",
                        handle_parsing_errors="Output format error! You MUST write: Final Answer: [your answer here]",
                        return_intermediate_steps=True
                    )

                    t0       = time.time()
                    response = executor.invoke({"input": user_question})
                    latency  = (time.time() - t0) * 1000
                    answer   = response.get("output", "No answer returned.")
                    steps    = response.get("intermediate_steps", [])

                    # Extract tool called
                    tool_called = "unknown"
                    context_text = ""
                    for action, observation in steps:
                        if action.tool != "verify_answer":
                            tool_called   = action.tool
                            context_text  = str(observation)[:300]
                            break

                    # Show results
                    st.markdown(f"**Tool used:** `{tool_called}` | **Latency:** {latency:.0f}ms")
                    st.markdown('<div class="answer-box">', unsafe_allow_html=True)
                    st.markdown(f"**Answer:**\n\n{answer}")
                    st.markdown('</div>', unsafe_allow_html=True)

                    # Run verify_answer and show faithfulness
                    if context_text and answer and "Insufficient" not in answer:
                        verify_input  = f"{answer} | {context_text[:200]}"
                        verify_result = verify_answer.invoke(verify_input)
                        with st.expander("🔍 Faithfulness Verification"):
                            st.code(verify_result)

                    # Show tool call log
                    if steps:
                        with st.expander("📋 Full Agent Trace"):
                            for j, (action, observation) in enumerate(steps):
                                st.markdown(f"**Step {j+1}:** `{action.tool}`")
                                st.markdown(f"*Input:* {action.tool_input}")
                                st.markdown(f"*Observation:* {str(observation)[:400]}")
                                st.markdown("---")

                except ImportError as e:
                    st.error(f"Missing dependency: {e}\nRun: pip install langchain-groq")
                except Exception as e:
                    err = str(e)
                    if "429" in err:
                        st.warning("Groq rate limit hit. Wait a few minutes and try again.")
                    else:
                        st.error(f"Agent error: {err}")

        elif run_btn:
            st.warning("Please enter a question.")

    # Agent evaluation summary
    st.markdown("---")
    st.markdown("#### Week 5 Evaluation Summary")
    results_path = os.path.join(RESULTS_DIR, "week5_agent_results.json")
    if os.path.exists(results_path):
        with open(results_path) as f:
            data = json.load(f)
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Tool Selection Rate", f"{data.get('tool_selection_rate', 0):.0%}", "Target >80% ✅")
        with col2:
            st.metric("Agent Accuracy", f"{data.get('agent_accuracy', 0):.0%}", "Target >75%")
        with col3:
            st.metric("Total Questions", data.get("total_questions", 30))

        # Show results table
        results = data.get("results", [])
        if results:
            df = pd.DataFrame(results)[["question", "type", "tool_called", "expected_tool", "correct_tool", "answer"]]
            df.columns = ["Question", "Type", "Tool Called", "Expected", "Correct", "Answer"]
            df["Correct"] = df["Correct"].map({1: "✅", 0: "❌"})
            st.dataframe(df, use_container_width=True)
    else:
        st.info("Run agent/agent.py first to see evaluation results.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#888; font-size:0.8rem;'>"
    "Project 16 — Retrieval Optimisation Study | INT450 LLMs & Agentic AI | "
    "SASTRA Deemed University | Even Semester 2025-26"
    "</div>",
    unsafe_allow_html=True
)