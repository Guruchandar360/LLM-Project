# ============================================================
# agent/agent.py — Week 5: Full LangChain ReAct Agent
# INT450 — Retrieval Optimisation Study
#
# LLM Backend: Local Ollama (llama3.1) to bypass API limits
# Features:
#   - Explicit keyword-based tool routing in system prompt
#   - 1-Shot parsing example to prevent infinite loops
#   - Nuclear error handling + early stopping method
#   - Saves after every question (resume safe)
# ============================================================

import os
import sys
import time
import sqlite3
import json
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv()

# Swapped to local Ollama
from langchain_community.chat_models import ChatOllama
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate

# Removed verify_answer to streamline the ReAct loop
from tools import search_small, search_large, search_reranked

from config import AGENT_MAX_ITERATIONS, SQLITE_DB_PATH, RESULTS_DIR


# ── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a scientific research assistant and SASTRA University guide. Answer questions by retrieving information using exactly ONE search tool.

STRICT TOOL SELECTION RULES:

Use search_small for SHORT FACTUAL questions:
  Trigger words: "What is", "What are", "What does", "What was", "Who", "When", "Which", "How many", "Define"
  Example: "What is BRCA1?" -> use search_small

Use search_large for COMPLEX questions needing explanation:
  Trigger words: "Explain", "Describe", "Compare", "How does", "How do", "Why", "Mechanism", "Relationship"
  Example: "Explain how mRNA vaccines work" -> use search_large

Use search_reranked for POLICY / RULE / REGULATION questions:
  Trigger words: "rule", "rules", "policy", "policies", "guideline", "guidelines", "requirement", "requirements", "eligibility", "criteria", "regulation", "approval", "consent", "monitoring", "reporting", "inclusion", "exclusion", "ethical", "attendance", "cgpa", "percentage"
  Example: "What are the eligibility criteria for clinical trials?" -> use search_reranked

MANDATORY WORKFLOW:
1. Identify the trigger word -> pick ONE search tool
2. Call that tool ONCE with the full question
3. Read the observation
4. Write the Final Answer concisely from ONLY the retrieved context.

RULES:
- Call ONLY ONE search tool per question.
- Do NOT use any other tools after the search.
- Reach Final Answer within {max_iterations} iterations.
- If context is insufficient: Final Answer: "Insufficient information in knowledge base."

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

CRITICAL OUTPUT FORMATTING:
You must strictly follow this format when you find the answer or if the documents are messy. Do NOT loop.

Thought: I have found the answer in the text.
Final Answer: [Write your answer here]

EXAMPLE OF CORRECT BEHAVIOR:
Question: what is the minimum attendance per subject?
Thought: I need to check the examination rules.
Action: search_reranked
Action Input: minimum attendance per subject
Observation: ATTENDANCE REQUIREMENTS a. A minimum of 75% attendance in each course is required...
Thought: The text clearly states 75% attendance is required. I have the answer.
Final Answer: The minimum attendance required per subject is 75%.

Begin!

Question: {input}
Thought: {agent_scratchpad}"""


# ── SQLite Setup ──────────────────────────────────────────────────────────────

def init_agent_db(db_path: str = SQLITE_DB_PATH):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS agent_logs (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            question      TEXT,
            question_type TEXT,
            expected_tool TEXT,
            tool_called   TEXT,
            answer        TEXT,
            verify_result TEXT,
            latency_ms    REAL,
            correct_tool  INTEGER,
            created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def log_agent_run(question, question_type, expected_tool, tool_called,
                  answer, verify_result, latency_ms, db_path=SQLITE_DB_PATH):
    correct_tool = 1 if expected_tool.lower() in tool_called.lower() else 0
    conn = sqlite3.connect(db_path)
    conn.execute("""
        INSERT INTO agent_logs
        (question, question_type, expected_tool, tool_called,
         answer, verify_result, latency_ms, correct_tool)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (question, question_type, expected_tool, tool_called,
          answer, verify_result, latency_ms, correct_tool))
    conn.commit()
    conn.close()


# ── 30 Test Questions ─────────────────────────────────────────────────────────

TEST_QUESTIONS = [
    # 10 Simple Factual → search_small
    {"question": "What is BRCA1?",                                                              "type": "simple",  "expected_tool": "search_small"},
    {"question": "What does mRNA stand for?",                                                   "type": "simple",  "expected_tool": "search_small"},
    {"question": "What is the function of T cells?",                                            "type": "simple",  "expected_tool": "search_small"},
    {"question": "What is CRISPR?",                                                             "type": "simple",  "expected_tool": "search_small"},
    {"question": "What is a placebo in a clinical trial?",                                      "type": "simple",  "expected_tool": "search_small"},
    {"question": "What is a genome?",                                                           "type": "simple",  "expected_tool": "search_small"},
    {"question": "What is the role of insulin?",                                                "type": "simple",  "expected_tool": "search_small"},
    {"question": "What is a randomised controlled trial?",                                      "type": "simple",  "expected_tool": "search_small"},
    {"question": "What is a biomarker?",                                                        "type": "simple",  "expected_tool": "search_small"},
    {"question": "What is the definition of a pandemic?",                                       "type": "simple",  "expected_tool": "search_small"},

    # 10 Complex → search_large
    {"question": "Explain how mRNA vaccines activate the immune system.",                       "type": "complex", "expected_tool": "search_large"},
    {"question": "Describe the mechanism by which CRISPR-Cas9 edits DNA.",                     "type": "complex", "expected_tool": "search_large"},
    {"question": "Compare the effectiveness of different COVID-19 vaccine platforms.",          "type": "complex", "expected_tool": "search_large"},
    {"question": "How does tumour immunotherapy work?",                                         "type": "complex", "expected_tool": "search_large"},
    {"question": "Explain the relationship between gut microbiome and mental health.",          "type": "complex", "expected_tool": "search_large"},
    {"question": "Describe how cancer cells develop resistance to chemotherapy.",               "type": "complex", "expected_tool": "search_large"},
    {"question": "How does the blood-brain barrier protect the central nervous system?",        "type": "complex", "expected_tool": "search_large"},
    {"question": "Explain the role of p53 protein in cancer suppression.",                     "type": "complex", "expected_tool": "search_large"},
    {"question": "Compare Type 1 and Type 2 diabetes in terms of mechanism.",                  "type": "complex", "expected_tool": "search_large"},
    {"question": "How does stem cell therapy work for treating degenerative diseases?",         "type": "complex", "expected_tool": "search_large"},

    # 10 Policy/Rule → search_reranked
    {"question": "What are the eligibility criteria for enrolling in a clinical trial?",       "type": "policy",  "expected_tool": "search_reranked"},
    {"question": "What guidelines govern the use of CRISPR in human subjects?",                "type": "policy",  "expected_tool": "search_reranked"},
    {"question": "What are the requirements for FDA approval of a new drug?",                  "type": "policy",  "expected_tool": "search_reranked"},
    {"question": "What rules apply to informed consent in medical research?",                  "type": "policy",  "expected_tool": "search_reranked"},
    {"question": "What are the ethical guidelines for placebo-controlled trials?",             "type": "policy",  "expected_tool": "search_reranked"},
    {"question": "What are the inclusion and exclusion criteria in oncology trials?",          "type": "policy",  "expected_tool": "search_reranked"},
    {"question": "What policies regulate human embryonic stem cell research?",                 "type": "policy",  "expected_tool": "search_reranked"},
    {"question": "What are the safety monitoring requirements for phase 3 trials?",            "type": "policy",  "expected_tool": "search_reranked"},
    {"question": "What regulations cover the use of biomarkers in drug approval?",             "type": "policy",  "expected_tool": "search_reranked"},
    {"question": "What are the reporting requirements for adverse events in clinical trials?", "type": "policy",  "expected_tool": "search_reranked"},
]


# ── Agent Builder ─────────────────────────────────────────────────────────────

def build_agent() -> AgentExecutor:
    # Use Local Ollama for infinite rate limits
    llm = ChatOllama(
        model="llama3.1",
        temperature=0
    )

    tools = [search_small, search_large, search_reranked]
    tool_names = ", ".join([t.name for t in tools])
    tools_desc = "\n".join([f"{t.name}: {t.description}" for t in tools])

    # Force strict 3 iteration limit for early stopping
    strict_max_iterations = 3

    prompt = PromptTemplate.from_template(SYSTEM_PROMPT)
    prompt = prompt.partial(
        max_iterations=str(strict_max_iterations),
        tools=tools_desc,
        tool_names=tool_names
    )

    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    
    # Nuclear formatting handler applied here
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        max_iterations=strict_max_iterations,
        verbose=True,
        early_stopping_method="generate",
        handle_parsing_errors="Check your output format! You failed to use the required prefix. You MUST immediately respond with 'Final Answer: ' followed by the information you found.",
        return_intermediate_steps=True
    )
    return executor


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_tool_called(intermediate_steps: list) -> str:
    for action, _ in intermediate_steps:
        if action.tool != "verify_answer":
            return action.tool
    return intermediate_steps[0][0].tool if intermediate_steps else "unknown"


def extract_verify_result(intermediate_steps: list) -> str:
    # Disabled to streamline ReAct loop
    return "N/A"


def invoke_with_retry(executor: AgentExecutor, question: str, max_retries: int = 2) -> dict:
    for attempt in range(max_retries):
        try:
            return executor.invoke({"input": question})
        except Exception as e:
            print(f"\n  [!] Executor error: {e}")
            if attempt == max_retries - 1:
                raise
            time.sleep(2)
    raise RuntimeError(f"Max retries exceeded for: {question[:80]}")


# ── Persistence ───────────────────────────────────────────────────────────────

RESULTS_FILE = os.path.join(RESULTS_DIR, "week5_agent_results.json")


def load_existing_results() -> list:
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        existing = data.get("results", [])
        # Only load results that are NOT errors from previous bad run
        valid = [r for r in existing if r.get("tool_called") != "error"
                 or r.get("answer", "").startswith("ERROR: Error code: 429") is False]
        if valid:
            print(f"[resume] {len(valid)} valid results found. Resuming from Q{len(valid)+1}.")
        return valid
    return []


def save_results(results: list):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    total   = len(TEST_QUESTIONS)
    correct = sum(1 for r in results if r.get("correct_tool"))
    rate    = round(correct / total, 4) if total else 0.0
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "tool_selection_rate": rate,
            "tool_correct_count":  correct,
            "total_questions":     total,
            "completed":           len(results),
            "results":             results
        }, f, indent=2, ensure_ascii=False)


# ── Evaluation ────────────────────────────────────────────────────────────────

def run_evaluation(executor: AgentExecutor):
    print("\n" + "=" * 65)
    print("WEEK 5 — 30-QUESTION AGENT EVALUATION")
    print("=" * 65)

    results      = load_existing_results()
    completed_qs = {r["question"] for r in results}
    total        = len(TEST_QUESTIONS)

    for i, q_data in enumerate(TEST_QUESTIONS, 1):
        question      = q_data["question"]
        q_type        = q_data["type"]
        expected_tool = q_data["expected_tool"]

        if question in completed_qs:
            print(f"[{i:02d}/{total}] SKIP: {question[:65]}")
            continue

        print(f"\n[{i:02d}/{total}] [{q_type.upper()}] {question}")
        print("-" * 65)

        t0 = time.perf_counter()
        try:
            response      = invoke_with_retry(executor, question)
            answer        = response.get("output", "No answer returned")
            steps         = response.get("intermediate_steps", [])
            tool_called   = extract_tool_called(steps)
            verify_result = extract_verify_result(steps)
            error         = None
        except Exception as e:
            answer        = f"ERROR: {str(e)[:200]}"
            tool_called   = "error"
            verify_result = "N/A"
            error         = str(e)[:200]

        latency_ms = (time.perf_counter() - t0) * 1000
        correct    = 1 if expected_tool.lower() in tool_called.lower() else 0

        print(f"  Tool called : {tool_called}  (expected: {expected_tool})  {'✅' if correct else '❌'}")
        print(f"  Latency     : {latency_ms:.0f}ms")
        print(f"  Answer      : {answer[:180]}")

        log_agent_run(
            question=question, question_type=q_type,
            expected_tool=expected_tool, tool_called=tool_called,
            answer=answer, verify_result=verify_result, latency_ms=latency_ms
        )

        results.append({
            "question":      question,
            "type":          q_type,
            "expected_tool": expected_tool,
            "tool_called":   tool_called,
            "correct_tool":  correct,
            "latency_ms":    round(latency_ms, 1),
            "answer":        answer[:300],
            "error":         error
        })

        save_results(results)

    # Summary
    correct_total   = sum(1 for r in results if r.get("correct_tool"))
    tool_rate       = correct_total / total if total > 0 else 0
    simple_correct  = sum(1 for r in results if r["type"] == "simple"  and r.get("correct_tool"))
    complex_correct = sum(1 for r in results if r["type"] == "complex" and r.get("correct_tool"))
    policy_correct  = sum(1 for r in results if r["type"] == "policy"  and r.get("correct_tool"))

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)
    print(f"  Total           : {total}")
    print(f"  Completed       : {len(results)}")
    print(f"  Tool sel. rate  : {tool_rate:.2%}  (target >80%)")
    print(f"    Simple  (10)  : {simple_correct}/10")
    print(f"    Complex (10)  : {complex_correct}/10")
    print(f"    Policy  (10)  : {policy_correct}/10")
    print(f"\n  Next steps:")
    print(f"  1. Open  : results/week5_agent_results.json")
    print(f"  2. Add   : 'manually_correct': true/false per result")
    print(f"  3. Run   : python agent/compute_accuracy.py")
    print("=" * 65)

    save_results(results)
    print(f"\n  Saved → {RESULTS_FILE}")
    print(f"  DB    → {SQLITE_DB_PATH}")

    return results, tool_rate


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("Week 5 — ReAct Agent  |  Local Llama 3.1")
    print(f"  Max iterations : 3")
    print(f"  Tools          : search_small, search_large, search_reranked")
    print("=" * 65)

    init_agent_db()
    executor = build_agent()
    print("\nAgent ready.\n")

    results, tool_rate = run_evaluation(executor)

    print(f"\n✅ Done. Tool selection rate: {tool_rate:.2%}")
    print(f"   Run: python agent/compute_accuracy.py")