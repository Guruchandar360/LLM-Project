# ============================================================
# agent/compute_accuracy.py — Manual Accuracy Review Helper
# Run this AFTER reviewing week5_agent_results.json
#
# HOW TO USE:
# 1. Open results/week5_agent_results.json
# 2. For each result, set "manually_correct": true or false
# 3. Save the file
# 4. Run: python agent/compute_accuracy.py
# ============================================================

import os
import sys
import json
import sqlite3

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SQLITE_DB_PATH, RESULTS_DIR


def compute_accuracy():
    results_path = os.path.join(RESULTS_DIR, "week5_agent_results.json")

    if not os.path.exists(results_path):
        print(f"[ERROR] File not found: {results_path}")
        print("Run agent/agent.py first.")
        return

    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data["results"]

    # Check if manually_correct has been added
    has_manual = all("manually_correct" in r for r in results)

    if not has_manual:
        print("=" * 60)
        print("MANUAL REVIEW REQUIRED")
        print("=" * 60)
        print(f"\nOpen: {results_path}")
        print("For each result, add: \"manually_correct\": true  or  false")
        print("\nExample:")
        print("""  {
    "question": "What is BRCA1?",
    "answer": "BRCA1 is a tumour suppressor gene...",
    "manually_correct": true    ← ADD THIS LINE
  }""")
        print("\nThen run this script again.")

        # Print all questions + answers for easy review
        print("\n" + "=" * 60)
        print("ANSWERS TO REVIEW:")
        print("=" * 60)
        for i, r in enumerate(results, 1):
            print(f"\n[{i:02d}] [{r['type'].upper()}] {r['question']}")
            print(f"     Tool: {r['tool_called']} (expected: {r['expected_tool']})")
            print(f"     Answer: {r['answer'][:300]}")
        return

    # Compute accuracy
    total = len(results)
    correct = sum(1 for r in results if r.get("manually_correct", False))
    accuracy = correct / total

    by_type = {}
    for r in results:
        t = r["type"]
        by_type.setdefault(t, {"correct": 0, "total": 0})
        by_type[t]["total"] += 1
        if r.get("manually_correct"):
            by_type[t]["correct"] += 1

    tool_correct = sum(1 for r in results if r["correct_tool"])
    tool_rate = tool_correct / total

    print("=" * 60)
    print("WEEK 5 — FINAL RESULTS")
    print("=" * 60)
    print(f"  Agent Accuracy      : {accuracy:.2%}  ({correct}/{total})  target >75%")
    print(f"  Tool Selection Rate : {tool_rate:.2%}  ({tool_correct}/{total})  target >80%")
    print()
    for t, v in by_type.items():
        print(f"  {t.capitalize():10} : {v['correct']}/{v['total']} correct")

    status_acc  = "✅" if accuracy  >= 0.75 else "❌ below target"
    status_tool = "✅" if tool_rate >= 0.80 else "❌ below target"
    print(f"\n  Accuracy  {status_acc}")
    print(f"  Tool rate {status_tool}")

    # Update JSON with final scores
    data["agent_accuracy"]      = round(accuracy, 4)
    data["tool_selection_rate"] = round(tool_rate, 4)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # Log summary to SQLite
    conn = sqlite3.connect(SQLITE_DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS week5_summary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            agent_accuracy REAL,
            tool_selection_rate REAL,
            total_questions INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        INSERT INTO week5_summary (agent_accuracy, tool_selection_rate, total_questions)
        VALUES (?, ?, ?)
    """, (round(accuracy, 4), round(tool_rate, 4), total))
    conn.commit()
    conn.close()

    print(f"\n  Saved to: {results_path}")
    print(f"  Logged to SQLite: {SQLITE_DB_PATH}")
    print("\n✅ Week 5 complete. Ready for Week 6 — SASTRA campus dataset.")


if __name__ == "__main__":
    compute_accuracy()