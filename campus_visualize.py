# ============================================================
# campus_visualize.py — Week 6: Cross-Dataset Comparison Charts
# INT450 — Retrieval Optimisation Study
# ============================================================

import os
import json
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import RESULTS_DIR, SQLITE_DB_PATH


def load_comparison_data():
    """Loads cross-dataset comparison CSV."""
    path = os.path.join(RESULTS_DIR, "week6_cross_dataset_comparison.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("Run campus_evaluator.py first.")
    return pd.read_csv(path)


def load_campus_summary():
    """Loads campus summary JSON."""
    path = os.path.join(RESULTS_DIR, "week6_campus_summary.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def plot_cross_dataset_bar(df: pd.DataFrame):
    """
    Bar chart: BEIR vs Campus on Recall@5 and MRR side by side.
    """
    datasets = df["Dataset"].tolist()
    recall   = df["Recall@5"].tolist()
    mrr      = df["MRR"].tolist()

    x     = np.arange(2)
    width = 0.35
    colors = ["#3498db", "#e74c3c"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Week 6 — Cross-Dataset Comparison\n(chunk=512, overlap=128, all-MiniLM-L6-v2)",
                 fontsize=13)

    # Recall@5
    ax = axes[0]
    bars = ax.bar(datasets, recall, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, recall):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.axhline(y=0.80, color="green", linestyle="--", linewidth=1.2, label="Target (0.80)")
    ax.set_title("Recall@5", fontsize=12)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)

    # MRR
    ax = axes[1]
    bars = ax.bar(datasets, mrr, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, mrr):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.axhline(y=0.70, color="purple", linestyle="--", linewidth=1.2, label="Target (0.70)")
    ax.set_title("MRR", fontsize=12)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "week6_cross_dataset_bar.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[campus_visualize] Bar chart saved → {out}")


def plot_difficulty_breakdown():
    """
    Bar chart: Recall@5 by difficulty (Easy/Medium/Hard) for campus questions.
    """
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        df = pd.read_sql_query("""
            SELECT difficulty, recall_at_5, mrr
            FROM campus_results
            WHERE answer_type = 'answerable'
        """, conn)
    except Exception as e:
        print(f"[campus_visualize] Could not load difficulty data: {e}")
        conn.close()
        return
    conn.close()

    if df.empty:
        print("[campus_visualize] No campus results found.")
        return

    summary = df.groupby("difficulty").agg(
        recall_mean=("recall_at_5", "mean"),
        mrr_mean=("mrr", "mean"),
        count=("recall_at_5", "count")
    ).reset_index()

    order = ["Easy", "Medium", "Hard"]
    summary["difficulty"] = pd.Categorical(summary["difficulty"], categories=order, ordered=True)
    summary = summary.sort_values("difficulty")

    colors = ["#2ecc71", "#f39c12", "#e74c3c"]
    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(summary["difficulty"], summary["recall_mean"],
                  color=colors[:len(summary)], edgecolor="white", width=0.5)

    for bar, val, count in zip(bars, summary["recall_mean"], summary["count"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}\n(n={count})", ha="center", va="bottom", fontsize=10)

    ax.axhline(y=0.80, color="green", linestyle="--", linewidth=1.2, label="Target (0.80)")
    ax.set_title("Campus Recall@5 by Difficulty Level", fontsize=13)
    ax.set_ylabel("Recall@5", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=9)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "week6_difficulty_breakdown.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[campus_visualize] Difficulty breakdown saved → {out}")


def plot_source_breakdown():
    """
    Bar chart: Recall@5 per source PDF document.
    """
    conn = sqlite3.connect(SQLITE_DB_PATH)
    try:
        df = pd.read_sql_query("""
            SELECT source_file, recall_at_5
            FROM campus_results
            WHERE answer_type = 'answerable'
        """, conn)
    except Exception:
        conn.close()
        return
    conn.close()

    if df.empty:
        return

    summary = df.groupby("source_file").agg(
        recall_mean=("recall_at_5", "mean"),
        count=("recall_at_5", "count")
    ).reset_index().sort_values("recall_mean", ascending=True)

    # Shorten long filenames
    summary["short_name"] = summary["source_file"].apply(
        lambda x: x[:35] + "..." if len(x) > 35 else x
    )

    fig, ax = plt.subplots(figsize=(10, max(4, len(summary) * 0.8)))
    bars = ax.barh(summary["short_name"], summary["recall_mean"],
                   color="#3498db", edgecolor="white")

    for bar, val, count in zip(bars, summary["recall_mean"], summary["count"]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.3f} (n={count})", va="center", fontsize=9)

    ax.axvline(x=0.80, color="green", linestyle="--", linewidth=1.2, label="Target (0.80)")
    ax.set_title("Campus Recall@5 by Source Document", fontsize=13)
    ax.set_xlabel("Recall@5", fontsize=11)
    ax.set_xlim(0, 1.15)
    ax.legend(fontsize=9)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "week6_source_breakdown.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[campus_visualize] Source breakdown saved → {out}")


def print_final_summary(df: pd.DataFrame, summary: dict):
    """Prints final Week 6 summary to terminal."""
    print("\n" + "=" * 60)
    print("WEEK 6 — FINAL SUMMARY")
    print("=" * 60)
    print(df[["Dataset", "Recall@5", "MRR", "Questions"]].to_string(index=False))
    print()
    if summary:
        print(f"  Abstention rate : {summary.get('abstention_rate', 'N/A'):.2%}")
        print(f"  Unanswerable Qs : {summary.get('num_unanswerable', 'N/A')}")
        print(f"  Avg Latency     : {summary.get('avg_latency_ms', 'N/A'):.1f} ms")
    print("=" * 60)

    beir   = df[df["Dataset"] == "BEIR SciFact"]["Recall@5"].values[0]
    campus = df[df["Dataset"] == "SASTRA Campus"]["Recall@5"].values[0]
    diff   = campus - beir
    print(f"\n  Generalisation gap: {diff:+.4f} "
          f"({'Campus > BEIR' if diff > 0 else 'BEIR > Campus'})")
    print(f"  → Optimal config {'generalises well' if abs(diff) < 0.05 else 'shows domain shift'} "
          f"to SASTRA campus data.")


if __name__ == "__main__":
    print("=" * 60)
    print("Week 6 — Visualisation")
    print("=" * 60)

    df      = load_comparison_data()
    summary = load_campus_summary()

    plot_cross_dataset_bar(df)
    plot_difficulty_breakdown()
    plot_source_breakdown()
    print_final_summary(df, summary)

    print(f"\n[campus_visualize] All charts saved to results/")
    print(f"Next: Week 7 — Streamlit dashboard")