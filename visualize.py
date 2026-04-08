# ============================================================
# visualize.py — Week 2: Chunking Ablation Charts
# Produces heatmap + bar chart from SQLite results
# ============================================================

import os
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from config import SQLITE_DB_PATH, RESULTS_DIR


def load_ablation_results(db_path: str = SQLITE_DB_PATH) -> pd.DataFrame:
    """Loads all chunking ablation results from SQLite (reranker=0, MiniLM only)."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("""
        SELECT config_id, chunk_size, overlap, model_name,
               recall_at_5, mrr, embed_time_sec, query_latency_ms
        FROM ablation_results
        WHERE reranker = 0
          AND model_name = 'all-MiniLM-L6-v2'
        ORDER BY chunk_size, overlap
    """, conn)
    conn.close()
    return df


def plot_heatmap(df: pd.DataFrame, metric: str = "recall_at_5"):
    """
    Plots a heatmap: x=chunk_size, y=overlap, color=metric.
    Saves to results/week2_heatmap_{metric}.png
    """
    pivot = df.pivot_table(index="overlap", columns="chunk_size", values=metric)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".4f",
        cmap="YlOrRd",
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
        cbar_kws={"label": metric.replace("_", " ").title()}
    )

    title_metric = "Recall@5" if metric == "recall_at_5" else "MRR"
    ax.set_title(f"Chunking Ablation — {title_metric}\n(embedding: all-MiniLM-L6-v2)", fontsize=13)
    ax.set_xlabel("Chunk Size (tokens)", fontsize=11)
    ax.set_ylabel("Overlap (tokens)", fontsize=11)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"week2_heatmap_{metric}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[visualize] Heatmap saved → {out_path}")


def plot_bar_chart(df: pd.DataFrame):
    """
    Bar chart: all configs ranked by Recall@5.
    Saves to results/week2_bar_chart.png
    """
    df_sorted = df.sort_values("recall_at_5", ascending=True).copy()
    df_sorted["label"] = df_sorted.apply(
        lambda r: f"size={int(r['chunk_size'])}\nov={int(r['overlap'])}", axis=1
    )

    colors = ["#2ecc71" if i == len(df_sorted) - 1 else "#3498db"
              for i in range(len(df_sorted))]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(df_sorted["label"], df_sorted["recall_at_5"], color=colors, edgecolor="white")

    # Add value labels on bars
    for bar, val in zip(bars, df_sorted["recall_at_5"]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)

    ax.set_xlabel("Recall@5", fontsize=11)
    ax.set_title("Chunking Ablation — All 9 Configs Ranked by Recall@5", fontsize=13)
    ax.set_xlim(0, max(df_sorted["recall_at_5"]) + 0.05)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.axvline(x=0.80, color="red", linestyle="--", linewidth=1, label="Target (0.80)")
    ax.legend(fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "week2_bar_chart.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[visualize] Bar chart saved → {out_path}")


def plot_mrr_vs_recall(df: pd.DataFrame):
    """
    Scatter plot: Recall@5 vs MRR, labeled by config.
    Helps see if the best Recall config also wins on MRR.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for _, row in df.iterrows():
        ax.scatter(row["recall_at_5"], row["mrr"], s=80, color="#3498db", zorder=3)
        ax.annotate(
            f"s={int(row['chunk_size'])},ov={int(row['overlap'])}",
            (row["recall_at_5"], row["mrr"]),
            textcoords="offset points", xytext=(5, 4), fontsize=8
        )

    ax.set_xlabel("Recall@5", fontsize=11)
    ax.set_ylabel("MRR", fontsize=11)
    ax.set_title("Recall@5 vs MRR — All Chunk Configs", fontsize=13)
    ax.axvline(x=0.80, color="red", linestyle="--", linewidth=1, alpha=0.6, label="R@5 target")
    ax.axhline(y=0.70, color="orange", linestyle="--", linewidth=1, alpha=0.6, label="MRR target")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "week2_recall_vs_mrr.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[visualize] Scatter plot saved → {out_path}")


if __name__ == "__main__":
    print("Loading results from SQLite...")
    df = load_ablation_results()

    if df.empty:
        print("[ERROR] No results found. Run ablation_runner.py first.")
    else:
        print(f"Loaded {len(df)} configs.\n")
        print(df[["config_id", "chunk_size", "overlap", "recall_at_5", "mrr"]].to_string(index=False))

        plot_heatmap(df, metric="recall_at_5")
        plot_heatmap(df, metric="mrr")
        plot_bar_chart(df)
        plot_mrr_vs_recall(df)

        print("\n[visualize] All charts saved to results/")
