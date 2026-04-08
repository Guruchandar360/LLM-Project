# ============================================================
# visualize_week3.py — Week 3: Embedding Comparison Charts
# Produces radar chart + comparison bar charts from SQLite
# ============================================================

import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from config import SQLITE_DB_PATH, RESULTS_DIR, BEST_CHUNK_SIZE, BEST_OVERLAP


def load_week3_results(db_path: str = SQLITE_DB_PATH) -> pd.DataFrame:
    """Loads Week 3 embedding comparison results from SQLite."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("""
        SELECT config_id, chunk_size, overlap, model_name,
               recall_at_5, mrr, embed_time_sec, memory_mb, query_latency_ms
        FROM ablation_results
        WHERE config_id LIKE 'week3_%'
          AND reranker = 0
        ORDER BY recall_at_5 DESC
    """, conn)
    conn.close()
    return df


def normalise_for_radar(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalises all 4 metrics to [0, 1] for radar chart.
    For time/memory: lower is better → invert after normalising.
    """
    df = df.copy()

    # Recall@5 and MRR: higher is better
    for col in ["recall_at_5", "mrr"]:
        min_v, max_v = df[col].min(), df[col].max()
        if max_v - min_v == 0:
            df[f"{col}_norm"] = 1.0
        else:
            df[f"{col}_norm"] = (df[col] - min_v) / (max_v - min_v)

    # Speed (embed_time_sec): lower is better → invert
    for col in ["embed_time_sec", "memory_mb", "query_latency_ms"]:
        min_v, max_v = df[col].min(), df[col].max()
        if max_v - min_v == 0:
            df[f"{col}_norm"] = 1.0
        else:
            # Invert so that faster/smaller = closer to 1
            df[f"{col}_norm"] = 1 - (df[col] - min_v) / (max_v - min_v)

    return df


def plot_radar_chart(df: pd.DataFrame):
    """
    Radar chart: 4 axes (Recall@5, MRR, Speed, Memory Efficiency),
    one line per embedding model.
    Saves to results/week3_radar_chart.png
    """
    df_norm = normalise_for_radar(df)

    categories = ["Recall@5", "MRR", "Speed\n(embed time)", "Memory\nEfficiency"]
    N = len(categories)

    # Angles for each axis
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # close the polygon

    colors = ["#3498db", "#e74c3c", "#2ecc71"]
    short_names = [m.replace("all-", "").replace("-v2", "").replace("-v1", "")
                   for m in df_norm["model_name"]]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for i, (_, row) in enumerate(df_norm.iterrows()):
        values = [
            row["recall_at_5_norm"],
            row["mrr_norm"],
            row["embed_time_sec_norm"],
            row["memory_mb_norm"]
        ]
        values += values[:1]  # close the polygon

        ax.plot(angles, values, "o-", linewidth=2, color=colors[i], label=short_names[i])
        ax.fill(angles, values, alpha=0.1, color=colors[i])

    # Axis labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=7, color="grey")
    ax.set_ylim(0, 1)

    ax.set_title("Embedding Model Comparison\n(normalised — larger = better)",
                 fontsize=13, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "week3_radar_chart.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[visualize_week3] Radar chart saved → {out_path}")


def plot_metric_bars(df: pd.DataFrame):
    """
    4-panel bar chart showing each metric per model side by side.
    Saves to results/week3_metric_bars.png
    """
    short_names = [m.replace("all-", "").replace("-v2", "").replace("-v1", "")
                   for m in df["model_name"]]
    colors = ["#3498db", "#e74c3c", "#2ecc71"]

    metrics = [
        ("recall_at_5", "Recall@5", True, 0.80),
        ("mrr", "MRR", True, 0.70),
        ("embed_time_sec", "Embed Time (sec)", False, None),
        ("query_latency_ms", "Query Latency (ms)", False, None),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    fig.suptitle(f"Embedding Model Comparison (chunk={BEST_CHUNK_SIZE}, overlap={BEST_OVERLAP})",
                 fontsize=13)

    for ax, (col, label, higher_better, target) in zip(axes, metrics):
        bars = ax.bar(short_names, df[col], color=colors, edgecolor="white", width=0.5)

        for bar, val in zip(bars, df[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}" if val < 10 else f"{val:.1f}",
                    ha="center", va="bottom", fontsize=9)

        if target:
            ax.axhline(y=target, color="red", linestyle="--", linewidth=1,
                       label=f"Target ({target})")
            ax.legend(fontsize=8)

        ax.set_title(label, fontsize=11)
        ax.set_ylabel(label, fontsize=9)
        ax.tick_params(axis="x", labelsize=9)

        note = "↑ better" if higher_better else "↓ better"
        ax.set_xlabel(note, fontsize=8, color="gray")

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "week3_metric_bars.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[visualize_week3] Metric bars saved → {out_path}")


if __name__ == "__main__":
    print("Loading Week 3 results from SQLite...")
    df = load_week3_results()

    if df.empty:
        print("[ERROR] No Week 3 results found. Run embedding_comparison.py first.")
    else:
        print(f"Loaded {len(df)} models.\n")
        print(df[["model_name", "recall_at_5", "mrr",
                  "embed_time_sec", "memory_mb", "query_latency_ms"]].to_string(index=False))

        plot_radar_chart(df)
        plot_metric_bars(df)

        print("\n[visualize_week3] All charts saved to results/")
        print("\nNext: update config.py with BEST_EMBEDDING_MODEL, then run Week 4.")
