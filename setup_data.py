# ============================================================
# setup_data.py — Downloads BEIR SciFact Dataset
# Run this ONCE before anything else.
# ============================================================

import os
from config import DATA_DIR, RESULTS_DIR, INDEXES_DIR

def download_scifact():
    """Downloads and unzips BEIR SciFact into data/scifact/"""
    from beir import util

    dataset = "scifact"
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    out_dir = DATA_DIR

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(INDEXES_DIR, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "campus"), exist_ok=True)

    data_path = util.download_and_unzip(url, out_dir)
    print(f"\n[setup] SciFact downloaded to: {data_path}")
    print("[setup] Expected files:")
    for fname in ["corpus.jsonl", "queries.jsonl", "qrels/test.tsv"]:
        full = os.path.join(data_path, fname)
        status = "✓" if os.path.exists(full) else "✗ MISSING"
        print(f"  {status}  {full}")
    return data_path


if __name__ == "__main__":
    print("Setting up Project 16 directories and downloading BEIR SciFact...\n")
    download_scifact()
    print("\n[setup] Done. You can now run: python evaluator.py")