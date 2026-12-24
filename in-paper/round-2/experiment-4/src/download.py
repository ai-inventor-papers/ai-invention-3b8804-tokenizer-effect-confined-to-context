#!/usr/bin/env python3
"""Download the pinned WikiText-103 and Project Gutenberg parquet files into the Hugging Face cache."""
import json
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
WIKI_REPO, WIKI_REV = "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI_FILES = [f"wikitext-103-raw-v1/train-0000{i}-of-00002.parquet" for i in range(2)]
GUT_REPO, GUT_REV = "sedthh/gutenberg_english", "28973b04f28fd7be4a6186a042bc26159d4366ca"
GUT_HASHES = ["f5fce855b93d2d02", "9f227d74fc154ce9", "bea1b37be317e1da", "04e66b9f8137658b",
              "f6c07110175b63c4", "ba4d58fedca00030", "7b789f01c0c22b60", "6bbe2fa08aa33167",
              "033888fa3848dd16", "8b793451f276e572", "316f04ddc46599fe"]
GUT_FILES = [f"data/train-{i:05d}-of-00037-{h}.parquet" for i, h in enumerate(GUT_HASHES)]


def fetch(repo: str, rev: str, name: str, attempts: int = 6) -> str:
    """Download one file (resumable), retrying on transient errors; return its local path."""
    for a in range(attempts):
        try:
            return hf_hub_download(repo, name, repo_type="dataset", revision=rev)
        except Exception as exc:  # network errors of several types
            print(f"retry {a} {name}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            time.sleep(10 * (a + 1))
    raise RuntimeError(f"download failed: {name}")


if __name__ == "__main__":
    n_shards = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    jobs = [(WIKI_REPO, WIKI_REV, f) for f in WIKI_FILES] + [(GUT_REPO, GUT_REV, f) for f in GUT_FILES[:n_shards]]
    for repo, rev, name in jobs:
        t = time.time()
        p = fetch(repo, rev, name)
        print(f"done {name} {Path(p).stat().st_size/1e6:.0f}MB {time.time()-t:.0f}s", flush=True)
    print("ALL DONE", flush=True)
