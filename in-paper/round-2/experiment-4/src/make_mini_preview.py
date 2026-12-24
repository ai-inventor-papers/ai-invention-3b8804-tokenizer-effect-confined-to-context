#!/usr/bin/env python3
"""Write mini_method_out.json and preview_method_out.json next to full_method_out.json.

Usage: .venv/bin/python make_mini_preview.py --config configs/full.json
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def truncate(x):
    """Cut every string value longer than 200 characters, recursively."""
    if isinstance(x, str):
        return x[:200] + "..." if len(x) > 200 else x
    if isinstance(x, list):
        return [truncate(v) for v in x]
    if isinstance(x, dict):
        return {k: truncate(v) for k, v in x.items()}
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    out_dir = json.loads((ROOT / args.config).read_text())["out_dir"]
    src_dir = ROOT if out_dir == "results" else ROOT / out_dir
    full = json.loads((src_dir / "full_method_out.json").read_text())
    mini = {"metadata": full["metadata"],
            "datasets": [{**d, "examples": d["examples"][:3]} for d in full["datasets"]]}
    for name, obj in (("mini_method_out.json", mini), ("preview_method_out.json", truncate(mini))):
        (src_dir / name).write_text(json.dumps(obj, indent=1))
        print(f"wrote {name}: {(src_dir / name).stat().st_size} bytes")


if __name__ == "__main__":
    main()
