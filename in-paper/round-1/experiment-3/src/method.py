"""Reproduce the whole study in order; stops at the first failing step.

--test runs the same pipeline on a small setting (replicate 0 of each corpus, three vocabulary sizes) and writes
its outputs under scratch/test_run/ only (plus the logs); it needs the prepared data/ and leaves it unchanged.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ".venv/bin/python"
STEPS = {
    "data": [PY, "src/prepare_data.py"],
    "tests": [PY, "tests/run_tests.py"],
    "grid": ["bash", "run_all.sh"],
    "grid_v9000": ["bash", "run_all.sh", "--units", ",".join(f"gutenberg:{r}" for r in range(5)), "--V", "9000"],
    "sanity": [PY, "src/sanity_checks.py"],
    "analyze": [PY, "src/analyze.py"],
}

TEST_DIR = "scratch/test_run"
TEST_V = "150,1200,6000"
TEST_STEPS = {
    "tests": [PY, "tests/run_tests.py", "--out", f"{TEST_DIR}/checks_tests.json"],
    "grid": ["bash", "run_all.sh", "--units", "wikitext:0,gutenberg:0", "--V", TEST_V,
             "--outdir", f"{TEST_DIR}/raw", "--vocabdir", f"{TEST_DIR}/vocabs"],
    "analyze": [PY, "src/analyze.py", "--rawdir", f"{TEST_DIR}/raw", "--outdir", f"{TEST_DIR}/results",
                "--figdir", f"{TEST_DIR}/figures", "--method-out", f"{TEST_DIR}/method_out.json",
                "--expected-V", TEST_V, "--expected-units", "2"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from", dest="start", choices=list(STEPS), default="data", help="first step to run")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--test", action="store_true", help="small run writing only under scratch/test_run/")
    args = ap.parse_args()
    names = list(STEPS)
    steps = STEPS
    selected = names[names.index(args.start):]
    if args.test:
        steps = TEST_STEPS
        selected = [n for n in selected if n in TEST_STEPS]
        if not (ROOT / "data/data_summary.json").exists():
            sys.exit("--test needs the prepared data: run .venv/bin/python src/prepare_data.py first")
        # a fresh test run: the grid passes would otherwise resume from the rows of an earlier test
        if args.start in ("data", "tests", "grid") and not args.dry_run:
            shutil.rmtree(ROOT / TEST_DIR, ignore_errors=True)
    for name in selected:
        cmd = steps[name]
        if name == "data" and (ROOT / "data/data_summary.json").exists():
            print(f"[{name}] skipped: data/data_summary.json exists", flush=True)
            continue
        print(f"[{name}] {shlex.join(cmd)}", flush=True)
        if not args.dry_run:
            code = subprocess.run(cmd, cwd=ROOT).returncode
            if code:
                print(f"step {name} failed with exit code {code}", file=sys.stderr)
                sys.exit(code)


if __name__ == "__main__":
    main()
