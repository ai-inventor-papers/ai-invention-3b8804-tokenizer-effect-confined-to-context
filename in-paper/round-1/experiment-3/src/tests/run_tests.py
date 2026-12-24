"""Run all unit-test files and record one check per test line in --out (default results/checks_tests.json)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["tests/test_ngram.py", "tests/test_tok.py", "tests/test_analyze.py"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/checks_tests.json", help="check file, relative to the folder")
    out = ROOT / ap.parse_args().out
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
    checks, failed = [], False
    for name in FILES:
        r = subprocess.run([sys.executable, str(ROOT / name)], cwd=ROOT, env=env, capture_output=True,
                           text=True, timeout=900)
        ok = r.returncode == 0
        failed |= not ok
        lines = [ln.strip() for ln in (r.stdout + "\n" + r.stderr).splitlines()]
        passed = [ln[ln.index("PASS "):] for ln in lines if "PASS " in ln]
        passed += [ln for ln in lines if ln.startswith("ok test_")]
        for ln in dict.fromkeys(passed):
            checks.append({"name": f"unit_test {name}", "value": ln, "limit": "plan testing_plan tolerance",
                           "pass": True})
        checks.append({"name": f"unit_test_file {name} exit_code", "value": r.returncode, "limit": 0, "pass": ok})
        print(f"{name}: exit {r.returncode}, {len(passed)} passing test lines")
        if not ok:
            print("\n".join(lines[-30:]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(checks, indent=1))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
