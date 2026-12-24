#!/usr/bin/env python3
"""Entry point: run the experiment stages in order as subprocesses, stopping at the first failure.

Usage: .venv/bin/python method.py [--config configs/full.json] [--stages download,prep,...]
The determinism stage recomputes one optional-encoding unigram unit and compares it with the stored one.
The figures stage renders only if the figure skill's chart_gen.py is present or CHART_GEN points to it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parent
CHART_GEN = Path("/ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py")  # renderer of the figure skill
STAGES = ("download", "prep", "test", "codecheck", "grid", "determinism", "residual", "analyze", "figures")


def determinism_uid(config: str) -> str:
    """Unit recomputed by the determinism stage: first corpus and replicate, V=1000 or the second largest."""
    cfg = json.loads((ROOT / config).read_text())
    corpus = cfg["corpora"][0]
    V = 1000 if 1000 in cfg["grid"] else cfg["grid"][-2]
    return f"{corpus}_r{cfg['reps'][corpus][0]}_optional_unigram_V{V}"


def commands(stage: str, config: str) -> list[list[str]]:
    """Script command lines (without the interpreter) of one stage."""
    cfg = ["--config", config]
    return {
        "download": [["download.py", "7"]],
        "prep": [["prep.py", "wikitext"], ["prep.py", "gutenberg"]],
        "test": [["tests/test_toy.py"]],
        "codecheck": [["code_check.py"]],
        "grid": [["run_units.py", *cfg]],
        "determinism": [["run_units.py", *cfg, "--verify", determinism_uid(config)]] if stage == "determinism" else [],
        "residual": [["residual_check.py", *cfg]],
        "analyze": [["analyze.py", *cfg], ["results/audit.py", *cfg], ["analyze.py", *cfg, "--finalize-checks"], ["make_mini_preview.py", *cfg]],
        "figures": [["make_figures.py", *cfg]],
    }[stage]


def run(cmd: list[str]) -> None:
    """Run one script from the workspace root, forwarding its output to the log; exit if it fails."""
    logger.info("run {}", " ".join(cmd))
    with subprocess.Popen([sys.executable, *cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            logger.info("{}", line.rstrip().replace(f"{ROOT}/", ""))
    if proc.returncode != 0:
        logger.error("{} exited with code {}", cmd[0], proc.returncode)
        sys.exit(proc.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/full.json")
    ap.add_argument("--stages", default=",".join(STAGES), help="comma-separated subset of: " + ",".join(STAGES))
    args = ap.parse_args()
    stages = args.stages.split(",")
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        ap.error(f"unknown stages: {unknown}")
    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} | {level:<7} | {message}")
    logger.add(ROOT / "logs" / "method.log", format="{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {message}")
    for stage in stages:
        if stage == "figures" and CHART_GEN.is_file():
            os.environ.setdefault("CHART_GEN", str(CHART_GEN))
        logger.info("stage {}", stage)
        for cmd in commands(stage, args.config):
            run(cmd)
    logger.info("done: {}", ",".join(stages))


if __name__ == "__main__":
    main()
