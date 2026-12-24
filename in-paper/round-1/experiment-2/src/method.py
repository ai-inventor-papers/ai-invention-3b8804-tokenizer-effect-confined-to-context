"""Run the whole study, stage by stage: data, withholding sets, model grid, analysis, checks, figures.

    python method.py                    # all stages
    python method.py --from analyse     # resume at a stage
    python method.py --to run_grid      # stop after a stage
    python method.py --list             # show the stages
    python method.py --test             # small setting, writes only under scratch/test_*

Compared methods: subword n-gram models over BPE and over unigram-LM SentencePiece tokenizers. Baseline: a
character n-gram model. Grid units already in scratch/units are reused when their recorded settings match;
they do not record a hash of data/, so remove them if the data stage has changed.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parent

# name, script, arguments
STAGES: list[tuple[str, str, list[str]]] = [
    ("prep_data", "prep_data.py", []),
    ("make_sets", "make_sets.py", []),
    ("morph", "morph.py", []),
    ("run_grid", "run_grid.py", []),
    ("reference_cells", "reference_cells.py", []),
    ("analyse", "analyse.py", []),
    ("secondary", "secondary.py", []),
    ("exploratory", "exploratory.py", []),
    ("checks", "checks.py", []),
    ("export", "analyse.py", ["--export"]),
    ("checks_final", "checks.py", []),          # second pass: the schema check reads a file with metadata
    ("export_final", "analyse.py", ["--export"]),
    ("figures", "figures.py", []),
]

# small test setting: WikiText, replicates 0 and 1, seven vocabulary sizes, token weighting only
TEST_UNITS, TEST_RESULTS, TEST_FIGURES = "scratch/test_units", "scratch/test_results", "scratch/test_figures"
TEST_SUBSET = ["--corpora", "wikitext", "--reps", "0", "1"]
TEST_VS = ["220", "330", "500", "750", "1000", "1500", "2200"]
DATA_FILES = {"prep_data": "doc_counts", "make_sets": "sets", "morph": "morph"}


def test_stages() -> list[tuple[str, str, list[str]]]:
    """Data stages only if their files are missing (they have no reduced setting), then a subset of the rest."""
    missing = [s for s in STAGES if s[0] in DATA_FILES and not all(
        (ROOT / "data" / f"{DATA_FILES[s[0]]}_{c}_r{r}.parquet").exists()
        for c in ("wikitext", "gutenberg") for r in range(5))]
    return missing + [
        ("run_grid", "run_grid.py", ["--outdir", TEST_UNITS, *TEST_SUBSET, "--weightings", "token", "--vs", *TEST_VS]),
        ("analyse", "analyse.py", [*TEST_SUBSET, "--outdir", TEST_RESULTS]),
        ("secondary", "secondary.py", [*TEST_SUBSET, "--outdir", TEST_RESULTS]),
        ("figures", "figures.py", ["--outdir", TEST_RESULTS, "--figdir", TEST_FIGURES]),
    ]


@logger.catch(reraise=True)
def main() -> None:
    names = [name for name, _, _ in STAGES]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=names, default=names[0])
    ap.add_argument("--to", dest="stop", choices=names, default=names[-1])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--test", action="store_true", help="small setting under scratch/test_*; ignores --from/--to")
    args = ap.parse_args()
    if args.list:
        print("\n".join(names))
        return
    (ROOT / "logs").mkdir(exist_ok=True)
    logger.add(ROOT / "logs" / "method.log", level="INFO")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
    if args.test:
        env["UNITS_DIR"] = str(ROOT / TEST_UNITS)
        plan = test_stages()
    else:
        env.pop("UNITS_DIR", None)
        plan = STAGES[names.index(args.start):names.index(args.stop) + 1]
    for name, script, extra in plan:
        t0 = time.time()
        logger.info(f"stage {name}: {script} {' '.join(extra)}")
        subprocess.run([sys.executable, str(ROOT / script), *extra], cwd=ROOT, env=env, check=True)
        logger.info(f"stage {name} done in {time.time() - t0:.0f}s")
        if name == "export_final":  # full_method_out.json: same content, kept compact (under 100 MB)
            shutil.copyfile(ROOT / "method_out.json", ROOT / "full_method_out.json")


if __name__ == "__main__":
    main()
