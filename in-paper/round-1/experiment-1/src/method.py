"""Entry point: method.py {prep,units,analyze,all} --mode {full,test}."""
from __future__ import annotations

import config  # noqa: F401  -- must be first: pins the thread env vars

import argparse
import subprocess
import sys

from loguru import logger


@logger.catch(reraise=True)
def main() -> None:
    ap = argparse.ArgumentParser(description="BPE vs unigram tokenizer under isolated-word n-gram models.")
    ap.add_argument("command", choices=("prep", "units", "analyze", "all"))
    ap.add_argument("--mode", required=True, choices=config.MODES)
    ap.add_argument("--stages", "--stage-list", default=None,
                    help="units: comma list of ref,tuning_check,determinism,batch1,batch2,dsep,interp,ts")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--orders-max", type=int, default=None, help="units: highest piece order (cut rule)")
    ap.add_argument("--skip-v", default="", help="units: comma list of V to leave out")
    ap.add_argument("--only-timing", action="store_true", help="units: time a few units and project the queue")
    args = ap.parse_args()
    config.setup_logging(args.mode, f"method_{args.command}")

    if args.command == "all":
        subprocess.run([sys.executable, str(config.WS / "test_ngram.py")], cwd=config.WS, check=True)

    if args.command in ("prep", "all"):
        import prep_data

        config.setup_logging(args.mode, "prep_data")
        prep_data.run(args.mode)

    failed: list[str] = []
    if args.command in ("units", "all"):
        import run_units

        failed = run_units.run(
            args.mode,
            stages=args.stages.split(",") if args.stages else None,
            workers=args.workers,
            orders_max=args.orders_max,
            skip_v=[int(v) for v in args.skip_v.split(",") if v.strip()],
            timing=args.only_timing,
        )

    if args.command in ("analyze", "all"):
        import analyze

        config.setup_logging(args.mode, "analyze")
        analyze.run(args.mode)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
