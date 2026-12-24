#!/usr/bin/env bash
# Run the grid passes in order (A: native/Viterbi/character, B: longest match, C: marginal scoring orders 1-2,
# D: marginal scoring order 3). Every pass is resumable. Extra arguments are passed to every pass, e.g.
#   bash run_all.sh                                   # full grid into results/raw
#   bash run_all.sh --units wikitext:0 --V 150,1200 --outdir scratch/mini/raw --vocabdir scratch/mini/vocabs
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for p in A B C D; do
  start=$(date +%s)
  .venv/bin/python src/run_grid.py --pass "$p" --workers 2 "$@" > /dev/null
  echo "pass $p finished in $(( $(date +%s) - start )) s ($(date -u +%FT%TZ))"
done
