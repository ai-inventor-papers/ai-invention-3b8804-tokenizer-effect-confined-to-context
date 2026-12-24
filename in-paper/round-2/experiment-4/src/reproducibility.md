# Reproducibility

## 1. Get the code

Start from a clone of the public repository that publishes this experiment and `cd` into this experiment's folder. All commands below run from that folder.

## 2. Environment

Tested on 2 vCPUs, 16 GB RAM, no GPU, x86-64, Debian 12 container, Python 3.12.14, uv 0.6.14. On Ubuntu (not tested there) install git, curl and uv; uv can provide Python 3.12. Scripts set BLAS and OpenMP threads to 1 and use 2 worker processes.

```
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r pyproject.toml
```

pyproject.toml pins all 36 installed packages. The main ones are numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, pyarrow 27.0.0, sentencepiece 0.2.3, huggingface-hub 2.8.0, matplotlib 3.11.2, loguru 0.8.0, jsonschema 4.26.0 and psutil 7.2.2.

## 3. Data and environment variables

Both datasets are public Hugging Face datasets. No token, no API keys and no LLM calls are needed.

- Salesforce/wikitext, revision `b08601e04326c79dfdd32d625aee71d232d685c3` (wikitext-103-raw-v1 train files).
- sedthh/gutenberg_english, revision `28973b04f28fd7be4a6186a042bc26159d4366ca` (train shards 00000 through 00006 of 00037).

Total download is about 2.5 GB.

Optional environment variables: `HF_HOME` (cache location), `CHART_GEN` (chart renderer path).

Split seeds use Python `random.Random`. Seeds 0 and 1 rebuild earlier pilot selections, and seed 2 draws the confirmation replicates. Bootstrap resampling uses 1,000 document resamples per replicate with a numpy generator seeded `[0, corpus_index, replicate]`.

No files from other experiments are read. The reference values in code_check.py are constants taken from an earlier experiment. No user-supplied inputs are used. Prepared count tables are in `data/` and prep.py reproduces them exactly.

## 4. Commands, in order

One command runs the whole pipeline (download, prep, toy tests, code check, grid, determinism, residual, analysis and figures):

```
.venv/bin/python method.py --config configs/full.json
```

The commands actually run for the published results, in order:

```
.venv/bin/python download.py 7
.venv/bin/python prep.py wikitext
.venv/bin/python prep.py gutenberg
.venv/bin/python tests/test_toy.py
.venv/bin/python code_check.py
.venv/bin/python run_units.py --config configs/smoke.json
.venv/bin/python run_units.py --config configs/full.json --only-corpus wikitext --only-rep 0 --only-V 150,1000,11000
.venv/bin/python timing.py
.venv/bin/python run_units.py --config configs/full.json --deadline <unix-epoch> --stop-file scratch/STOP_GRID
.venv/bin/python restore_grid.py --deadline <unix-epoch>
./finalize.sh
.venv/bin/python /ai-inventor/.claude/skills/aii-json/scripts/aii_json_format_mini_preview.py --input full_method_out.json
mv full_full_method_out.json full_method_out.json
mv mini_full_method_out.json mini_method_out.json
mv preview_full_method_out.json preview_method_out.json
.venv/bin/python results/rederive.py > results/rederive_output.txt
.venv/bin/python /ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py --spec card/figure.json --out card/figure --format png
```

The full run_units.py call was interrupted, so restore_grid.py recomputed lost per-word arrays and ran the remaining units. The `--deadline` flag is optional. finalize.sh runs residual_check.py, the determinism check (run_units.py --verify), analyze.py, results/audit.py, make_mini_preview.py, schema validation and make_figures.py. timing.py is only needed to plan a run and overwrites results/timing.json.

Runtimes on this hardware: data preparation about 1 min (WikiText) and 7 min (Gutenberg). All grid units sum to about 21,500 single-core seconds, about 3 h with 2 workers. restore_grid.py from an empty scratch/ takes about 1 h 40 min. finalize.sh takes 4.5 min. rederive.py takes 1 min.

## 5. Small test run

```
.venv/bin/python method.py --config configs/smoke.json
```

This takes about 7 min including data preparation. It writes results_smoke/ and rewrites data/ with identical files. Its checks.json shows 51 of 61 checks passing because several checks are meant for the full setting.

Also tested on a copy of the final folder: download.py 7, restore_grid.py (2 deleted arrays restored identically, about 40 s), finalize.sh, the mini/preview command, results/rederive.py (identical output) and timing.py. finalize.sh gave identical contrasts.csv, best_within.csv, baselines.csv, predictions_check.csv, accounting.csv and unseen.csv. finalize.sh and rederive.py need scratch/units/, so on a fresh clone run restore_grid.py first.

## 6. What you should get

G is the cross-entropy of the BPE model minus that of the Unigram LM model in bits per word, with the optional encoding. On WikiText and Gutenberg respectively: order 1 at 20k stored n-grams gives G = -0.789 and -0.718; order 2 at 50k gives G = +0.141 and +0.202. 60 of 67 checks pass.

Results appear in the README tables, in results/contrasts.csv, best_within.csv, baselines.csv, predictions_check.csv and checks.json, in results/figures/ and in full_method_out.json. The slide figure is card/figure.png. There is no paper yet.

## 7. Differences from a clean run

Time-limit checks and results/timing.json depend on wall-clock time and differ on a rerun. A clean run has no interruption, so the interruption-related deviations would not apply and the others would. The output-schema check is added by finalize.sh, so method.py alone reports one check fewer. See results/deviations.json for full details.
