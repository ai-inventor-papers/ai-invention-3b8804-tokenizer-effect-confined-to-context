# Reproducibility

## Getting the code

This folder is one folder of a public GitHub repository. Clone the repository, then cd into this folder.

## System

The study ran on Linux x86_64 (Debian 12 container) with 2 CPUs, 16 GB RAM, no GPU (no VRAM), Python 3.12.14, and uv 0.6.14.

On Ubuntu, install the apt packages `git` and `curl`, then install uv:

```bash
curl -LsSf https://astral.sh/uv/0.6.14/install.sh | sh
```

The apt and uv installation lines above were not run in this study, because the container already had uv 0.6.14 and Python 3.12.14 installed.

uv downloads Python 3.12 if the system has none. All dependencies are wheels. Create the environment with:

```bash
bash restore.sh
```

This runs `uv venv --python 3.12 .venv` and `uv pip install --python .venv/bin/python -r requirements.txt`.

Pinned versions (from `pyproject.toml`):

- anyio 4.16.0
- click 8.5.1
- contourpy 1.4.0
- cycler 0.12.1
- filelock 4.7.0
- fonttools 4.69.1
- fsspec 2026.9.0
- h11 0.16.0
- hf-xet 1.8.2
- httpcore2 2.18.1
- httpx2 2.18.1
- huggingface-hub 2.8.0
- idna 3.22
- kiwisolver 1.5.1
- llvmlite 0.50.0
- loguru 0.8.0
- matplotlib 3.10.7
- numba 0.68.1
- numpy 2.5.5
- packaging 26.4
- pandas 3.1.2
- pillow 13.0.0
- psutil 7.2.2
- pyarrow 27.0.0
- pyparsing 3.3.4
- python-dateutil 4.0.0
- pyyaml 6.0.5
- scipy 1.18.1
- sentencepiece 0.2.3
- tqdm 4.70.2
- truststore 0.10.5
- typing-extensions 4.16.0
- tzdata 2026.6

## Downloads

The study uses two HuggingFace datasets:

- Salesforce/wikitext (wikitext-103-raw-v1/train-00000-of-00002.parquet and train-00001-of-00002.parquet)
- sedthh/gutenberg_english (train shards 00000 through 00003 are used; the script also downloads shard 00004, which was not needed)

Together these are about 2 GB. No API keys, tokens, LLM calls, or environment variables are required. Setting `HF_HOME` optionally chooses the cache folder. The prepared word counts in `data/` are published, so downloading is only needed to rebuild them. There are no inputs from other artifacts and no user uploads.

## Commands

Commands in the order they were run, with approximate runtimes.

### a. Prepare data (about 3.5 minutes with the datasets already downloaded)

```bash
.venv/bin/python src/prepare_data.py
```

Verification run that leaves `data/` untouched:

```bash
.venv/bin/python src/prepare_data.py --data-dir scratch/test_data --checks-out scratch/test_data/checks_data.json
```

This reproduced `data/` with identical JSON files and parquet contents.

### b. Run tests (about 25 seconds)

```bash
.venv/bin/python tests/run_tests.py
```

### c. Timing run before the full grid

```bash
bash run_all.sh --units wikitext:0,gutenberg:0 --V 150,1200,6000 --outdir scratch/mini/raw --vocabdir scratch/mini/vocabs
```

Pass runtimes: 289, 44, 32, 25 seconds.

### d. Full grid (about 41 minutes)

```bash
bash run_all.sh
```

Pass runtimes: 1802, 339, 139, 157 seconds.

### e. Gutenberg vocabulary 9000 (about 2 minutes)

```bash
bash run_all.sh --units gutenberg:0,gutenberg:1,gutenberg:2,gutenberg:3,gutenberg:4 --V 9000
```

### f. Sanity checks (under 1 second)

```bash
.venv/bin/python src/sanity_checks.py
```

### g. Analysis (about 15 seconds)

```bash
.venv/bin/python src/analyze.py
```

### h. Validate output schema

```bash
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_gen_sol_out --file "$PWD/method_out.json"
```

### i. Format preview

```bash
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_format_mini_preview.py --input method_out.json
```

### j. Re-derive claims (about 1 minute)

```bash
.venv/bin/python results/rederive.py > results/rederive_output.txt
```

### k. Card figure (a few seconds)

```bash
.venv/bin/python card/make_card_figure.py
```

### Shortcuts

`.venv/bin/python method.py` runs steps a (skipped when `data/` exists), b, d, e, f, and g. Add `--dry-run` to print the commands without running them. Add `--from STEP` to resume from a named step (data, tests, grid, grid_v9000, sanity, analyze). Add `--test` for the small setting, about 4 minutes, writing only under `scratch/test_run/`. Its checks `primary_not_reached` and `pchip_vs_linear` fail there, as expected with three vocabulary sizes.

The grid is resumable and skips rows already in `results/raw`. To recompute from scratch, first move the published results aside:

```bash
mv results/raw results/raw.published && mv results/vocabs results/vocabs.published
```

Do not edit `results/predictions_frozen.md`. The grid and analysis check its hash and refuse to run otherwise.

## Seeds and settings

WikiText article order uses `random.Random(0)` to exclude pilot articles and `random.Random(1)` for the replicate cut. Gutenberg uses `random.Random(1)`. Sampled canonical mass uses 100,000 words with a seed from CRC32 of corpus, replicate, condition, vocabulary size and order. Bootstrap seed is 20261223 with 1,000 resamples. SentencePiece runs with `num_threads=1`. Numerical libraries run single-threaded with 2 worker processes.

Vocabulary sizes: 150, 250, 400, 700, 1200, 2000, 3500, 6000 (9000 Gutenberg only). Orders 1 to 3. Five replicates per corpus.

## Determinism

The data step and the analysis were re-run and gave identical outputs on the same machine. The grid itself was run once. Bit-identical grid results on other hardware were not tested.

## Expected results

There is no paper yet. The numbers appear in the README section "Main results" and in `results/decomposition.csv`, `results/matched_size.csv`, `results/grid.csv`, `results/prediction_outcomes.md`, `method_out.json`, and `figures/`.

Gap = CE(BPE) minus CE(unigram) in bits per word at matched stored n-grams:

| Corpus | Order, stored n-grams | Gap |
|---|---|---|
| WikiText-103 | 2, 20,000 | -0.065 |
| WikiText-103 | 2, 50,000 | +0.163 |
| WikiText-103 | 3, 200,000 | -0.034 |
| Gutenberg | 2, 20,000 | -0.023 |
| Gutenberg | 2, 50,000 | +0.175 |
| Gutenberg | 3, 200,000 | not reached |

Predictions: P1 holds on both corpora. P2 holds on WikiText and fails on Gutenberg. The rival explanation is not supported. All checks pass except `primary_not_reached`.
