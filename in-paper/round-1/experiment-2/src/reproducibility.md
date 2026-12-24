# Reproducing the results

## 1. Getting the code

Clone the repository and change into this folder.

```bash
git clone <repository-url>
cd <this-folder>
```

Nothing was uploaded as input and no other artifact's output is read.

## 2. System and environment

The run used a Debian GNU/Linux 12 (bookworm) x86_64 container with a 2 CPU quota, 16 GB RAM and no GPU. It was not tested on Ubuntu itself, but the same commands are expected to work there.

The image already had uv 0.6.14 and Python 3.12.14. No additional system packages were installed.

On a bare Ubuntu, install the prerequisites first.

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates
curl -LsSf https://astral.sh/uv/0.6.14/install.sh | sh
```

The `curl` line above was not run here because uv was already present.

Create the virtual environment and install dependencies.

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

requirements.txt and pyproject.toml pin the same 40 packages. Key versions: numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, pyarrow 27.0.0, sentencepiece 0.2.3, huggingface-hub 2.8.0, matplotlib 3.11.2, loguru 0.8.0, pytest 9.2.0, jsonschema 4.26.0.

## 3. Downloads and settings

All downloads are public. No API keys or tokens are needed. No environment variable is required.

Two optional variables exist. `HF_HOME` sets the Hugging Face cache location. `UNITS_DIR` sets the folder the analysis reads grid units from (default `scratch/units`; `method.py --test` sets it itself).

The following datasets are fetched automatically.

**Salesforce/wikitext**, revision `b08601e04326c79dfdd32d625aee71d232d685c3` (pinned in prep_data.py): files `wikitext-103-raw-v1/train-00000-of-00002.parquet` and `train-00001-of-00002.parquet`.

**sedthh/gutenberg_english**, revision `28973b04f28fd7be4a6186a042bc26159d4366ca` (pinned in prep_data.py): files `data/train-00000`, `00001`, `00002` and `00003` of `00037`. A fifth shard is fetched only if these four give too few books; it was not needed here. The revision pin and relative file names in `data/data_summary.json` were added after the first full run. A fresh-environment `method.py --test` run after that change gave byte-identical data tables, document ids and hashes and exactly equal test-setting per-word probabilities.

**MorphyNet**, from `https://raw.githubusercontent.com/kbatsuren/MorphyNet/main/eng/` (branch main, not pinned, so check the hashes below):

- `eng.inflectional.v1.tsv` (21,455,254 bytes, SHA-256 `6295cd9a0e72e260298d8d80dc1e512e5d37ea44617dd2df6fbeef02f50bcc3f`)
- `eng.derivational.v1.tsv` (8,169,109 bytes, SHA-256 `5920edacc1888b14464fc5cd96beea0a721221d56d1dc0e49de22f4c7c537c50`)

Both are stored in `scratch/morphynet/`.

## 4. Commands

Run them in the order below.

### 4a. Quick check (small setting)

```bash
.venv/bin/python method.py --test
```

This runs WikiText replicates 0 and 1 at vocabulary sizes 220, 330, 500, 750, 1000, 1500 and 2200, with token weighting. Output goes to `scratch/test_units`, `scratch/test_results` and `scratch/test_figures`. It takes about 5 minutes when `data/` is already present and about 10 to 13 minutes without (data preparation about 5 to 5.5 minutes, grid about 3.5 to 6 minutes, the rest about 1 minute). Its replicate 0 and 1 values of G on withheld words and I at order 2 (20,000 and 50,000 n-grams) equal the full run's to 4 decimal places.

### 4b. Full run

```bash
.venv/bin/python method.py
```

Stages run in this order: prep_data, make_sets, morph, run_grid, reference_cells, analyse, secondary, exploratory, checks, export, checks_final, export_final, figures. The export_final stage also copies `method_out.json` to `full_method_out.json`.

Honest history: the first full run executed the stages one by one with the individual scripts; `method.py` runs the same scripts. The grid (280 units, 2 worker processes) took about 72 minutes. Four units failed on thread creation and were rerun in 23 seconds after SentencePiece encoding was pinned to one thread. A later `.venv/bin/python method.py --from morph` with finished grid units reused took 8 minutes (of which reference_cells took 1 minute and analyse took 4.5 minutes) and gave the same contrasts. Stage times: prep_data about 5 minutes, make_sets 15 s, morph 10 s.

A full run from nothing takes about 90 minutes on 2 CPUs. `scratch/units` needs about 1.7 GB, `data/` 67 MB and `results/` 37 MB. The Hugging Face downloads need roughly 2 GB of cache. Peak memory of the whole container was 7.8 GB in the first full run and 10.3 GB when other jobs ran alongside.

### 4c. Format copies and schema check

```bash
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_format_mini_preview.py --input method_out.json
cp method_out.json full_method_out.json
```

The second line is needed because the script writes its `full_` copy indented at 101 MB, above a 100 MB limit. The compact copy has identical content.

```bash
.venv/bin/python /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py --format exp_gen_sol_out --file "$PWD/method_out.json"
```

It prints "Validation PASSED".

### 4d. Summary figure

```bash
.venv/bin/python card/figure.py
```

This reads `results/contrasts.csv` and writes `card/figure.png` and `card/figure.pdf`, using the house style of the aii-data-fig-gen skill (published under `tools/`).

### 4e. Independent re-derivation

```bash
.venv/bin/python results/audit_headline.py
```

This needs `scratch/units` and `data/`. It rewrites `results/audit_headline.json` and `.txt`. Its own bootstrap and placebo seeds are fixed. On 2 CPUs it took about 2 minutes.

```bash
.venv/bin/python results/probe_vocabulary_limit.py
```

This needs `data/` and writes `results/probe_vocabulary_limit.csv`. On 2 CPUs it took under 1 minute.

A rerun of both gave identical output files.

### 4f. Tests

```bash
.venv/bin/python -m pytest -q test_ngram.py test_analysis.py
```

161 tests passed in about 10 seconds.

Smoke check of one grid unit (development half only, after `--test`):

```bash
.venv/bin/python check_smoke.py scratch/test_units/wikitext_r0_token_V220.npz
```

It prints "SOME CHECKS FAILED". The flagged lines are the context-free (order 1) models, a known failure reported in README.md.

## 5. Seeds and fixed choices

WikiText article order uses `random.Random(0)` for the pilot split and `random.Random(1)` for the remaining articles. Gutenberg book order uses `random.Random(1)`. Withholding is based on MD5 hashes of the word. Matching uses `random.Random(10000 + replicate)`. The document bootstrap uses `numpy.random.default_rng(20000 + replicate)`. Predictions and the decision rule are stored in `frozen_predictions_2026-12-23.json` (SHA-256 `df727bca3c36e7f2056abb795bc912b84bc06c3a484cdcfb6f1959626ba2568e`).

## 6. Expected outputs

There is no paper yet. README.md is the written report.

**results/contrasts.csv** (the "Primary results" table in README): I at order 2 / 50,000 is -0.130 for WikiText and -0.085 for Gutenberg. G on withheld words at that setting is -0.006 and +0.005. G on matched in-training words (component rows) is +0.124 and +0.090. G at order 3 / 200,000 on WikiText is +0.072. G for best model within 200,000 on Gutenberg is +0.060. Gutenberg order 3 / 200,000 is not evaluable.

**results/checks.csv**: 31 checks, 27 pass, 4 fail.

**method_out.json and full_method_out.json**: 200,364 examples (WikiText 121,219, Gutenberg 79,145). The `mini_` and `preview_` copies hold 3 examples per corpus.

**Figures**: `figures/fig1` through `fig3` and `card/figure.png`.

**Values expected to differ between runs**: elapsed-time fields in `data/data_summary.json`, the unit-test duration and the container peak memory in `results/checks.csv` and in the metadata of `method_out.json`. In a fresh environment without `data/`, the data tables, document ids and hashes came out byte-identical, and the test-setting per-word probabilities were exactly equal.
