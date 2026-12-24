# How to reproduce these results

Complete step-by-step instructions describing what was actually run. Ubuntu was not tested.

## 1. Getting the code

The workspace is published as one folder of a public GitHub repository.

```bash
git clone <repository-url>
```

Then `cd` into this study's folder. All paths below are relative to it.

## 2. System

The run used a Debian 12 (bookworm) Docker container on Linux 6.8 x86_64, with its preinstalled Python 3.12.14 and uv 0.6.14. Nothing was installed with apt. Ubuntu itself was not tested.

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r pyproject.toml
```

Both pyproject.toml and requirements.txt were checked in a clean copy and install the same 31 pinned versions. Alternatively, use `-r requirements.txt` in place of `-r pyproject.toml`.

```
anyio==4.16.0
click==8.5.1
contourpy==1.4.0
cycler==0.12.1
filelock==4.7.0
fonttools==4.69.1
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.2
httpcore2==2.18.1
httpx2==2.18.1
huggingface-hub==2.8.0
idna==3.22
kiwisolver==1.5.1
loguru==0.8.0
matplotlib==3.11.2
numpy==2.5.5
packaging==26.4
pandas==3.1.2
pillow==13.0.0
psutil==7.2.2
pyarrow==27.0.0
pyparsing==3.3.4
python-dateutil==4.0.0
pyyaml==6.0.5
scipy==1.18.1
sentencepiece==0.2.3
tqdm==4.70.2
truststore==0.10.5
typing-extensions==4.16.0
tzdata==2026.6
```

## 3. Data

Two public Hugging Face datasets are downloaded automatically on the first run. No API key, token, or LLM call is needed. No user-uploaded or other private input was used.

**Salesforce/wikitext**, revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Two parquet files from wikitext-103-raw-v1/train, about 157 MB each.

**sedthh/gutenberg_english**, revision `28973b04f28fd7be4a6186a042bc26159d4366ca`. The first four train parquet files, about 340 MB each (about 1.65 GB in total).

Revisions are pinned in config.py (WIKITEXT_REVISION and GUTENBERG_REVISION). The pin was added after the results were produced and resolves to the same snapshot that was used. Downloads go to the default Hugging Face cache. HF_HOME is honoured if set, but the run did not set it.

No environment variable is required. Two optional variables exist. CHART_GEN holds the path of the chart renderer script and CHART_PYTHON selects the interpreter for it. config.py itself sets the numeric library thread counts (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS, MKL_NUM_THREADS) to 1.

## 4. Running the experiment

The commands below are what was actually run, in order. Run times are from the hardware used: 2 CPUs (Intel Xeon Gold 6348, 2.60 GHz), 16 GB RAM limit, no GPU. The full setting was run as separate stages (c, d, e), not as one `method.py all --mode full`.

**(a)** Toy tests for the n-gram smoother (3 s):

```bash
.venv/bin/python test_ngram.py
```

**(b)** Optional small test run (283 s in a clean copy, writes to test_run/):

```bash
.venv/bin/python method.py all --mode test
```

**(c)** Data preparation (184 s, not counting download):

```bash
.venv/bin/python prep_data.py --mode full
```

`method.py prep --mode full` calls the same function.

**(d)** Model training and scoring (6007 s, about 1 h 40 min, 2 worker processes):

```bash
.venv/bin/python method.py units --mode full
```

Before this step, two short preliminary runs were made (`--stages ref`, about 1 min, and `--only-timing`, about 2 min). The main run reused the models they had finished. They are not needed for a fresh run.

**(e)** Analysis and figures (41 s; without CHART_GEN the figure specs are written but no image is rendered):

```bash
CHART_GEN=/ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py \
  .venv/bin/python method.py analyze --mode full
```

**(f)** Segmentation statistics (3 s):

```bash
.venv/bin/python segmentation_stats.py
```

**(g)** Independent audit of headline numbers (24 s):

```bash
.venv/bin/python results/audit_recompute.py > results/audit_recompute_output.txt
```

**(h)** Additional audit checks (6 s):

```bash
.venv/bin/python results/audit_recompute_extra.py > results/audit_recompute_extra_output.txt
```

**(i)** Summary figure for the card (5 s):

```bash
.venv/bin/python card/make_card_figure.py
python3 /ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py \
  --spec card/figure.json --out card/figure
```

**(j)** Mini and preview outputs (4 s):

```bash
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_format_mini_preview.py \
  --input method_out.json
```

**(k)** Schema validation (19 s):

```bash
python3 /ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py \
  --format exp_gen_sol_out --file "$PWD/method_out.json"
```

**Notes.** Steps (g) and (h) need only the results/ and data/ directories, so a reader can check the headline numbers right after cloning, without retraining. Step (e) needs the per-word files under scratch/perword/, which are not published, so run step (d) first. Rerunning (e) gave byte-identical result tables. A repeat of two model units gave identical results. A complete rerun from scratch on another machine was not tried.

**Seeds and settings.** Python `random.Random(0)` reconstructs the excluded pilot articles. `Random(1)` assigns WikiText articles and Gutenberg books to the 5 replicates. `numpy.random.default_rng([0, corpus_index, replicate])` draws the document bootstrap. SentencePiece is trained with one thread. Other settings are in config.py: vocabulary sizes 60 to 32,000, n-gram orders 1 to 6, size limits 20,000, 50,000, and 200,000 stored n-grams.

## 5. Expected output

The table below shows the 12 primary contrasts. The gap is CE(BPE) minus CE(unigram) in bits per word, with 95% confidence intervals over 5 replicates, modified Kneser-Ney smoothing. Values are from results/primary_contrasts.csv, rounded to three decimal places.

| Corpus | Comparison | Gap | 95% CI | Verdict |
|---|---|---|---|---|
| WikiText | order 2 at 20,000 | -0.087 | [-0.142, -0.031] | BPE better |
| WikiText | order 2 at 50,000 | +0.145 | [+0.116, +0.174] | unigram better |
| WikiText | order 3 at 200,000 | -0.037 | [-0.047, -0.027] | BPE better |
| WikiText | best within 20,000 | -0.639 | [-0.687, -0.590] | BPE better |
| WikiText | best within 50,000 | -1.012 | [-1.055, -0.970] | BPE better |
| WikiText | best within 200,000 | +0.026 | [+0.022, +0.031] | unigram better |
| Gutenberg | order 2 at 20,000 | -0.018 | [-0.099, +0.063] | undecided |
| Gutenberg | order 2 at 50,000 | +0.174 | [+0.158, +0.191] | unigram better |
| Gutenberg | order 3 at 200,000 | -- | -- | incomplete |
| Gutenberg | best within 20,000 | -0.669 | [-0.720, -0.617] | BPE better |
| Gutenberg | best within 50,000 | -0.451 | [-0.480, -0.422] | BPE better |
| Gutenberg | best within 200,000 | -0.007 | [-0.009, -0.004] | equivalent* |

*Significant sign favouring BPE. The Gutenberg order-3 at 200,000 row is incomplete because BPE order-3 models cannot reach 200,000 stored n-grams on this corpus (maximum about 188,000).

**Output files.**

- results/primary_contrasts.csv holds the table above and robustness (Witten-Bell) rows, with per-replicate values.
- method_out.json holds per-word predictions and metadata. full_method_out.json, mini_method_out.json, and preview_method_out.json are derived copies.
- results/figures/ holds PNG, PDF, and JSON figure specs.
- card/figure.png is the summary forest plot.
- results/segmentation_stats.csv holds segmentation statistics.
- results/audit_recompute_output.txt and results/audit_recompute_extra_output.txt hold the independent audit output.

There is no paper yet. The numbers appear in README.md.
