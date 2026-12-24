# BPE vs Unigram LM tokenizers for n-gram word-frequency prediction

## Question

Does the choice of tokenizer (BPE or Unigram LM) measurably change how well a small n-gram model predicts English word frequencies?

Yes, measurably, but no tokenizer wins overall, and which one is ahead depends on n-gram order, model size, and end-of-word encoding. With the optional encoding, BPE leads at order 1 by about 0.7 to 0.8 bits per word at 20,000 stored n-grams. Unigram LM leads at order 2 with 50,000 stored n-grams by 0.14 and 0.20 bits (WikiText, Gutenberg), and at order 3 the differences fall to at most 0.06 bits. The separate encoding widens Unigram LM's order-2 lead at 50,000 stored n-grams, and the fused encoding widens BPE's order-1 lead. No cell has one encoding favoring BPE and another favoring Unigram LM.

## Method

The experiment runs on CPU (2 vCPUs, 16 GB) with no LLM calls. Two corpora provide confirmation text not used in earlier pilot work: WikiText-103 (Salesforce/wikitext) and Project Gutenberg English (sedthh/gutenberg_english). Each corpus provides 5 replicates of 5M training, 0.5M development, and 1M test words, all lowercase a-z and up to 30 letters, stored as isolated counts.

SentencePiece 0.2.3 trains both BPE and Unigram LM tokenizers with identical settings at vocabulary sizes from 150 to 32,000. Subword n-gram models of orders 1 to 3 use interpolated modified Kneser-Ney smoothing with discounts tuned on development words (Witten-Bell as a check). Tokenizers are compared at matched stored-n-gram counts by log-linear interpolation between neighbouring vocabulary sizes.

The gap G = CE(BPE) - CE(Unigram LM) is the outcome, where CE is held-out cross-entropy in bits per word, so positive G means Unigram LM is better. Of the three end-of-word encodings tested, the optional one appends '$' and the tokenizer either merges it into a piece or leaves it alone. The separate encoding forces '$' as its own piece, and the fused encoding upper-cases the last letter with no separate symbol. Extra conditions on Unigram LM with the optional vocabulary are a lone-marker ban and greedy longest match. Baselines are character n-gram models and a word list backing off to a character trigram. All predictions were hashed before test scoring (results/predictions_frozen.md).

## Results

G values in the tables below are means of 5 replicates. 95% t confidence intervals are shown where available. A cell is "undecided" when the interval includes zero or G is smaller than the interpolation error (see deviations below).

### Optional encoding (Kneser-Ney)

| Order, stored n-grams | WikiText | Gutenberg |
|---|---|---|
| 1, 20k | -0.789 [-0.826, -0.752] BPE better | -0.718 [-0.780, -0.655] BPE better |
| 2, 20k | -0.049 [-0.104, +0.006] undecided | -0.012 [-0.074, +0.049] undecided |
| 2, 50k | +0.141 [+0.087, +0.196] Unigram LM better | +0.202 [+0.172, +0.232] Unigram LM better |
| 3, 150k | -0.056 [-0.070, -0.041] BPE better | -0.009 [-0.013, -0.004] undecided\* |
| 3, 200k | -0.036 [-0.043, -0.028] undecided\* | incomplete (1 replicate) |

\*G is smaller than the interpolation error.

At order 1 BPE is consistently ahead, at order 2 with 50k stored n-grams Unigram LM is consistently ahead, and at order 3 the gap is small or unresolved on both corpora.

### Separate and fused encodings

G values are WikiText / Gutenberg. Verdicts in parentheses follow the same order.

| Order, stored n-grams | Separate | Fused |
|---|---|---|
| 1, 20k | -0.702 / -0.532 (BPE, BPE) | -1.214 / -1.134 (BPE, BPE) |
| 2, 20k | +0.307 / +0.233 (Unigram LM, Unigram LM) | +0.001 / -0.036 (undecided, undecided) |
| 2, 50k | +0.483 / +0.259 (Unigram LM, Unigram LM) | +0.177 / +0.186 (Unigram LM, Unigram LM) |
| 3, 150k | -0.175 / -0.063 (BPE, BPE) | -0.041 / -0.011 (BPE, undecided) |
| 3, 200k | -0.101 / -0.032 (BPE, BPE) | -0.022 / incomplete (undecided, incomplete) |

Encoding effects on G, measured as the change relative to the optional encoding (counted when |mean| > 0.1 and the interval excludes zero on both corpora):

- The fused encoding widens BPE's lead at order 1, 20k by 0.425 (WikiText) and 0.416 (Gutenberg).
- The separate encoding shifts order 2, 20k toward Unigram LM by +0.356 (WikiText) and +0.245 (Gutenberg).
- The lone-marker ban shifts G against Unigram LM at order 1, 20k (-0.983 / -0.845) and order 2, 50k (-0.281 / -0.315).
- No cell has one encoding favoring BPE and another favoring Unigram LM.
- Holm-adjusted tests on the separate and fused changes survive in 7 of 10 (WikiText) and 4 of 8 (Gutenberg).
- Switching to Witten-Bell changes two G verdicts. Gutenberg order 3, 200k separate and WikiText order 3, 150k fused both move from BPE better to undecided.

### Best model within a budget

Vocabulary size and n-gram order (1 to 3) are chosen to minimize development CE at each budget. Optional encoding.

| Budget | G: WikiText / Gutenberg |
|---|---|
| 20k | -0.772 / -0.707 |
| 50k | -1.023 / -0.669 |
| 150k | -0.003 / +0.001 |
| 200k | +0.024 / -0.010 |

- At 20k and 50k, BPE's best model is order 1 with a large vocabulary, so BPE leads.
- At 50k the winner depends on the encoding. With the separate encoding, Unigram LM leads (+0.468 / +0.321). Restricted to orders 2 and 3, the optional-encoding G at 50k is +0.097 / +0.134 and both intervals include zero.
- At 150k and 200k the gap is near zero on both corpora.

### Baselines

Test CE in bits per word, WikiText / Gutenberg. The word list uses Witten-Bell smoothing and the subword models use Kneser-Ney.

| Budget | BPE best | Unigram LM best | Character a-z | Word list + char trigram |
|---|---|---|---|---|
| 20k | 12.46 / 11.18 | 13.24 / 11.89 | 16.25 / 13.65 | 12.77 / 11.24 |
| 50k | 12.07 / 10.89 | 13.10 / 11.56 | 14.86 / 12.48 | 11.74 / 10.66 |
| 150k | 11.53 / 10.53 | 11.53 / 10.53 | 13.16 / 11.22 | 11.47 / 10.56 |
| 200k | 11.45 / 10.49 | 11.42 / 10.50 | 12.71 / 10.96 | 11.47 / 10.56 |

- Both tokenizers beat the character model at every budget.
- The word list beats both tokenizers at 50k on both corpora. At 150k and 200k the word list uses fewer n-grams than allowed because it cannot grow past the training vocabulary.
- At 20k BPE beats the word list and the word list beats Unigram LM. At 150k the word list beats both tokenizers on WikiText but not on Gutenberg. At 200k both tokenizers beat the word list. These orderings hold in all 5 replicates.

### Order-1 gap decomposition

At order 1, 20k with the optional encoding, test words were split by whether each tokenizer's segmentation contains a lone '$' piece. Of G = -0.79 (WikiText) / -0.72 (Gutenberg), words where only Unigram LM has a lone '$' contribute -0.29 / -0.30 and words where neither tokenizer does contribute -0.50 / -0.42.

### Never-seen test words

At order 2, 20k the optional-encoding G for never-seen words is -0.255 / -0.177 and the separate-encoding G is +0.125 / +0.354. Correlation of log-probability with log test frequency (order 2, 50k, BPE and Unigram LM, optional encoding) is 0.47 to 0.63 for seen words and between -0.01 and 0.04 for never-seen words.

### Pre-registered predictions

30 clauses were pre-registered and hashed before scoring.

- Optional-encoding gap sign by model size: 5 of 5 held (the two order-2 20k intervals include zero).
- Separate marker: 7 of 7 held.
- Fused encoding: 2 of 4 held. The prediction that fused would shrink BPE's order-1 lead by at least 0.15 failed; it widened the lead by 0.42 on WikiText. The order-2 20k change was negative on Gutenberg.
- Lone-marker ban: 0 of 8 held. The ban was predicted to help Unigram LM but made results worse.
- Longest match: 4 of 6 held. Greedy longest match has lower CE than both native Unigram LM and BPE at order 2, 50k on both corpora. The two clauses saying the ban obtains half that gain failed.
- The same pass/fail pattern holds under Witten-Bell.
- Overall, 18 of 30 clauses held. Among the passes, the order-2 20k optional-encoding intervals include zero and the Gutenberg value at that cell is below the interpolation error. The WikiText order-3 200k value is below the interpolation error, and the WikiText fused change at order 2 20k has an interval including zero.

### Independent re-derivation

results/rederive.py (output results/rederive_output.txt) recomputes headline numbers from per-unit rows, per-word files, count tables and per-word flags without importing the analysis code. Values match. Direct per-word correlations give 0.475 to 0.625 for seen words where interpolated correlations give 0.474 to 0.621. Of 5,340 neighbouring pairs on the final grid, 30 fail to increase, against 32 of 5,472 when midpoint-only sizes are included. A placebo test swaps BPE and Unigram LM log-probabilities per test word across 200 random repeats. It gives a false "better" verdict in 1.1% of cases, or 3.0% without the interpolation-error rule, with no marking change that counts. On average the placebo produces 0.07 (WikiText) and 0.055 (Gutenberg) Holm survivors and near-zero correlations with shuffled test counts. The script reads scratch/units/, so on a fresh clone run restore_grid.py first.

## Checks and deviations

60 of 67 checks pass (results/checks.json). Reference cross-entropies from an earlier experiment are reproduced within 1e-6 bits with identical stored n-gram counts, and all 9 toy tests pass. An independent recomputation of four contrast values (results/audit.py) agrees within 6e-9 bits, and recomputing a unit gives identical output. All data, split, and output-schema assertions pass.

Deviations (full list in results/deviations.json):

- Midpoint interpolation error exceeds the 0.01-bit limit (0.0402 bits on WikiText, 0.0286 on Gutenberg after one round of midpoint additions). G values smaller than this error are reported as undecided, changing 8 verdicts (order-3 cells and one order-2 20k fused cell).
- Stored n-grams did not increase with vocabulary size in 32 of 5,472 neighbouring pairs of trained vocabulary sizes (order 3, largest drop 0.64%). Interpolation uses the bracketing pair with the lowest development CE.
- Gutenberg order 3 at 200,000 stored n-grams: BPE with the optional and fused encodings reaches this size in only 1 of 5 replicates, reported as incomplete.
- The run was interrupted and resumed, so two time limits from the original start failed (grid launched after 2 h, last job after 4 h 45 min).
- After the second interruption, per-word arrays and the Python environment were lost. 362 units were recomputed and matched stored results with 0 differences. Predictions, grid, and decision rules were not changed.
- Gutenberg replicates 1 to 4 were first run only on vocabulary sizes bracketing the fixed cells and later completed to the full grid. Final results use the full grid for all 5 replicates.
- The analysis code was edited during the resume after partial results had been seen (missing-array handling, extra check lines, figure labels). Statistics and decision rules were not changed.
- The optional word-initial marker experiment was not run.
- On Gutenberg with the separate end-of-word encoding, the Unigram LM tokenizer could not fill a vocabulary of 32,000 in any of the 5 replicates. SentencePiece's hard_vocab_limit=False was used, and the actual vocabulary sizes are 27,135 to 28,194.
- Scope: isolated words, one canonical segmentation, count-based models, English a-z only. These results are not evidence about neural language models or running text.

## Layout

- `method.py` entry point with stages download, prep, test, codecheck, grid, determinism, residual, analyze, figures
- `download.py`, `prep.py` data download and preparation
- `ngram.py` smoothed n-gram model
- `tok.py` end-of-word encodings, SentencePiece training, segmentation variants
- `run_units.py` grid driver and midpoint check
- `interp.py` matched-size interpolation
- `analyze.py` contrasts, tables, checks, writes full_method_out.json
- `code_check.py`, `residual_check.py` checks
- `make_figures.py`, `make_mini_preview.py` figure generation
- `timing.py` runtime projection; `restore_grid.py`, `finalize.sh` helpers for this run's resumption (use method.py instead of finalize.sh)
- `configs/` full.json, smoke.json
- `docs/interfaces.md` file formats (section numbers cited in docstrings refer to an experiment plan not included here)
- `tests/test_toy.py` toy tests
- `pyproject.toml` pinned dependencies
- `full_method_out.json` and mini_ and preview_ variants (one example per corpus, replicate, encoding, condition, vocabulary size, order, smoother)
- `data/` prepared word-count tables (28 MB)
- `results/` contrasts.csv, cells.csv, best_within.csv, equal_vocab.csv, accounting.csv, gap_by_frequency.csv (exploratory, not pre-registered), unseen.csv, correlations.csv, baselines.csv, baseline_gap_shares.csv, predictions_check.csv, predictions_frozen.md and .sha256, checks.json, deviations.json, data_manifest.json, midpoint_\*.json, residual_interpolation.json, rows/ (one JSONL per trained unit), per_word/\*.parquet (test-word log-probabilities at bracketing vocabulary sizes with brackets.json mapping columns to interpolation weights, 159 MB total, each file under 20 MB), audit.py and audit.json, rederive.py and rederive_output.txt, figures/ (fig1 G at the cells, fig2 change in G by encoding, fig3 CE against stored n-grams with baselines, fig4 G against stored n-grams for orders 2 and 3, each with a JSON spec)
- `results_smoke/` small end-to-end test run
- `card/` slide figure and its spec
- `reproducibility.md`
- `logs/`

## How to run

From this experiment's folder in a clone of the repository:

```
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r pyproject.toml
.venv/bin/python method.py --config configs/full.json
```

Smoke test (after data preparation):

```
.venv/bin/python method.py --config configs/smoke.json \
  --stages codecheck,grid,determinism,residual,analyze,figures
```

Figures are drawn by the chart renderer `chart_gen.py` at the path set in `method.py`; set the environment variable `CHART_GEN` to use another copy. Without a renderer only the JSON specs are written.

`finalize.sh` is specific to this run (it reads the resumption log and an external JSON validator). Use `method.py` instead. See `reproducibility.md` for the full reproduction steps.

Runtime on 2 vCPUs: grid units sum to about 21,500 single-core seconds (about 3 h wall time with 2 workers), plus data download and preparation.

## Restoring removed files

`.venv/`:

```
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r pyproject.toml
```

`scratch/` (per-unit arrays and temporary tokenizer models):

```
.venv/bin/python restore_grid.py
```

This rebuilds the arrays needed by `analyze.py` from `results/rows` and `data/`.

`__pycache__/`: recreated automatically by Python on the next run, for example:

```
.venv/bin/python method.py --config configs/full.json
```

The raw corpora live in the Hugging Face cache outside the repository. To fetch them again:

```
.venv/bin/python download.py 7
```

`data/` and `results/per_word/` are included and need no restoring.
