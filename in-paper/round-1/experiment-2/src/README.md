# Do tokenizers differ on unseen words?

This study asks how the choice of subword tokenizer changes prediction of word frequencies for words the model has never seen. Two SentencePiece tokenizers (Byte Pair Encoding and unigram language model) are trained on English text with about 20% of word types removed. A small n-gram language model over the resulting subword pieces then predicts the relative frequencies of the withheld words. A character-level n-gram model serves as the baseline. All work runs on CPU with public text and no large language model calls.

## Design

**Corpora.** WikiText-103 (Salesforce/wikitext, raw training split) and Project Gutenberg (sedthh/gutenberg_english, four training files). Five replicates per corpus on disjoint documents, each with about 5 million training words, 0.5 million development words and 1 million test words. The two corpora are never pooled.

**Withholding.** About 20% of word types are withheld from tokenizer training, n-gram training and discount tuning. The 500 most frequent types are always kept. The set of withheld types is split into development-half types (used to fit the exponent) and test-half types (reported). Every withheld type is matched to a type that stayed in training, in the same log-base-2 frequency bin and with word length within one letter.

**Tokenizers.** BPE and unigram, both SentencePiece, at 13 vocabulary sizes V from 100 to 12,000.

**N-gram models.** Orders 1 through 5, modified Kneser-Ney smoothing with discounts tuned on development documents (primary), Witten-Bell smoothing (check), trained on token counts (primary) or with every word type counted once (type-weighted). Character baseline at orders 1 through 7. The full grid has 280 units.

**Score.** Conditional cross-entropy in bits over a set of words, with one exponent on the model's word probabilities fitted on the development-half words. Lower is better.

**Matched model size.** Models are compared at the same number of stored n-grams (20,000, 50,000 and 200,000) by interpolating in the logarithm of that count between neighbouring vocabulary sizes, with no extrapolation. "Best model within budget" selects vocabulary size and order on the development half.

**Contrasts.** G = cross-entropy(BPE) minus cross-entropy(unigram). A positive G means the unigram tokenizer predicts better. I = G on withheld types minus G on matched in-training types. A negative I means the unigram tokenizer's advantage is smaller on withheld words than on in-training words. In `results/contrasts.csv` a verdict of "BPE better" for a negative I means only that I is significantly negative, not that BPE predicts withheld words better than the unigram tokenizer does.

**Predictions.** Frozen in `frozen_predictions_2026-12-23.json` (SHA-256 `df727bca3c36e7f2056abb795bc912b84bc06c3a484cdcfb6f1959626ba2568e`) before any test score was computed. The primary directional prediction, tested two-sided, was that I is negative at order 2 with 50,000 stored n-grams in both corpora. The primary family has 9 contrasts per corpus, Holm-adjusted. The verdict rule labels a contrast "equivalent" if the 90% t-interval over 5 replicates lies within plus or minus 0.02 bits, names the better tokenizer if the Holm-adjusted p-value is below 0.05, and otherwise says "undecided".

## Primary results

Mean over 5 replicates, in bits, with 95% t-intervals.

| Contrast | WikiText-103 | Gutenberg |
|---|---|---|
| G, order 2, 20k n-grams | +0.003 [-0.019, +0.026] undecided | +0.008 [-0.024, +0.040] undecided |
| G, order 2, 50k | -0.006 [-0.028, +0.017] undecided | +0.005 [-0.020, +0.031] undecided |
| G, order 3, 200k | +0.072 [+0.035, +0.109] unigram better (Holm p .039) | not evaluable |
| G, best model within 20k | +0.047 [+0.002, +0.093] undecided (Holm p .27) | +0.014 [-0.016, +0.044] undecided |
| G, best model within 50k | -0.045 [-0.101, +0.011] undecided | +0.033 [+0.008, +0.059] undecided (Holm p .16) |
| G, best model within 200k | -0.010 [-0.051, +0.032] undecided | +0.060 [+0.036, +0.083] unigram better (Holm p .019) |
| I, order 2, 20k | +0.004 [-0.032, +0.040] undecided | -0.005 [-0.050, +0.040] undecided |
| I, order 2, 50k | -0.130 [-0.184, -0.076] negative (Holm p .023) | -0.085 [-0.123, -0.047] negative (Holm p .027) |
| I, order 3, 200k | +0.096 [+0.056, +0.136] positive (Holm p .023) | not evaluable |

## What the results show

The frozen prediction held. I at order 2 with 50,000 stored n-grams is negative in both corpora, in all 5 replicates of each. A paired-document bootstrap interval also excludes zero in all 5 replicates of both corpora.

That negative interaction comes from the in-training words, not from the withheld ones. At the same setting, the gap G on withheld types is about zero (WikiText -0.006 [-0.028, +0.016], Gutenberg +0.005 [-0.021, +0.031]), while on matched in-training types the unigram tokenizer is better by 0.124 [0.089, 0.158] bits on WikiText and 0.090 [0.056, 0.123] on Gutenberg. The band of types seen 100 or more times contributes -0.160 on WikiText and -0.127 on Gutenberg, more than the whole interaction (-0.130 and -0.085). Every other frequency band contributes a small positive amount (0.0025 to 0.018) that offsets part of it.

The negative I at order 2 with 50,000 n-grams keeps its sign under several changes in smoothing and target definition, though not all of these contrasts are significant. It has the same sign with Witten-Bell smoothing (WikiText -0.127, Holm p .027, and Gutenberg -0.070, Holm p .10), when target counts come from development-plus-test documents only (WikiText -0.072, Holm p .046, and Gutenberg -0.029, not significant), when the number of documents containing the word is used as the target (WikiText -0.101, Holm p .052, and Gutenberg -0.096, Holm p .008), and when discounts are re-tuned on withheld development words (WikiText -0.140 [-0.197, -0.084], Gutenberg -0.094 [-0.136, -0.052]). In the development-plus-test variant, words that never occur in those documents, and matched pairs containing such a word, are left out of the development and test sets. It is not there with type-weighted training (+0.012 and +0.054, neither significant). At order 3 with 200,000 n-grams on WikiText the sign reverses to +0.096. The sign of I therefore depends on n-gram order, model size and training weighting, and it is not a general property of the two tokenizers.

On withheld words the tokenizer gap is small. At order 2 (20,000 and 50,000 n-grams) the mean of G over the 5 replicates is within 0.01 bits of zero at both sizes in both corpora, with 95% intervals of half-width at most 0.032 bits. Single replicates differ by more, with their absolute G averaging 0.014 to 0.023 bits. The frozen rule still says "undecided", not "equivalent". The clearest unigram advantages appear at order 3 with 200,000 n-grams on WikiText (+0.072 bits, with Witten-Bell +0.049 bits, not significant) and for the best model within 200,000 n-grams on Gutenberg (+0.060 bits). For scale, cross-entropy on withheld types at order 2 with 50,000 n-grams is about 13.0 bits on WikiText and 12.45 bits on Gutenberg, and these models cover only about 20% of the range from a uniform guess to the entropy floor.

The character baseline (best model within budget, withheld types) is beaten by both subword models by 0.05 to 0.10 bits within 20,000 stored n-grams on both corpora, and by 0.10 to 0.15 bits within 50,000 on WikiText (no clear difference on Gutenberg). Within 200,000 stored n-grams there is no clear difference on WikiText, and on Gutenberg the character model is better (by 0.155 bits over BPE and 0.095 over the unigram tokenizer).

Type-weighted training raised cross-entropy on withheld words in most settings. Over the three fixed settings, three best-within-budget settings, both tokenizers and both corpora there are 22 evaluable cases, and the 95% interval of the increase lies above zero in 18. The four exceptions are WikiText order 3 at 200,000 n-grams for BPE (-0.014 [-0.042, +0.015], slightly better with type weighting) and unigram (+0.020, interval includes zero), WikiText best model within 50,000 for unigram (+0.037, includes zero), and Gutenberg best model within 20,000 for unigram (+0.006, includes zero). At order 2 with 50,000 n-grams it raised cross-entropy by about 0.15 bits for both tokenizers on WikiText and by 0.07 bits for BPE and 0.03 bits for the unigram tokenizer on Gutenberg. The study plan had expected the opposite from the literature.

## Post hoc exploratory analyses

These analyses were added after the primary results had been seen.

**Order 3 at 100,000 stored n-grams** (`results/exploratory_order3_100k.csv`), the order-3 size both corpora reach. G is -0.005 [-0.035, +0.026] on WikiText and +0.031 [+0.006, +0.057] on Gutenberg. I is +0.015 [-0.016, +0.046] on WikiText and +0.047 [+0.009, +0.084] on Gutenberg.

**Equal vocabulary size** (`results/exploratory_equal_vocabulary.csv`). The tokenizers are compared at the same vocabulary size V, which is common practice but does not equate model size (at V = 1,000 and order 3 the unigram model stores 0.4 to 3.0% fewer n-grams on WikiText and 5.6 to 8.3% fewer on Gutenberg). At order 2 there is no consistent gap up to V = 3,300, and of 20 intervals one excludes zero (WikiText at V = 100, +0.012 bits). At orders 3 through 5 with V = 1,000 or 3,300 the unigram tokenizer is better by about 0.03 to 0.09 bits in both corpora.

## Descriptive secondary analyses

These summaries are at order 2 with 50,000 stored n-grams. For each tokenizer the vocabulary size whose order-2 model is nearest 50,000 n-grams is used: WikiText BPE 1,000 and unigram 1,500, Gutenberg BPE 2,200 and unigram 3,300. No causal claims are made.

On average over replicates only 24% (WikiText) and 21% (Gutenberg) of withheld types are segmented identically (single replicates 20 to 27%). Pieces per withheld word (token-weighted) are similar for BPE and unigram (WikiText 3.24 vs 3.31, Gutenberg 2.71 vs 2.89), while for matched in-training words the unigram tokenizer uses fewer (WikiText 2.90 vs 3.16, Gutenberg 2.23 vs 2.35). This is consistent with the finding that the interaction is driven by in-training words.

Morphology labels come from MorphyNet. Withheld types whose base form stayed in training carry about 35 to 37% of withheld tokens. Their contribution to G is -0.020 [-0.033, -0.007] on WikiText and about zero (-0.001 [-0.011, +0.009]) on Gutenberg, so there is no consistent effect across corpora.

All paired values in this paragraph are WikiText first, Gutenberg second. For inflected or derived words whose base stayed in training, the unigram tokenizer puts a piece boundary at the suffix more often (69% and 66% of types) than BPE (43% and 28%). Where only BPE marks the boundary, BPE predicts those words better by 0.20 and 0.30 bits of log-probability on average. Where only the unigram tokenizer marks it, the unigram tokenizer is slightly better (0.06 and 0.07 bits).

## Checks

Thirty-one checks are recorded in `method_out.json` metadata and `results/checks.csv`. Twenty-seven pass, four fail.

(a) With type-weighted training the frequent words "the", "of" and "and" are not all single pieces at V = 1,000. The check passes for token weighting.

(b, c) "Matched in-training types are predicted better than withheld types" does not hold for every model. At orders 2 and above it holds for all token-weighted subword models, about 92% of token-weighted character models and about 5% of type-weighted models. At order 1 (no context) it holds for 65% of all models.

(d) Order 3 with 200,000 stored n-grams cannot be reached on Gutenberg (the count levels off below about 170,000 even at 32,000 pieces). `results/probe_vocabulary_limit.py` (output `results/probe_vocabulary_limit.csv`) trained both tokenizers on Gutenberg replicates 0 and 2 at 24,000 and 32,000 pieces. The largest count was 168,307, and unigram training at 32,000 stopped at about 29,000 to 30,000 pieces. Those two contrasts are not evaluable.

Passing checks worth noting. All 161 unit tests pass. An independent recomputation of G and I from the saved per-word probabilities agrees to about 1e-9. Training without withholding lowers cross-entropy on the withheld development words by 0.64 to 1.70 bits, confirming that the deletion takes effect. The bootstrap intervals are centred on the point estimates.

**Independent re-derivation.** `results/audit_headline.py` (outputs `results/audit_headline.json` and `.txt`) recomputes results from the saved per-word probabilities without using the pipeline's code. The primary contrasts differ from `results/contrasts.csv` by at most 1e-7 bits with no verdict change. The components, character baseline, Witten-Bell, document-count, type-weighted and development-plus-test variants also match within 4e-7 bits. The re-tuned-discount variant was not re-derived, nor were pieces-per-word counts, the morphology and suffix-boundary numbers or the order 3 / 100,000 table. A bootstrap with another seed excludes zero for I at order 2 / 50,000 in 5 of 5 replicates of both corpora. Two placebo controls with 500 draws each test the significance procedure. Randomly swapping within each matched pair which word counts as withheld, the t-test on I reaches p < 0.05 in 4.8% (WikiText) and 4.2% (Gutenberg) of draws, near the nominal 5%, and no draw reaches the observed mean. Randomly swapping the tokenizer label word by word, it reaches p < 0.05 in 3.6% to 6.2% of draws for three G contrasts.

## Deviations from the plan

1. Ran in a Linux x86_64 container (2 CPUs, 16 GB, no GPU), not the macOS guest the plan names.
2. Order 3 with 200,000 stored n-grams is not bracketed on Gutenberg. The plan's fallback (add vocabulary sizes) could not fix it. Those G and I are not evaluable, and the Holm family stays at 9.
3. Two post hoc exploratory tables were added after the primary results had been seen.
4. SentencePiece batch encoding was pinned to one thread after four grid units failed on thread creation. Segmentations are identical.
5. The gradient unit test uses an absolute floor of 1e-8 where the true gradient is zero.
6. The piece check for "the", "of" and "and" (whether each is a single piece ending a word) applies to token weighting. It fails for type weighting.
7. The expectation that matched in-training types are predicted much better than withheld types (planned as a smoke-run check) was evaluated on all grid models. It fails at order 1 and for most type-weighted models.
8. Morphology is labelled for withheld types only. Matched in-training types are labelled not_applicable.
9. The share of probability per back-off level is reported as the mean over a word's positions of the per-position share.
10. MorphyNet's `eng.inflectional.v1.tsv` has 4 columns (lemma, form, features, segmentation).

## Repository layout

| Path | Description |
|---|---|
| `method.py` | Runs all stages in order (`python method.py --list` shows them, `--from STAGE` resumes, `--test` runs a small setting) |
| `prep_data.py`, `make_sets.py`, `morph.py` | Data preparation, withholding and matching sets, morphology labels |
| `run_grid.py` | The 280 model-grid units (resumable) |
| `reference_cells.py` | Reference values on the full training split and the positive control for the deletion |
| `analyse.py` | Contrasts, intervals, bootstrap, per-type table, `method_out.json` export |
| `secondary.py`, `exploratory.py` | Secondary and post hoc analyses |
| `checks.py` | All checks |
| `figures.py` | Figures |
| `ngram.py`, `tokenizers.py`, `scoring.py`, `core.py` | Library code |
| `test_ngram.py`, `test_analysis.py` | Unit tests |
| `check_smoke.py` | Development-half smoke check |
| `frozen_predictions_2026-12-23.json` | Predictions and decision rule, frozen before test scores |
| `method_out.json` | 71 MB, schema `exp_gen_sol_out`, test-half types only, 200,364 examples (WikiText 121,219, Gutenberg 79,145). Each example has the word, its count, replicate, set (withheld or matched_in_training), morphology label, and six predict fields (log-base-2 probability under BPE and unigram at the three fixed-order settings). Metadata holds the primary contrast table, checks, deviations, settings, reference values, positive control, data summary and data hashes. `full_method_out.json` has the same content. `mini_method_out.json` and `preview_method_out.json` are small excerpts. |
| `results/` | `grid.parquet`, `contrasts.csv`, `bracketing.csv`, `bootstrap.csv`, `per_type_primary.parquet` (35 MB), `secondary*.csv`, `secondary.json`, `morph_summary.json`, `exploratory_*.csv`, `checks.csv`, `reference_cells.json`, `positive_control.json` |
| `results/audit_headline.py` | Independent re-derivation of headline results (outputs `results/audit_headline.json` and `.txt`) |
| `results/probe_vocabulary_limit.py` | Probes the n-gram count ceiling on Gutenberg (output `results/probe_vocabulary_limit.csv`) |
| `figures/` | Three figures (`.png`, `.pdf`), plotted numbers as `.csv`, chart specs in `figures/specs/`. Fig 1 shows cross-entropy on withheld types against stored n-grams for subword orders 2-3 and the character model. Fig 2 shows the primary contrasts with 95% intervals (the two not-evaluable Gutenberg rows are absent). Fig 3 shows G at fixed settings under Kneser-Ney, Witten-Bell and type-weighted training (not-evaluable rows absent). |
| `data/` | 67 MB. Per-document word counts, withholding and matching sets, document ids, hashes, summaries. |
| `logs/` | Run logs |
| `requirements.txt` | Pinned dependency versions |
| `pyproject.toml` | Pinned dependencies, same versions as `requirements.txt` |
| `reproducibility.md` | Step-by-step reproduction instructions |
| `card/` | One-panel summary figure `figure.png`, with the script that draws it, `figure.py` |
| `.aii/manifest.yaml` | Keep/delete decisions for heavy paths |

All files are under 100 MB and can stay in the published repository.

## How to run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python method.py
```

Network access is needed for Hugging Face datasets and MorphyNet from GitHub. The figure stage uses the chart generator of the aii-data-fig-gen skill and the schema check uses the validator of the aii-json skill. The published repository carries both under `tools/`. Without them the schema check is recorded as skipped and the figure stage cannot draw.

A small test run is available:

```bash
.venv/bin/python method.py --test
```

This runs WikiText replicates 0 and 1, seven vocabulary sizes and token weighting. It writes its grid units, results and figures under `scratch/test_units`, `scratch/test_results` and `scratch/test_figures`. Data stages run only if files in `data/` are missing. On 2 CPUs it took about 5 minutes with `data/` present and about 10 to 13 minutes without it. In a fresh environment installed from `pyproject.toml`, without `data/`, it rebuilt all data tables byte-identically and reproduced the full run's per-word probabilities exactly. Full step-by-step instructions are in `reproducibility.md`.

On 2 CPUs, data preparation takes about 5 minutes, the grid about 75 minutes, and analysis, secondary analyses, checks and figures about 10 minutes. Peak memory of the whole container was 7.8 GB in the first full run. `results/checks.csv` now records 10.3 GB, a container-wide figure that includes other jobs running at the same time.

Finished grid units are reused when their recorded settings match. They do not record a hash of `data/`, so remove `scratch/units` if the data stage has changed. A full re-run in two parts (`--to` stops after a stage, `--from` resumes) with the finished grid units reused produced byte-identical data tables, document ids and hashes; only the elapsed-time fields in `data_summary.json` differed, and `results/contrasts.csv` was numerically identical.

## Restoring removed files

Four paths are removed to save space.

- `.venv/`
  ```bash
  uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
  ```

- `scratch/`
  ```bash
  .venv/bin/python method.py --from morph
  ```
  This re-downloads MorphyNet, retrains the tokenizers and recomputes the grid units in `scratch/` (about 75 minutes). It also rewrites `results/`.

- `__pycache__/` is recreated automatically by running
  ```bash
  .venv/bin/python -m pytest test_ngram.py test_analysis.py
  ```

- `.pytest_cache/` is recreated automatically by running
  ```bash
  .venv/bin/python -m pytest test_ngram.py test_analysis.py
  ```
