# Does the choice of tokenizer change how well a small n-gram model predicts word frequencies?

Yes, measurably, but the gap is small and its direction depends on order, model size and what is held fixed. BPE and unigram tokenizers (SentencePiece) are compared through count-based n-gram word models on WikiText-103 and Project Gutenberg. At matched model size (number of stored n-grams) the unigram tokenizer is better by about 0.16-0.18 bits per word at order 2 and 50,000 stored n-grams, BPE is better by 0.03 bits at order 3 and 200,000 on WikiText, and the two are undecided at order 2 and 20,000 on both corpora. A decomposition that crosses vocabularies with a common segmentation rule shows that at order 2 the vocabulary term and the segmentation-rule term have opposite signs, so neither factor alone explains the gap there. Which of the two terms is larger changes with model size. The gap is small relative to the gain from subword modelling over a character baseline.

## Method

We train SentencePiece BPE and SentencePiece unigram tokenizers at eight vocabulary sizes (150 to 6000, plus 9000 on Gutenberg) on lowercased English text from WikiText-103 and Project Gutenberg. Gutenberg excerpts are 10,000 words from the middle of each book from the first four dataset shards, not a random sample of the library. Each corpus has five disjoint replicates of about 5M training, 0.5M development and 1M test words. Each word is split into subword pieces and scored by a count-based n-gram model (orders 1 to 3) over those pieces. The model uses modified Kneser-Ney smoothing with discounts tuned on held-out development words. Witten-Bell smoothing serves as a robustness check. A character n-gram baseline (orders 1 to 7, 26 letters plus end-of-word) provides scale.

The primary measure is held-out cross-entropy (CE) in bits per word token. Gap = CE(BPE) minus CE(unigram), so a positive gap means the unigram tokenizer predicts better. Primary comparisons are at matched numbers of stored n-grams (20,000, 50,000 and 200,000), obtained by interpolating on log model size. This compares the two tokenizers at equal model capacity rather than equal vocabulary size. A decomposition crosses each tokenizer's vocabulary with a common segmentation rule (Viterbi or greedy longest match) to separate the vocabulary term from the segmentation-rule term. An all-segmentations score sums over every segmentation of a word to test whether the gap is an artifact of scoring a single segmentation.

Gap intervals are t intervals over the five replicates. A contrast is "equivalent" when its 90% interval lies within plus or minus 0.02 bits. Otherwise, the 9 primary contrasts per corpus (the vocabulary term, the segmentation-rule term, and the difference between the one-segmentation gap and the all-segmentations gap, each at the three matched sizes) receive a direction only if the Holm-corrected p is below 0.05. All other contrasts, including the gap itself shown in the table, receive a direction if the 95% interval excludes 0. A contrast that meets neither criterion is "undecided".

## Main results (matched model size, 5 replicates, Kneser-Ney)

Gap = CE(BPE) - CE(unigram), in bits per word. Positive means unigram better.

| Corpus | Order, stored n-grams | BPE CE | Unigram CE | Gap [95% CI] | Verdict | Vocabulary term (Viterbi) | Segmentation-rule term | Gap, all-segmentations |
|---|---|---|---|---|---|---|---|---|
| WikiText-103 | 2, 20,000 | 15.378 | 15.442 | -0.065 [-0.140, +0.011] | undecided | +0.036 (undecided) | -0.101 (favours BPE) | -0.031 |
| WikiText-103 | 2, 50,000 | 13.630 | 13.467 | +0.163 [+0.136, +0.190] | unigram better | +0.357 (favours unigram) | -0.194 (favours BPE) | +0.190 |
| WikiText-103 | 3, 200,000 | 11.752 | 11.786 | -0.034 [-0.039, -0.029] | BPE better | -0.014 (favours BPE) | -0.020 (favours BPE) | -0.032 |
| Gutenberg | 2, 20,000 | 12.798 | 12.820 | -0.023 [-0.086, +0.040] | undecided | +0.080 (undecided) | -0.103 (favours BPE) | -0.004 |
| Gutenberg | 2, 50,000 | 11.376 | 11.200 | +0.175 [+0.156, +0.194] | unigram better | +0.265 (favours unigram) | -0.090 (favours BPE) | +0.186 |
| Gutenberg | 3, 200,000 | not reached: order-3 models saturate at 176,000-189,000 stored n-grams at vocabulary 9000 | | | | | |

In bits per character the order-2, 50,000 gap is about 0.028 (WikiText, mean word length 5.875 characters including end-of-word) and 0.033 (Gutenberg, 5.267 characters). For scale, doubling the number of stored n-grams at these points lowers cross-entropy by about 1.0-1.6 bits. The 0.17-bit gap is about 1.2-1.6% of the cross-entropy. Witten-Bell smoothing gives the same sign and nearly the same size for every primary mean gap.

An exploratory budget of 150,000 stored n-grams at order 3 (added after seeing Gutenberg could not reach 200,000, not used for any prediction) gives -0.013 bits on Gutenberg (equivalent) and -0.060 bits on WikiText (BPE better).

## Equal vocabulary size gives a different picture

At equal vocabulary size (not matched model size), BPE is better in most order-2 and order-3 cells: 11 of 16 WikiText cells favour BPE (1 unigram better, 3 undecided, 1 equivalent) and 15 of 18 Gutenberg cells favour BPE (3 equivalent). At order 1, unigram is better in most cells.

The vocabulary term reverses sign at equal vocabulary size. At order 2 and vocabulary 1200, it is -0.14 bits on WikiText and -0.15 bits on Gutenberg (favouring BPE), compared to positive values at matched model size. A likely reason is that at the same vocabulary size the unigram models store fewer distinct bigrams than BPE models (up to 16% fewer on Gutenberg, up to 10% fewer on WikiText), so matching on stored n-grams gives the unigram tokenizer a larger vocabulary. This is a reading of the measured sizes, not a separately tested mechanism. The attribution of the gap therefore depends on what is held fixed.

BPE's own merge-order segmentation yields fewer distinct n-grams than Viterbi on the same BPE vocabulary, which is consistent with the segmentation-rule term favouring BPE at matched model size. Under Viterbi, the term is almost entirely the BPE side: unigram Viterbi differs from unigram's own segmentation on only 0.1-4% of test tokens.

## Other findings

Summing over all segmentations lowers each tokenizer's cross-entropy by 0.002-0.036 bits and changes the gap between them by at most 0.034 bits, so the gaps at order 2/50,000 and order 3/200,000 remain.

Probability mass lost to non-canonical segmentations costs the unigram tokenizer more than BPE: the difference is 0.037 and 0.029 bits (WikiText order 2 at 20,000 and 50,000), 0.023 and 0.013 (Gutenberg), and 0.003 (WikiText order 3). Cross-entropy equals canonical cross-entropy minus log2 of canonical mass; only the term sizes are findings.

Subword models beat the character baseline by much more than the two tokenizers differ from each other. The character baseline on WikiText has 80,526 stored n-grams and 14.17 bits at order 4, and 257,553 stored n-grams and 12.33 bits at order 5. On Gutenberg: 52,445 and 12.23 bits at order 4, 159,221 and 10.99 bits at order 5. Compare the matched-size results above (WikiText 13.47-13.63 bits at 50,000 and 11.75-11.79 bits at 200,000).

## Frozen predictions

Predictions and the verdict rule were written to `results/predictions_frozen.md` and hashed at 2026-12-23T15:18:57Z, before any test-set score was computed. Full outcomes are in `results/prediction_outcomes.md` and `results/prediction_outcomes.json`.

**P1 (vocabulary term is at least 70% of the gap at order 2, 50,000):** Holds on both corpora by the frozen criterion. The vocabulary-to-gap ratio is 2.19 (WikiText) and 1.51 (Gutenberg), above 1 because the segmentation-rule term has the opposite sign. "Holds" does not mean the gap is simply a vocabulary effect, and the prediction does not hold at the other budgets or at equal vocabulary size.

**P2 (unigram loses more probability mass than BPE, 0.02-0.04 bits at order 2):** Holds on WikiText (0.037 and 0.029 bits at order 2; 0.003 at order 3, still positive). Fails on Gutenberg: the direction is correct but 0.013 bits at 50,000 is below the 0.02-0.04 range.

**Rival explanation (gap is an artifact of scoring one segmentation):** Not supported. The 90% interval of the all-segmentations gap lies inside the +/-0.02 margin at 0 of 3 WikiText primary cells and 0 of 2 reached Gutenberg primary cells.

## Checks

All checks pass except `primary_not_reached` (the Gutenberg order-3, 200,000 cell, 30 corpus-replicate-condition combinations). Passing checks include unit tests, the SentencePiece adjacent-pair test (0 failures, 0 disagreements at vocabulary 400 and 2000), exact versus sampled canonical mass (maximum 1.6 standard errors), pilot-value sanity checks, decomposition identities, and marginal-score discount sensitivity (0.0004 bits, limit 0.005).

812 of 1,600 Kneser-Ney fits ended with a discount on a bound; the development objective is very flat there (the gradient is verified against finite differences). This is not a failure.

An added robustness check (not planned) replaces linear-in-log-size interpolation with shape-preserving cubic (PCHIP) interpolation. Mean contrasts at the three primary sizes change by at most 0.016 bits, the largest being the longest-match vocabulary term. The gap and the Viterbi terms change by at most 0.014 bits, all within the 0.02 limit. Under PCHIP, two readings change. The WikiText order-2, 20,000 gap goes from undecided to BPE better, and the WikiText order-3, 200,000 Viterbi vocabulary term goes from favours BPE to equivalent.

## How firm are these results

`results/rederive.py` (output `results/rederive_output.txt`) recomputes the numbers from the raw result rows without using the analysis code. It runs its own Kneser-Ney implementation on 16 grid cells, with stored n-gram counts exact and per-document loss within 5e-7 bits. Of 167 claims checked, the first pass (results/rederive_output_first_pass.txt) found 4 rounding or range errors, which were corrected; the rerun (results/rederive_output.txt) matches all 167. Not re-derived: unit-test results, the SentencePiece pair test, exact-versus-sampled canonical mass and the discount sensitivity (read from their result files), the stored canonical masses, and the all-segmentations losses (used as given).

A placebo test randomly swapped BPE and unigram losses per document (2,000 permutations). A direction was declared for the gap in at most 3.6% of permutations, the vocabulary term in 0.45%, the segmentation-rule term in 0.1%, and any Holm-corrected test in 0.5%. The 95% interval excluded zero in 3.6-5.8% of permutations, close to the nominal 5%.

The paired document bootstrap (five replicates held fixed, removing replicate-to-replicate variation) excludes zero where the replicate t interval does not:

- WikiText order 2, 20,000: gap -0.065 [-0.071, -0.059], vocabulary term +0.036 [+0.030, +0.042], all-segmentations gap -0.031 [-0.036, -0.025]
- Gutenberg order 2, 20,000: gap -0.023 [-0.028, -0.017]
- WikiText order 3, 200,000: gap minus all-segmentations gap -0.0025 [-0.0035, -0.0014]

Longest match and Viterbi give different vocabulary-term verdicts at four cells (Viterbi first, then longest match):

- WikiText order 2, 20,000 (undecided vs favours unigram, +0.099)
- Gutenberg order 2, 20,000 (undecided vs favours unigram, +0.085)
- WikiText order 3, 200,000 (favours BPE vs equivalent, +0.0002)
- WikiText order 3, 150,000, exploratory (favours BPE vs equivalent)

The WikiText order-3, 200,000 Viterbi vocabulary verdict is marginal, with a 90% interval of [-0.0201, -0.0073]. At order 2 and 20,000 the sign of the gap differs between replicates (positive in 1 of 5 on WikiText, 2 of 5 on Gutenberg).

## Deviations from the plan

See `results/deviations.json` for the machine-readable list.

1. The order-3, 200,000 budget was not reached on Gutenberg. Adding vocabulary size 9000 was not enough (models saturate at 176,000-189,000 stored n-grams). The cell is reported as not reached. Gutenberg has 6 of the 9 primary tests; Holm correction still uses 9. Prediction 2 and the rival explanation were therefore judged on the reached budgets only.
2. An exploratory 150,000 budget was added after seeing the Gutenberg shortfall. It is labelled exploratory and used for no prediction.
3. Per-document word counts are stored as one Parquet file per corpus and replicate, not as a single file.
4. Per-test-document losses are stored inside the JSON-lines result rows, not as separate .npz files.
5. The Witten-Bell check is not available for the all-segmentations score (computed with Kneser-Ney only).
6. Tolerances the plan did not fix were chosen by us: sampler frequency test passes if |z| <= 4.5 (largest observed 3.01); tuned Kneser-Ney is considered not much worse than Witten-Bell if the development-set difference is at most 0.05 bits (observed at most 0.0006).
7. The discount-sensitivity check rescales one tokenizer's discounts at a time, not both simultaneously.

The PCHIP interpolation check is an addition, not a deviation.

## Figures

- **fig1_ce_vs_size.png** -- Held-out cross-entropy (mean over 5 replicates) against log10 of stored n-grams, orders 2 and 3, both corpora. Each panel shows BPE and unigram with their own segmentation rule and with Viterbi. The two unigram curves nearly coincide.
- **fig2_decomposition.png** -- Gap, vocabulary term, and segmentation-rule term at the primary budgets. Error bars show 95% confidence intervals over 5 replicates.
- **fig3_scoring.png** -- Gap under one-segmentation, canonical, and all-segmentations scoring at the primary budgets. Error bars show 95% confidence intervals over 5 replicates.

## Repository layout

```
method.py                  Run the whole study (python method.py; --dry-run prints commands;
                           --from STEP; steps: data, tests, grid, grid_v9000, sanity, analyze)
run_all.sh                 The four grid passes (resumable)
src/prepare_data.py        Download corpora and write data/
src/symbols.py             Symbol alphabet and piece trie
src/tok.py                 Vocabularies, segmentation (native / longest-match / Viterbi), pair test
src/ngram.py               Kneser-Ney and Witten-Bell n-gram models, sampler, marginal scoring
src/run_grid.py            Grid execution (passes A-D)
src/analyze.py             Analysis, figures, method_out.json
src/sanity_checks.py       Sanity checks
tests/                     Unit tests (tests/run_tests.py)
data/                      Per-document word counts, splits, document ids, hashes
results/                   Frozen predictions; grid.csv, matched_size.csv, decomposition.csv,
                           yardsticks.csv, interpolation_robustness.csv,
                           prediction_outcomes.json/.md, summary.json, checks_*.json,
                           reference_cells.json, pair_test.json, deviations.json,
                           rederive.py, rederive_output_first_pass.txt, rederive_output.txt,
                           raw/, vocabs/
figures/                   fig1_ce_vs_size, fig2_decomposition, fig3_scoring (PDF, PNG) and specs/
method_out.json            Per-test-document bits per word for each model, plus metadata
                           (checks, tables, predictions, deviations);
                           also full_/mini_/preview_ variants
card/                      Slide figure, its spec, and card/make_card_figure.py
logs/                      Run logs
requirements.txt
pyproject.toml
reproducibility.md
restore.sh
.aii/manifest.yaml
```

Run environment: Python 3.12, 2 CPUs, 16 GB RAM, no GPU. The grid took about 40 minutes plus 2 minutes for vocabulary 9000.

Figures are rendered by the chart generator of the aii-data-fig-gen skill, `/ai-inventor/.claude/skills/aii-data-fig-gen/scripts/chart_gen.py`. Without it the analysis still writes all tables and skips the figures. The data step downloads the two corpora from HuggingFace.

## How to run

```bash
bash restore.sh                        # restore .venv
.venv/bin/python method.py             # full run (data, tests, grid, analyze)
.venv/bin/python method.py --dry-run   # print commands without running
.venv/bin/python method.py --from grid # resume from a step
.venv/bin/python method.py --test      # small setting (replicate 0 of each corpus,
                                       # vocabulary sizes 150, 1200, 6000), writes only
                                       # under scratch/test_run/, about 4 minutes;
                                       # checks primary_not_reached and pchip_vs_linear
                                       # fail there because of the three-size grid
```

See `reproducibility.md` for the full step-by-step record.

## Restoring removed files

| Path | Command |
|---|---|
| `.venv/` | `bash restore.sh` |
| `scratch/` | `.venv/bin/python method.py --test` (rebuilds `scratch/test_run/`; other scratch files were working files that nothing needs) |
| `src/__pycache__/` | `.venv/bin/python tests/run_tests.py` |
| `tests/__pycache__/` | `.venv/bin/python tests/run_tests.py` |
