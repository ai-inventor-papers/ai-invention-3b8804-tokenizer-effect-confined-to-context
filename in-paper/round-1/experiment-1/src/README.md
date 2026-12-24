# Does the tokenizer (BPE vs. unigram) change how well n-gram models predict English word frequencies?

A small, CPU-only study on public text.

## Short answer

Yes, but neither tokenizer wins across the board. The sign and size of the gap depend on how model size is fixed and on set-up choices.

SentencePiece BPE and SentencePiece unigram tokenizers each split words into subword pieces made of characters. An n-gram model over those pieces gives each isolated word a probability. The score is held-out cross-entropy in bits per word token (lower is better). The gap G = CE(BPE) minus CE(unigram), so positive means the unigram tokenizer is better. Model size is measured in stored n-grams, the count of distinct n-gram entries kept by the model. "Order 2 at 20k" means both tokenizers are compared at order-2 models matched at 20,000 stored n-grams. "Best within 20k" means each tokenizer's best model (any order up to 6, any vocabulary size) within 20,000 stored n-grams.

The share-of-gain column gives the absolute gap divided by the improvement of the better of the two tokenizer models over the plain character model (27-symbol, a-z plus the end-of-word marker '$'). It is shown as a range spanning two character-model references (largest order that fits the budget, and interpolated to the budget). All numbers shown use modified Kneser-Ney smoothing (the primary method). Witten-Bell gives the same verdicts.

| Corpus | Comparison | Gap, bits (95% CI) | Verdict | Gain share |
|---|---|---|---|---|
| WikiText | order 2 at 20k | -0.09 [-0.14, -0.03] | BPE better | 5-10% |
| WikiText | order 2 at 50k | +0.14 [+0.12, +0.17] | unigram better | 4-10% |
| WikiText | order 3 at 200k | -0.04 [-0.05, -0.03] | BPE better | 2-4% |
| WikiText | best within 20k | -0.64 [-0.69, -0.59] | BPE better | 15-18% |
| WikiText | best within 50k | -1.01 [-1.05, -0.97] | BPE better | 20-36% |
| WikiText | best within 200k | +0.03 [+0.02, +0.03] | unigram better | 1-2% |
| Gutenberg | order 2 at 20k | -0.02 [-0.10, +0.06] | undecided | 1-3% |
| Gutenberg | order 2 at 50k | +0.17 [+0.16, +0.19] | unigram better | 5-16% |
| Gutenberg | order 3 at 200k | -- | **incomplete** | -- |
| Gutenberg | best within 20k | -0.67 [-0.72, -0.62] | BPE better | 20-30% |
| Gutenberg | best within 50k | -0.45 [-0.48, -0.42] | BPE better | 12-30% |
| Gutenberg | best within 200k | -0.01 [-0.01, -0.00] | equivalent\* | 1-2% |

\*Significant sign favoring BPE. The Gutenberg order-3 at 200,000 row is **incomplete** because BPE order-3 models cannot reach 200,000 stored n-grams on this corpus (maximum about 188,000).

## Read this before quoting the answer

**(a) End-of-word marker handling.** When '$' is forced to be its own symbol, the BPE best-within-budget advantage at 20,000 and 50,000 stored n-grams disappears or reverses in three of four corpus-and-budget cases. The exception is WikiText at 20,000, where BPE keeps a large advantage (-0.53 bits, against -0.61 for the same single replicate with the marker fused). At 200,000 the WikiText best-within result also reverses (from +0.02 to -0.13 for that replicate, BPE better instead of unigram). The best models at those budgets are order-1 models with 16,000 or 32,000 pieces, close to word lists. The single-piece shares (93-96% BPE, 70-75% unigram) are averages over replicates at 32,000 pieces. The lone-'$' shares (unigram 18-22%, BPE 0.1-0.2%) are averages at 16,000 to 32,000 pieces. For that single replicate the fused-marker gaps are -0.61 (WikiText 20,000), -0.97 (WikiText 50,000), -0.67 (Gutenberg 20,000), and -0.44 (Gutenberg 50,000). With '$' separate the gaps become -0.53, +0.48, +0.06, and +0.20 in the same order. This variant was checked on one replicate per corpus, so there is no confidence interval. That the marker handling is the cause of the large gap is an inference from these observations, not an established fact.

**(b) Training size.** With 500,000 instead of 5 million training words, the order-2 gap at 20,000 stored n-grams flips from -0.09 to +0.25 on WikiText and from -0.02 to +0.23 on Gutenberg.

**(c) Compressed model bytes.** If the budget is measured as xz-compressed model bytes instead of stored n-grams, the best-within-budget gaps at 20,000 and 50,000 shrink. WikiText best-within-20,000 goes from -0.64 to -0.20 bits, best-within-50,000 from -1.01 to -0.64 bits. Gutenberg best-within-20,000 goes from -0.67 to -0.35 bits, best-within-50,000 from -0.45 to -0.18 bits [-0.50, +0.15] with the 95% interval including zero. At the byte budget that corresponds to 200,000 stored n-grams, the WikiText best-within gap is -0.001 bits [-0.007, +0.006] (no longer in the unigram tokenizer's favour) and the WikiText order-3 gap is -0.02 [-0.06, +0.01]. Both intervals include zero.

**(d) Lookup table baseline.** A plain lookup table of the most frequent training words (with Witten-Bell character-model back-off for every word not in the table) beats both tokenizers at 50,000 on both corpora and at 20,000 on Gutenberg. On WikiText at 20,000 BPE is slightly ahead of it. At 200,000, the table holds every training word and its total size (all training words plus the character trigram's n-grams) is 118,705 on WikiText and 79,240 on Gutenberg, so it cannot use the whole budget. It is within 0.07 bits of the best tokenizer model.

**(e) Unseen words.** For words never seen in training, no model ranks word frequencies well. Pearson r between model log probability and log test count (test types with count at least 5) is at most 0.14 over every BPE and unigram model (all vocabulary sizes, orders 1-6, both smoothing methods), and at most 0.10 among the best-within-budget models. For seen words r is 0.43-0.82 among the best-within-budget models and 0.22-0.85 over all models. Unseen words are on average 2.3% (WikiText) and 1.6% (Gutenberg) of test tokens (1.2% to 2.4% over replicates). The gaps come mainly from seen words. The exception is the near-zero Gutenberg best-within-200,000 gap (-0.007 bits), which comes mostly from unseen words (-0.005). In the Gutenberg best-within-50,000 gap, unseen words work against it (+0.08 against -0.53 from seen words).

**(f) Equal vocabulary vs. equal stored n-grams.** Comparing at equal vocabulary size (the usual convention) can give the opposite sign to comparing at equal stored n-grams. At order 2, BPE is better by 0.09-0.11 bits at V=1,000, but the unigram tokenizer is better by 0.14-0.17 bits at 50,000 stored n-grams.

**(g) Correlation disagrees at one headline point.** In the best-within-50,000 comparison, Pearson correlation with test counts on seen words is higher for the unigram tokenizer than for BPE on both corpora (by 0.06 WikiText, 0.12 Gutenberg), although cross-entropy favours BPE. On Gutenberg at order 2 and 50,000, the unseen-word correlations favour BPE by about 0.02 while cross-entropy favours unigram.

**(h) Paired document bootstrap vs. replicate verdict.** The paired document bootstrap, which holds the trained models fixed, gives [-0.024, -0.013] bits for the Gutenberg order-2 20,000 gap, excluding zero, although the replicate-based verdict is "undecided". Without the added midpoint vocabulary sizes that gap would be +0.02 instead of -0.02.

## Baselines

Cross-entropy in bits per word token, averaged over 5 replicates, modified Kneser-Ney smoothing. The character model is the highest-order n-gram model over 27 symbols (a-z plus the end-of-word marker '$') whose stored n-gram count fits the budget.

| Corpus | Budget | Char model | Char order | Best BPE | Best unigram | Lookup table |
|---|---|---|---|---|---|---|
| WikiText | 20,000 | 17.05 | 3 | 12.71 | 13.35 | 12.81 |
| WikiText | 50,000 | 17.05 | 3 | 12.09 | 13.10 | 11.76 |
| WikiText | 200,000 | 14.17 | 4 | 11.45 | 11.42 | 11.48 |
| Gutenberg | 20,000 | 14.52 | 3 | 11.25 | 11.92 | 11.13 |
| Gutenberg | 50,000 | 14.52 | 3 | 10.80 | 11.25 | 10.57 |
| Gutenberg | 200,000 | 10.99 | 5 | 10.42 | 10.42 | 10.48 |

The lookup table stores the most frequent training words and falls back to the character model (Witten-Bell smoothing) for every word not in the table. At the 200,000 budget, the table holds every training word and its total size (all training words plus the character trigram's n-grams) is 118,705 on WikiText and 79,240 on Gutenberg, so it cannot use the whole budget.

## What was done

**Data.** Two corpora, never pooled: WikiText-103 articles not used to form the predictions (29,443 in the source, 6,409 from an earlier pilot excluded; Salesforce/wikitext on Hugging Face, 83.7 million cleaned words) and Project Gutenberg book excerpts (sedthh/gutenberg_english, 3,944 eligible books, 3,250 used). Five disjoint replicates per corpus, each with 5 million training words, 500,000 dev words, and 1 million test words. Words are lowercase sequences of a-z, at most 30 letters. A 500,000-word training subset was also drawn for a training-size sensitivity check.

**Tokenizers.** SentencePiece BPE and SentencePiece unigram tokenizers, trained on each replicate's training words at vocabulary sizes from 60 to 32,000. Each word is split into subword pieces and scored in isolation by its canonical segmentation only.

**N-gram models and smoothing.** N-gram models of order 1 to 6 over the piece sequences, with modified Kneser-Ney smoothing (primary, discounts tuned on dev by L-BFGS-B with analytic gradient) and Witten-Bell smoothing (robustness check). A toy test suite validated the smoother against an independent dictionary implementation.

**Size measures.** The primary size measure is stored n-grams, the count of distinct n-gram entries (unigrams through the highest order) kept by the model. Three budgets: 20,000, 50,000, and 200,000. Cross-entropy at a given budget for the same-order comparisons is obtained by interpolating the cross-entropy curve across vocabulary sizes. The best-within-budget comparison takes, for each tokenizer, the trained model with the lowest dev cross-entropy among those within the budget, with no interpolation. A compressed-bytes alternative was also tested.

**Statistics.** The gap G = CE(BPE) minus CE(unigram) is computed per replicate and averaged. The intervals shown are 95% t intervals over the 5 replicate gaps. A paired document bootstrap with models held fixed is reported alongside in results/primary\_contrasts.csv. Verdict rule, in order: equivalent if the 90% t interval lies inside +/-0.02 bits, otherwise better if the Holm-corrected two-sided one-sample t-test (family of 6 per corpus) has p < 0.05, otherwise undecided. Fewer than 5 replicates is incomplete.

**Frozen predictions.** Six predictions were frozen (SHA-256 5bb29cb8...) before any test-set score was computed. See results/predictions_frozen.md.

## Predictions

**(i)** Predicted G\_2(50,000) > 0, about +0.08 to +0.14 bits. Result: right sign on both corpora, above the predicted range. WikiText +0.14 [+0.12, +0.17]. Gutenberg +0.17 [+0.16, +0.19].

**(ii)** Predicted G\_2(20,000) < 0, about -0.01 to -0.07 bits. Result: right sign. WikiText -0.09 [-0.14, -0.03], below the predicted range. Gutenberg -0.02 [-0.10, +0.06], in range but the interval includes zero.

**(iii)** Predicted G\_3(200,000) < 0, about -0.02 to -0.04 bits. Result: WikiText -0.04 [-0.05, -0.03], in range. Gutenberg untestable (incomplete contrast).

**(iv)** Predicted that at equal V=1,000 and order 2, BPE is better by 0.08 to 0.12 bits. Result: held on both corpora. WikiText -0.09 [-0.12, -0.06]. Gutenberg -0.11 [-0.12, -0.10].

**(v)** Predicted order 1, V=200-1,000, unigram better by 0.3 to 0.6 bits. Result: right sign everywhere. WikiText 0.35-0.62 bits, slightly above 0.6 at V=750 and V=1,000. Gutenberg 0.20-0.25 bits, below the predicted range.

**(vi)** Predicted that at V=100, the unigram tokenizer is better at orders 2-4. Result: **failed**. On WikiText, gaps are about zero (all intervals include zero). On Gutenberg, orders 2-3 had the opposite sign (BPE better, gaps -0.16 and -0.10 bits) and the order-4 interval includes zero.

## Checks and deviations

### Passed checks

Data counts and disjointness (wikitext\_article\_count, wikitext\_word\_count, wikitext\_rest\_size, gutenberg\_eligible\_books, replicate\_targets\_met, train500k\_exact, pairwise\_disjointness) all passed. Toy tests (7 tests in toy\_tests.json, covering Kneser-Ney and Witten-Bell against a reference implementation, probability sums, gradients, unsmoothed counts, stored-n-gram counts, and hand-computed raw counts) all passed. The unsmoothed\_max\_err was below 1e-9 bits across all 655 units. The tuning\_check confirmed L-BFGS-B matched Powell within 0.0001 bits. Determinism passed (two units recomputed identically). Pilot sanity was within 0.13 bits. Decomposition additivity was within 1e-9 bits. Predictions were frozen before the first test-set result (predictions\_frozen\_before\_units passed). The test-mode schema validation passed. The final full-mode method\_out.json (62 MB) validates against the exp\_gen\_sol\_out schema and is under the 100 MB limit (checks full\_output\_schema\_validation, full\_output\_size\_mb). The runtime projection of 177.6 minutes was under the 180-minute cut rule, so nothing was cut.

### Failed checks

**interpolation\_check.** Maximum interpolation error was 0.055 bits against a 0.01-bit limit. Midpoint vocabulary sizes were added for all replicates and both tokenizers on WikiText (V=269, 612, 866, 1225) and Gutenberg (V=406). The error was not re-measured afterwards. Adding them moved the order-2 20,000 gap by -0.025 bits (WikiText) and -0.035 bits (Gutenberg) and other fixed-order gaps by at most 0.009 bits. No verdict changed, but the size of the order-2 20,000 gaps is less certain than their intervals show.

**kn\_dev\_worse\_than\_wb.** Tuned Kneser-Ney gave higher dev cross-entropy than Witten-Bell in 285 of 3,815 cells (7.5%), against a 5% limit. All affected cells were at orders 1 and 2, by at most 0.006 bits. Witten-Bell gives the same verdicts on all contrasts (the only difference is that Gutenberg best-within-200,000 is "equivalent" under both smoothers, but only Kneser-Ney shows a significant sign).

**incomplete\_contrasts.** Gutenberg order-3 at 200,000 stored n-grams is unattainable because BPE order-3 models reach at most about 188,000 stored n-grams. No verdict is given for that row. Prediction (iii) is untested on Gutenberg. The Holm correction still uses a family of 6. For information only (not pre-specified): at 177,828 stored n-grams the gap is -0.015.

### Deviations

1. See interpolation\_check above.
2. See kn\_dev\_worse\_than\_wb above.
3. See incomplete\_contrasts above.
4. Six of 655 units (all Gutenberg unigram, with 16,000 pieces in the 500k-word study or 32,000 in the dollar-separate variant) could not reach the requested vocabulary size and used fewer pieces.
5. The plan assumed macOS but the run used a Linux x86\_64 container with 2 CPUs. HF\_HOME was not redirected into scratch/, so raw downloads sit in the shared Hugging Face cache outside this folder. Downloads were not pinned to a revision during the run, but the code now pins the revisions that were used (WIKITEXT\_REVISION and GUTENBERG\_REVISION in config.py).
6. Per-document count tables were stored for dev and test documents only, not for training documents.
7. Added after seeing results (exploratory, not pre-specified): segmentation statistics, the midpoint sensitivity table, the fixed-order share-of-gain table, per-tokenizer cross-entropies for the dollar-separate variant, and the Gutenberg 177,828 value.
8. Departures listed in the plan: L-BFGS-B with analytic gradient instead of Powell (checked on three cells, max difference 0.0001 bits), own numpy smoother instead of KenLM or SRILM (validated by toy tests), words scored in isolation by their canonical segmentation only, only 5 replicates, the document bootstrap holds trained models fixed, stored n-grams ignores vocabulary cost, Gutenberg is one slice of the catalogue with some non-prose books, English only, SentencePiece only, max\_sentencepiece\_length 16.

## Independent re-computation

The headline numbers were re-derived by two separate scripts, results/audit\_recompute.py and results/audit\_recompute\_extra.py, from the raw per-model and per-word files and the count tables, without the analysis code. They agree with the analysis (primary gaps, verdicts under both smoothing methods, baselines, gain shares, marker, training-size, compressed-size, unseen, segmentation, midpoint and interpolation figures). The corrections they led to concerned wording and ranges, not the tables. Not re-derived: data counts, toy tests, additivity of the decomposition, the tuning check, determinism and the pilot comparison.

Placebo: with the two tokenizers' per-word probabilities swapped at random (1,000 draws), the verdict rule declared a winner for at least one contrast in 3.0% of draws on WikiText and 1.7% on Gutenberg, so it does not find effects in shuffled input. Flipping the signs of the replicate gaps gives p<0.05 only for the observed pattern and its mirror image. The "equivalent" verdict does appear often on swapped input (always at 200,000), as a test for no difference should, so it says only that the two tokenizers' results are close.

## Figures

![Gap on WikiText](results/figures/fig1_gap_wikitext.png)

Panel (a) plots the gap (BPE minus unigram, bits per word) at matched stored n-grams for piece orders 2 and 3 on WikiText. Panel (b) plots the gap at equal vocabulary size for orders 1-3. The order-2 matched-size gap changes sign between about 24,000 and 32,000 stored n-grams, and order-1 equal-V gaps are large and positive (unigram better) at small vocabularies but turn negative above about 5,000.

![Gap on Gutenberg](results/figures/fig1_gap_gutenberg.png)

Same layout as the WikiText gap figure but for Gutenberg. On Gutenberg the order-2 matched-size gap crosses zero several times (near 5,000, 8,000, 21,000 and 105,000 stored n-grams), whereas on WikiText it crosses once. Order-1 equal-vocabulary gaps are smaller than on WikiText below about 3,000 pieces and cross zero earlier, near 3,000.

![Primary contrasts forest plot](results/figures/fig2_primary_forest.png)

Forest plot of the 12 primary contrasts with 95% confidence intervals, using modified Kneser-Ney smoothing. Panel (a) is WikiText and panel (b) is Gutenberg, where the order-3 at 200,000 row is absent because BPE cannot reach that size.

![Budgets on WikiText](results/figures/fig3_budgets_wikitext.png)

Cross-entropy at each budget for four models on WikiText: character model (largest fitting order), best BPE, best unigram, and lookup table. The lookup table beats both tokenizers at 50,000. At 20,000 BPE is slightly ahead of it. At 200,000 all three are within 0.06 bits and the lookup table is marginally the worst.

![Budgets on Gutenberg](results/figures/fig3_budgets_gutenberg.png)

Same layout as the WikiText budgets figure but for Gutenberg. The lookup table is the best or close to the best at all three budgets.

![Curves on WikiText](results/figures/fig4_curves_wikitext.png)

Cross-entropy against stored n-grams for BPE, unigram, and character models on WikiText, at piece orders 2 (panel a) and 3 (panel b). Both tokenizers fall well below the character model, with small differences between BPE and unigram at matched size.

![Curves on Gutenberg](results/figures/fig4_curves_gutenberg.png)

Same layout as the WikiText curves figure but for Gutenberg. BPE and unigram curves stay close together and both run below the character model.

## Layout

```
method.py                 Entry point (method.py all --mode full)
config.py                 Configuration constants and paths
prep_data.py              Data download, cleaning, and replicate splitting
tok.py                    SentencePiece tokenizer training and segmentation
ngram.py                  N-gram model fitting and smoothing
test_ngram.py             Toy tests for the n-gram smoother
run_units.py              Runs the queue of model units (one tokenizer, vocabulary size, corpus and replicate each)
analyze.py                Aggregates unit results into contrasts, checks, and figures
segmentation_stats.py     Segmentation statistics (run after model runs)
requirements.txt          Python dependencies
pyproject.toml            Pinned dependencies
reproducibility.md        Step-by-step reproduction instructions

method_out.json           Predictions for replicate-0 test words plus metadata
full_method_out.json      Full copy of method_out.json
mini_method_out.json      3-example version
preview_method_out.json   Truncated version

results/
  predictions_frozen.md   Frozen predictions (not edited after freezing)
  primary_contrasts.csv   Primary contrasts table
  cells.csv, matched_curve.csv, equal_V_gap.csv, compressed_contrasts.csv,
    decomposition.csv, training_size.csv, dsep.csv, correlations.csv,
    unseen.csv, segmentation_stats.csv, predictions_check.csv,
    and others for interpolation, sensitivity, yardstick, and pilot checks
  checks.json             Check results
  toy_tests.json          Toy test results
  data_manifest.json      Data provenance and snapshot revisions
  reference_cells.json    Witten-Bell reference values for one WikiText replicate, for comparison with other runs
  units/                  One .npz per trained model
  per_word/               Per-word log-probability parquet files (one per replicate)
  audit_recompute.py      Independent re-computation of headline numbers
  audit_recompute_extra.py  Additional re-computation checks
  audit_recompute_output.txt  Output of audit_recompute.py
  audit_recompute_extra_output.txt  Output of audit_recompute_extra.py
  figures/                PNG, PDF and the JSON figure specs

card/                     One summary figure and the script that writes its chart spec
data/                     Word-count tables (one parquet per corpus, replicate, and split)
test_run/                 Small test-mode run (data/, results/, logs/, method_out.json)
logs/                     Run logs (not part of the published repository)
```

In method\_out.json the per-word predict\_\* values are log2 P(word) for replicate 0 under Kneser-Ney, and the output field is the test count. For the same-order fields (predict\_\*\_n2\_\* and \*\_n3\_\*), each value is a weighted mean of the log2 P from the two models whose sizes bracket the budget. Those values are not one model's normalised distribution.

These kept items stay on the run's volume rather than in the published repository: logs/, test_run/logs/, and the whole scratch/ folder (per-word probability files in scratch/perword/, tokenizer models, lookup tables, the build specification scratch/SPEC.md, one-off debugging scripts in scratch/dev/, and writing notes in scratch/brief/).

## How to run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

Small test run (into test\_run/, about 3 minutes):

```bash
.venv/bin/python method.py all --mode test
```

Full run (downloads about 1.65 GB from Hugging Face: Salesforce/wikitext and sedthh/gutenberg\_english; data prep about 3 minutes, model runs about 1 h 45 min on 2 CPU cores, analysis about 1 minute):

```bash
.venv/bin/python method.py all --mode full
```

Segmentation statistics (after the full model runs):

```bash
.venv/bin/python segmentation_stats.py
```

Single stages can be run with `method.py {prep,units,analyze} --mode {full,test}`.

Figures: analyze.py writes JSON figure specs only. It does not render PNG files unless the environment variable CHART\_GEN points to the chart renderer script (chart\_gen.py, not part of this repository). CHART\_PYTHON selects the interpreter for that script.

## Restoring removed files

The per-word files in scratch/perword/ are absent from the published repository, so in a fresh clone run `.venv/bin/python method.py units --mode full` before rerunning the analysis. Without usable model units analyze.py stops without writing anything.

| Path | What it was | How to restore |
|---|---|---|
| .venv/ | Python virtual environment | `uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt` |
| \_\_pycache\_\_/ | Python bytecode cache | Recreated automatically by Python on import |
| test\_run/scratch/ | Test-mode intermediate files | `.venv/bin/python method.py units --mode test` |
