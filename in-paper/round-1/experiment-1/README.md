# Comparing two ways to cut words into pieces

`demo/` — Self-contained demo (Colab-ready notebook or markdown). Run without setup.  
`src/` — Full source code, data, and outputs from the experiment execution.

**Type:** experiment  
**ID:** `art_3dSlOu08n6UU`

## Layman Summary

This study tests whether the method used to cut words into smaller pieces changes how well a simple statistical model predicts how often English words appear, comparing two methods from the SentencePiece software on Wikipedia and book text.

## Full Summary

This experiment tests whether SentencePiece BPE or unigram changes held-out cross-entropy of small n-gram models predicting isolated English word frequencies on WikiText-103 and Project Gutenberg. G = CE(BPE) minus CE(unigram) in bits per word at equal stored n-grams (budgets 20,000, 50,000, 200,000). All numbers use modified Kneser-Ney. Witten-Bell agrees on every verdict.

Same-order (order 2 at 20,000/50,000, order 3 at 200,000). WikiText: -0.087 [-0.142,-0.031] at 20,000 (BPE), +0.145 [+0.116,+0.174] at 50,000 (unigram), -0.037 [-0.047,-0.027] at 200,000 (BPE). Gutenberg: -0.018 [-0.099,+0.063] at 20,000 (undecided), +0.174 [+0.158,+0.191] at 50,000 (unigram). Order 3 at 200,000 incomplete on Gutenberg (BPE reaches about 188,000). Share of gain over character model: WikiText 5-10%, 4-10%, 2-4%. Gutenberg 1-3%, 5-16%.

Best-within-budget (each tokenizer's best, any order up to 6, any vocabulary). WikiText: -0.639 [-0.687,-0.590] at 20,000, -1.012 [-1.055,-0.970] at 50,000, +0.026 [+0.022,+0.031] at 200,000. Gutenberg: -0.669 [-0.720,-0.617] at 20,000, -0.451 [-0.480,-0.422] at 50,000, -0.007 [-0.009,-0.004] at 200,000 (equivalent, significant BPE sign). Best models at 20,000/50,000 are order-1, 16,000-32,000 pieces, close to word lists. Share of gain over character model: WikiText 15-18%, 20-36%, 1-2%. Gutenberg 20-30%, 12-30%, 1-2%. Matched-size gaps reach 0.20 bits (order 2) and about 1 bit (order 1) over 5,000-500,000 stored n-grams.

Frozen predictions. Order-2 gap positive at 50,000 (right sign, above predicted range on both) and negative at 20,000 (right sign, WikiText larger than predicted, Gutenberg interval includes zero). Order-3 at 200,000 held on WikiText, untestable on Gutenberg. Equal-vocabulary order-2 held. Order-1 right sign, partly outside range. Small-vocabulary (100) failed.

Caveats. (a) Marker. Forcing '$' as own symbol removes or reverses BPE's best-within lead at 20,000/50,000 in 3 of 4 corpus-budget cases. At 200,000 WikiText best-within also reverses (+0.02 to -0.13, one replicate). No CI. Single-piece: 93-96% BPE, 70-75% unigram at 32,000. Lone-'$': 18-22% unigram, 0.1-0.2% BPE at 16,000-32,000. Marker as cause of the gap is inference, not established. (b) Training size. 500,000 instead of 5 million words flips order-2 20,000 to unigram-better (+0.25 WikiText, +0.23 Gutenberg). (c) Compressed size. Under xz-byte budgets, best-within gaps shrink: WikiText 20,000 from -0.64 to -0.20, 50,000 from -1.01 to -0.64. Gutenberg 20,000 from -0.67 to -0.35, 50,000 from -0.45 to -0.18 (interval includes zero). At byte budget for 200,000 on WikiText: best-within -0.001 [-0.007,+0.006], order-3 -0.02 [-0.06,+0.01], both including zero. (d) Lookup table. A frequent-word list beats both tokenizers at 50,000 on both corpora and at 20,000 on Gutenberg. At 200,000 it holds every training word but cannot fill the budget, within 0.07 bits of best tokenizer. (e) Unseen words. No model ranks unseen frequencies well (r at most 0.14, best-within 0.10). Seen r 0.43-0.82. Unseen tokens: 2.3% WikiText, 1.6% Gutenberg. Gaps from seen words except Gutenberg best-within 200,000 (-0.007), mostly from unseen (-0.005). (f) Correlation. At best-within 50,000, Pearson r on seen words higher for unigram (by 0.06 WikiText, 0.12 Gutenberg) though cross-entropy favours BPE. (g) Bootstrap. Paired bootstrap [-0.024,-0.013] for Gutenberg order-2 20,000, excluding zero, though replicate verdict undecided.

Three checks failed. (1) interpolation_check: max error 0.055 bits (limit 0.01), midpoint vocabularies added, moving order-2 20,000 gaps up to 0.035 bits, so those less certain than intervals show. (2) kn_dev_worse_than_wb: Kneser-Ney higher than Witten-Bell in 7.5% of dev cells (limit 5%), orders 1-2, at most 0.006 bits, no verdict change. (3) incomplete_contrasts: Gutenberg order-3 200,000 unattainable.

Two audit scripts (results/audit_recompute*.py) re-derived headline numbers from raw files, confirming all primary and secondary results. Not re-derived: data counts, toy tests, decomposition additivity, tuning, determinism, pilot. Placebo: per-word probabilities swapped at random (1,000 draws), verdict rule declared a winner for at least one contrast in 3.0% (WikiText) and 1.7% (Gutenberg) of draws. The test does not find effects in shuffled input.

Main files: method.py, method_out.json (also full/mini/preview variants), results/primary_contrasts.csv, results/units/, results/per_word/, README.md, reproducibility.md, card/figure.png.

## Output Files

- `method.py`
- `full_method_out.json`
- `mini_method_out.json`
- `preview_method_out.json`
- `reproducibility.md`

## Demo Files

- **method.py** — Research methodology implementation

---
*Generated by AI Inventor Pipeline*
