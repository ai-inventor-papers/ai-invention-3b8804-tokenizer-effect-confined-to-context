# Subword tokenizers and unseen word frequency prediction

`demo/` — Self-contained demo (Colab-ready notebook or markdown). Run without setup.  
`src/` — Full source code, data, and outputs from the experiment execution.

**Type:** experiment  
**ID:** `art__i1s12n-0anw`

## Layman Summary

At one small model size, two ways of cutting words into pieces showed no clear difference in predicting how often unseen words appear, but at some larger sizes one way did better.

## Full Summary

This study tests whether the choice of subword tokenizer changes how well a small n-gram model predicts the relative frequency of English words never seen in training. Two tokenizers from SentencePiece were compared: Byte Pair Encoding (BPE) and the unigram language model tokenizer. Each was trained on text from which about 20% of distinct word types had been removed. A piece-level n-gram model predicts each word's frequency. The score is conditional cross-entropy in bits, compared at the same number of stored n-grams. Training data came from WikiText-103 and Project Gutenberg books, five separate samples of about 5 million words each.

G is defined as BPE score minus unigram score. I is defined as G on never-seen words minus G on matched seen words. The frozen prediction was that I is negative at order 2 with 50,000 stored n-grams in both collections. It held in all 5 samples of both, with bootstrap intervals excluding zero in every sample. At order 2 with 50,000 n-grams (mean over 5 samples), G on never-seen words was -0.006 bits on WikiText and +0.005 on Gutenberg. Neither gap is distinguishable from zero. G on matched seen words was +0.124 and +0.090, favoring unigram. I was -0.130 [-0.184, -0.076] (Holm p = .023) and -0.085 [-0.123, -0.047] (Holm p = .027). For scale, the score on never-seen words is about 13.0 bits (WikiText) and 12.45 bits (Gutenberg).

At order 3 with 200,000 n-grams on WikiText, I reverses to +0.096 and unigram is better on never-seen words by +0.072 bits (Holm p = .039). The best unigram model within 200,000 n-grams on Gutenberg is also better on never-seen words by 0.060 bits (Holm p = .019). The other best-within-budget contrasts are undecided, and order 2 with 20,000 n-grams gives I near zero (+0.004, -0.005). No contrast met the equivalence rule. When every word type is counted once instead of by token count, I at order 2 / 50,000 is +0.012 and +0.054, both not significant. Witten-Bell smoothing, development-plus-test target counts, document counts as target, and re-tuned discounts all give the same sign of I, though not all variants reach significance in either collection. On WikiText the document-count variant has Holm p = .052. On Gutenberg, Witten-Bell has p = .10 and the development-plus-test variant is not significant. Gutenberg order 3 / 200,000 is not evaluable because the stored n-gram count tops out near 168,000 at 32,000 pieces. Against the character baseline on never-seen words, both subword tokenizers are better within 20,000 n-grams (by 0.05 to 0.10 bits) and within 50,000 on WikiText (0.10 to 0.15 bits). No clear difference appears within 50,000 on Gutenberg or within 200,000 on WikiText. Within 200,000 on Gutenberg, the character model is better (by 0.155 bits over BPE, 0.095 over unigram). Post hoc, at equal vocabulary size (1,000 or 3,300 pieces, orders 3 to 5) unigram is better by 0.033 to 0.085 bits in both collections.

Of 31 checks, 27 passed and 4 failed. With type-weighted training, the words "the", "of", "and" are not all single pieces at vocabulary size 1,000. The check that seen words are predicted better than never-seen words fails for 35% of models at order 1. At orders 2 and above, it fails for about 95% of type-weighted models and 8% of token-weighted character models. It holds for all token-weighted subword models at orders 2 and above. Ten primary settings are missing, all Gutenberg order 3 / 200,000.

A separate script (results/audit_headline.py, sharing no pipeline code) reproduced all 9 main contrasts in both collections to within 1e-7 bits, with no verdict change. It also reproduced the component gaps, scores, character baseline, and four robustness variants to within 4e-7 bits. With a different seed, the bootstrap interval excludes zero for I at order 2 with 50,000 n-grams in 5 of 5 samples of both collections, and for G on words never seen in training at order 3 with 200,000 n-grams in 5 of 5 WikiText samples (not evaluable on Gutenberg). Placebo tests found that randomly swapping which word counts as never-seen yields p < 0.05 in only 4.8% and 4.2% of 500 draws, with no draw reaching the observed mean I. Randomly swapping tokenizer labels gives 3.6% to 6.2%. Not re-derived: the re-tuned-discount variant, pieces-per-word counts, morphology and suffix-boundary numbers, and the post hoc order-3 / 100,000 table.

Files: method.py, method_out.json and full_method_out.json, mini_ and preview_ copies, results/contrasts.csv, results/checks.csv, results/audit_headline.py, README.md, reproducibility.md, frozen_predictions_2026-12-23.json. The experiment ran in a Linux container with 2 CPUs, not the macOS machine named in the plan.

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
