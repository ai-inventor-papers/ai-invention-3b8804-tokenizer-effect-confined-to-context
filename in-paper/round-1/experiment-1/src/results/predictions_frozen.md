# Pre-registered predictions

Frozen at 2026-12-23 15:20:37 UTC, before any test-set score was computed. This file is not edited after that time.

## Study

SentencePiece BPE versus SentencePiece unigram tokenizer, each feeding isolated-word n-gram models that predict English word frequencies. The evaluation metric is held-out cross-entropy in bits per word token.

## Gap definition

G = CE(BPE) - CE(unigram). A positive G means the unigram tokenizer gives lower cross-entropy and is therefore better. G_n(B) is the gap at n-gram order n when both models are matched at B stored n-grams.

## Predictions

These predictions come from pilot articles excluded from this experiment and from coarse Witten-Bell smoothing.

(i) G_2(50,000) > 0, about +0.08 to +0.14 bits.

(ii) G_2(20,000) < 0, about -0.01 to -0.07 bits.

(iii) G_3(200,000) < 0, about -0.02 to -0.04 bits.

(iv) At equal vocabulary size V = 1000, order 2, BPE is better by 0.08 to 0.12 bits.

(v) Order 1, V = 200 to 1000, the unigram tokenizer is better by 0.3 to 0.6 bits.

(vi) Known counter-case from one pilot replicate: at V = 100 the unigram tokenizer was better at orders 2 through 4.

## Verdict rule

Applied per corpus and per contrast to the 5 replicate gaps, in this order of precedence.

1. **Equivalent.** The 90% t interval (t = 2.132, 4 degrees of freedom) lies inside [-0.02, +0.02] bits. The sign is also noted if the Holm-adjusted test is significant.
2. **Unigram tokenizer better** (mean > 0) or **BPE better** (mean < 0). The Holm-adjusted two-sided one-sample t-test has p < 0.05.
3. **Undecided.** Neither condition above is met.

A contrast with fewer than 5 replicates is marked **incomplete** and gets no verdict.

## Holm family

The 6 primary contrasts within one corpus are G_2(20,000), G_2(50,000), G_3(200,000), and the best-model-within-budget comparisons at 20,000, 50,000, and 200,000 stored n-grams.
