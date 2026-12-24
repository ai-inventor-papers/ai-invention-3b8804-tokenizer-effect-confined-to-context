# Prediction outcomes

Predictions were filed in `results/predictions_frozen.md` and hashed at 2026-12-23T15:18:57Z, before any test-set score was computed.

## P1: vocabulary term accounts for at least 70% of the gap at order 2, 50,000 stored n-grams

> **P1:** At order 2 and S = 50,000 the vocabulary term is >= 70% of G. Holds if the ratio of means is >= 0.70 under BOTH Viterbi and longest match, and the per-replicate Viterbi share is >= 0.70 in >= 4 of 5; judged per corpus. "Not testable" if |mean G\_2(50,000)| <= 0.02.

**WikiText-103: holds.** The mean gap is +0.163 bits (unigram better). The vocabulary term (Viterbi) is +0.357 bits, giving a ratio of 2.19. Under longest match the ratio is 2.47. All 5 replicates have a Viterbi ratio above 0.70.

**Gutenberg: holds.** The mean gap is +0.175 bits. The vocabulary term (Viterbi) is +0.265 bits, ratio 1.51. Under longest match the ratio is 1.53. All 5 replicates have a Viterbi ratio above 0.70.

**What this does and does not show.** The vocabulary term exceeds the frozen threshold on both corpora. The ratios are above 1 (not just above 0.70) because the segmentation-rule term has the opposite sign, -0.194 bits on WikiText and -0.090 bits on Gutenberg. The gap is therefore not simply a vocabulary effect: the segmentation-rule term partly cancels a larger vocabulary term. At the other two primary budgets (20,000 and WikiText 200,000) the segmentation-rule term is the larger of the two terms, and at equal vocabulary size the vocabulary term reverses sign. The decomposition depends on what is held fixed.

## P2: unigram loses more probability mass to non-canonical segmentations than BPE

> **P2:** At the three primary budgets (-log2 C\_uni) - (-log2 C\_BPE) > 0, and within 0.02-0.04 bits at order 2; where the unigram tokenizer is nevertheless better, CE\_canonical widens its lead. (Partly seen in the pilot at V = 1000: C about 0.999 vs 0.980.)

**WikiText-103: holds.** The mass difference is positive at all three reached budgets: 0.037 bits at order 2, 20,000 stored n-grams; 0.029 bits at order 2, 50,000; 0.003 bits at order 3, 200,000. The order-2 values fall within the predicted 0.02-0.04 range. At the one budget where unigram is better (order 2, 50,000), canonical cross-entropy widens the unigram lead from +0.163 to +0.192 bits.

**Gutenberg: fails.** The mass difference is positive at both reached budgets (0.023 bits at 20,000 and 0.013 bits at 50,000), but 0.013 bits at 50,000 falls below the predicted 0.02-0.04 range. The order-3, 200,000 cell was not reached on Gutenberg.

**What this does and does not show.** The unigram tokenizer consistently loses more probability mass to non-canonical segmentations than BPE, but the size of the effect on Gutenberg at 50,000 stored n-grams is smaller than predicted. The prediction holds on WikiText and fails on Gutenberg because the magnitude condition was not met, not because the direction was wrong.

## Rival explanation: the gap is an artifact of scoring one segmentation per word

> **Rival:** If G\_all has its 90% CI inside +-0.02 at all three primary budgets on both corpora (and order 2-3 equal-V cells agree), the gap is an artifact of scoring one segmentation per word.

**Not supported.** On WikiText, the 90% interval of the all-segmentations gap lies inside the equivalence margin at 0 of 3 primary cells. On Gutenberg, it lies inside at 0 of 2 reached primary cells. At equal vocabulary size, 2 of 16 WikiText cells and 3 of 18 Gutenberg cells fall inside the margin. Summing over all segmentations changes the gap by only 0.002 to 0.034 bits, so scoring a single segmentation does not explain the gap between the two tokenizers.
