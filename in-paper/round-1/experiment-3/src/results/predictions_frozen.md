# Pre-registered predictions for the tokenizer-gap experiment

Filed 2026-12-23, before any test-set score was computed.

This CPU-only study asks how the choice of subword tokenizer (SentencePiece BPE versus SentencePiece unigram) changes the held-out cross-entropy of small character-level n-gram word models on English text. All gaps G = CE(BPE) - CE(unigram) are in bits per word token, so a positive gap means the unigram tokenizer predicts better. Cross-entropy values come from count-based n-gram word models at orders 1 through 3 with development-tuned modified Kneser-Ney smoothing and Witten-Bell as a robustness check, run on 5 disjoint replicates of WikiText-103 and Project Gutenberg. P2 was partly observed in an earlier pilot on different articles, so on that point the study is a replication on new text, not a blind test.

## Predictions

- **P1:** At order 2 and S = 50,000 the vocabulary term is >= 70% of G. Holds if the ratio of means is >= 0.70 under BOTH Viterbi and longest match, and the per-replicate Viterbi share is >= 0.70 in >= 4 of 5; judged per corpus. "Not testable" if |mean G\_2(50,000)| <= 0.02.
- **P2:** At the three primary budgets (-log2 C\_uni) - (-log2 C\_BPE) > 0, and within 0.02-0.04 bits at order 2; where the unigram tokenizer is nevertheless better, CE\_canonical widens its lead. (Partly seen in the pilot at V = 1000: C about 0.999 vs 0.980.)
- **Rival:** If G\_all has its 90% CI inside +-0.02 at all three primary budgets on both corpora (and order 2-3 equal-V cells agree), the gap is an artifact of scoring one segmentation per word.

## Primary quantities

G\_2(20,000), G\_2(50,000), G\_3(200,000).

## Inference procedure

Per corpus (never pooled): 5 replicate values -> mean, sd, t 95% CI (df 4), 90% CI, count with majority sign, one-sample t-test p. Holm correction over the 9 primary tests per corpus: {G\_2(20k), G\_2(50k), G\_3(200k)} x {vocabulary term, segmentation-rule term, G - G\_all}.

**Verdict rule (in this order):**

- 90% CI inside +-0.02 -> "equivalent."
- Else Holm p < 0.05 (non-primary: 95% CI excludes 0) -> direction by sign ("BPE better" / "unigram tokenizer better"; for terms, "favours BPE" / "favours unigram"; for G - G\_all, positive = "BPE gains more from marginal scoring", negative = "unigram tokenizer gains more").
- Else "undecided."
- If Witten-Bell flips the sign of a primary mean -> "undecided (smoothing-dependent)."

## Definitions

- **Vocabulary term:** CE(BPE vocabulary, rule R) - CE(unigram vocabulary, rule R), where R = Viterbi (primary) or longest match (check). The two vocabularies are crossed with three segmentation rules (native, Viterbi, longest match).
- **Segmentation-rule term:** G minus the vocabulary term.
- **G\_all:** The gap when each word is scored by summing over all its segmentations.
- **C (canonical probability mass):** Share of model probability on token strings the tokenizer itself would produce. CE\_canonical = CE + log2 C. The identity CE = CE\_canonical - log2 C is algebra, not a finding.
