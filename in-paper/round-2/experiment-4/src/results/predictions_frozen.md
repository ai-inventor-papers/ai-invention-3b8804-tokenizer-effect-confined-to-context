# Frozen predictions

Date: 2026-12-24. Written before any reserved test score. Never edited afterwards.

## Definitions

G = CE(BPE) - CE(unigram) in bits per word. Positive G means unigram is better.

Three end-of-word encodings of a word w:

- Optional: w + '$'
- Separate: w + '$' (with '$' declared as a user-defined symbol, so it stays an isolated piece)
- Fused: w with the last character uppercased (e.g. "cat" becomes "caT")

dG_separate = G_separate - G_optional. dG_fused = G_fused - G_optional. dG_nolone = G_nolone - G_optional. Each measures the change of G relative to the optional encoding.

Two extra conditions evaluated on the optional unigram vocabulary without retraining:

- Lone-marker ban (nolone): Viterbi segmentation with the piece consisting only of '$' forbidden. Words that return no path keep the SentencePiece segmentation.
- Greedy longest match: left-to-right, longest available piece first.

G_nolone = CE_BPE(optional) - CE_nolone.

## Fixed cells

Each cell is (n-gram order, stored n-grams target). Cross-entropy at the target is obtained by log-linear interpolation in stored n-grams between the two bracketing vocabulary sizes.

| Cell | Order | Stored n-grams |
|------|-------|----------------|
| 1    | 1     | 20,000         |
| 2    | 2     | 20,000         |
| 3    | 2     | 50,000         |
| 4    | 3     | 150,000        |
| 5    | 3     | 200,000        |

## Predictions

**P1 (optional encoding, gap sign depends on model size).** Order 2: G < 0 at 20,000 on WikiText and G <= 0 on Gutenberg. G > 0 at 50,000 on both corpora. Order 3 at 200,000: G < 0 on WikiText.

**P2 (separate marker widens the gap at small sizes, narrows it at large).** Order 2 at 20,000: dG_separate >= +0.15 and G_separate > 0 on both corpora. Order 3: dG_separate < 0 at 150,000 on both corpora and at 200,000 on WikiText.

**P3 (fused encoding shifts the gap at order 1 and 2).** Order 1 at 20,000: G_fused < 0 and dG_fused >= +0.15 on WikiText. Order 2 at 20,000: dG_fused > 0.

**P4 (lone-marker ban partly closes the fused-optional gap).** dG_nolone > 0 at orders 1 and 2 at 20,000 on both corpora, and |G_nolone - G_fused| < |G_optional - G_fused| there.

**P5 (longest match and the ban, order 2 at 50,000).** Greedy longest match has lower CE than both native unigram and BPE on both corpora. The ban obtains at least half of longest match's gain over native unigram, i.e. CE_unigram - CE_nolone >= 0.5 * (CE_unigram - CE_longest) with CE_unigram - CE_longest > 0.

## Decision rules and Holm families

**G verdict at a cell.** Equivalent if the 90% t interval of G falls inside +/-0.02 bits. Otherwise unigram better if the 95% interval lies wholly above 0, BPE better if it lies wholly below 0, else undecided. Under 3 replicates the verdict is incomplete.

**Encoding rule.** An encoding "changes the gap" if |mean dG| > 0.1 and the 95% interval of dG excludes 0 on both corpora at the same cell. It "matches optional" if the 90% interval of dG falls inside +/-0.1. Otherwise undecided. A reversal is opposite directional G verdicts under two encodings at one cell.

**Holm families.** One family per corpus: two-sided one-sample t tests on dG for two encodings (separate, fused) across attainable fixed cells. Each verdict states whether it survives Holm adjustment within its family.

## How each prediction is scored

The primary smoother is interpolated modified Kneser-Ney. Witten-Bell is a check. Verdicts that differ between the two smoothers are listed.

Each sign or threshold clause is evaluated on the mean over replicates at the named cell, with the 95% t interval reported beside it.

Absolute-value comparisons in P4 use the replicate means of G_nolone, G_fused, and G_optional.

In P5, "the ban obtains at least half of longest match's gain" means CE_unigram - CE_nolone >= 0.5 * (CE_unigram - CE_longest) with CE_unigram - CE_longest > 0.

A clause whose cell is unattainable for a needed condition is scored "not testable."

A prediction with several clauses is reported clause by clause.
