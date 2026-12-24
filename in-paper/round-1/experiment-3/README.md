# How word-splitting method affects text prediction

`demo/` — Self-contained demo (Colab-ready notebook or markdown). Run without setup.  
`src/` — Full source code, data, and outputs from the experiment execution.

**Type:** experiment  
**ID:** `art_Ur3aYadEQSTV`

## Layman Summary

Compares two standard methods for splitting English words into smaller pieces and measures how much the choice between them changes how well a simple model predicts unseen text.

## Full Summary

This artifact compares two word-piece segmentation methods from the SentencePiece library, byte pair encoding (BPE) and the unigram method, by their effect on next-piece prediction. A count-based n-gram model with Kneser-Ney smoothing predicts each word piece by piece, in isolation. The sign convention is gap = cross-entropy(BPE) - cross-entropy(unigram), so positive means unigram predicts better.

Training used about 5 million words per sample. Testing used about 1 million unseen words per sample, five replicate samples per corpus. Corpora: WikiText-103 (Wikipedia articles) and Project Gutenberg (books). Models are matched on the number of stored n-grams, not on vocabulary size. The 20,000 and 50,000 models condition on one previous piece, the 200,000 models on two.

At 50,000 stored n-grams the unigram method predicts better by 0.163 bits per word on WikiText (gap +0.163) and by 0.175 on books (gap +0.175). At 200,000 stored n-grams (WikiText only, as books top out near 189,000) BPE predicts better by 0.034 bits (gap -0.034). The gap at 50,000 is about 1.2 to 1.6% of cross-entropy. At 20,000 stored n-grams neither method wins clearly (gaps -0.065 WikiText, -0.023 books, 95% replicate intervals crossing zero).

At matched vocabulary size BPE wins most comparisons for one-piece and two-piece contexts (WikiText 11 of 16, books 15 of 18). At the same vocabulary size unigram models store up to 16% fewer distinct piece pairs, so at the same memory they carry more pieces. This difference is a likely reason for the reversal at 50,000 stored n-grams, where unigram wins despite BPE winning at matched vocabulary size, but it was not separately tested.

The 50,000 gap splits into a vocabulary term and a segmentation term. The vocabulary term favours unigram (+0.357 WikiText, +0.265 books, under a common segmentation rule) while BPE's segmentation rule favours BPE (-0.194, -0.090). Using all possible segmentations instead of only the best one changes the gap by at most 0.034 bits. Unigram loses more probability than BPE to piece sequences its own splitter never produces (WikiText 0.037 and 0.029 bits at 20,000 and 50,000, books 0.023 and 0.013). At 50,000 and 200,000 stored n-grams the piece models predict better than character models that store more (WikiText 13.63 BPE vs 14.17 at 80,526; 11.75 BPE vs 12.33 at 257,553 bits per word).

Predictions were written and hashed before any data were processed. (1) The vocabulary term accounts for at least 70% of the 50,000 gap. This held on both corpora, but the ratio exceeded 1 (2.19 and 1.51) because the segmentation term pulls the other way. (2) Unigram loses 0.02 to 0.04 bits more probability than BPE. This held on WikiText but failed on books (0.013). (3) A rival explanation, that the gap comes only from counting one segmentation per word, was not supported.

The 200,000 size was not reached on books even after adding a 9,000-piece list. An extra 150,000 size was added afterwards and is exploratory (books -0.013, WikiText -0.060). All checks passed except the one for the unreached book size.

Re-derivation. A separate script (results/rederive.py) recomputed published numbers from raw result rows with independent smoothing code on 16 grid cells. Of 167 claims checked, the first pass found 4 rounding or range errors (kept in results/rederive_output_first_pass.txt), which were corrected; the rerun matches all 167. Not re-derived: unit tests, the piece-pair test, exact-versus-sampled lost probability, discount sensitivity, stored lost-probability scores, and all-cuttings scores (used as given). In a placebo check with 2,000 random swaps of per-document scores between the two methods, a winner appeared in at most 3.6% of swaps.

Caveats. Replicate-interval and document-bootstrap verdicts disagree at 20,000 stored n-grams. Longest-match and Viterbi vocabulary-term verdicts differ at 20,000 on both corpora (longest match favours unigram) and at WikiText 200,000 (equivalent versus BPE-favoured). PCHIP interpolation turns WikiText 20,000 into BPE-better and the WikiText 200,000 Viterbi vocabulary term into equivalent. Words are scored in isolation. SentencePiece only. English only.

Files: README.md, reproducibility.md, method.py, method_out.json (per-document bits per word, checks, tables), results/decomposition.csv, results/matched_size.csv, results/grid.csv, results/prediction_outcomes.md, results/rederive.py, data/ (word counts and splits), figures/.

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
