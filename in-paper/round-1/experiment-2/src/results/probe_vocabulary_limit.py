"""Does a larger vocabulary reach 200k stored order-3 n-grams on Gutenberg? (V=12000 rows: sanity check against units)."""
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "scratch" / "probe_audit"
TMP.mkdir(parents=True, exist_ok=True)
rows = []
for r in (0, 2):
    s = pd.read_parquet(ROOT / f"data/sets_gutenberg_r{r}.parquet")
    s = s[s.train_reduced > 0]
    words = [w + "$" for w in s.word]
    tsv = TMP / f"r{r}.tsv"
    tsv.write_text("".join(f"{w}\t{c}\n" for w, c in zip(words, s.train_reduced)), encoding="utf-8")
    for V in (12000, 24000, 32000):
        for tok in ("bpe", "unigram"):
            prefix = TMP / f"r{r}_{tok}_{V}"
            args = dict(input=str(tsv), input_format="tsv", model_prefix=str(prefix), model_type=tok, vocab_size=V + 1,
                        character_coverage=1.0, normalization_rule_name="identity", add_dummy_prefix=False,
                        split_by_unicode_script=False, bos_id=-1, eos_id=-1, pad_id=-1, unk_id=0,
                        num_threads=1, minloglevel=2)
            relaxed, note = False, ""
            try:
                spm.SentencePieceTrainer.train(**args)
            except Exception as e:
                relaxed, note = True, str(e).splitlines()[-1][:200]
                spm.SentencePieceTrainer.train(**args, hard_vocab_limit=False)
            m = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
            g = [set(), set(), set()]
            unk = 0
            for ids in m.encode(words, out_type=int, num_threads=1):
                unk += 0 in ids
                seq = [-1] + ids
                g[0].update(ids)
                g[1].update(zip(seq, seq[1:]))
                g[2].update(zip(seq, seq[1:], seq[2:]))
            rows.append(dict(corpus="gutenberg", replicate=r, tokenizer=tok, V=V, pieces_excl_unk=m.get_piece_size() - 1,
                             ngrams1=len(g[0]), ngrams2=len(g[1]), ngrams3=len(g[2]), total_1to3=sum(map(len, g)), words_with_unk=unk,
                             hard_vocab_limit_false=relaxed, train_types=len(words)))
            if V == 12000:
                z = np.load(ROOT / f"scratch/units/gutenberg_r{r}_token_V12000.npz", allow_pickle=True)
                rows[-1]["unit_S"] = " ".join(map(str, z[f"S_{tok}"][:3]))
            print(rows[-1], note, flush=True)
            pd.DataFrame(rows).to_csv(ROOT / "results/probe_vocabulary_limit.csv", index=False)
