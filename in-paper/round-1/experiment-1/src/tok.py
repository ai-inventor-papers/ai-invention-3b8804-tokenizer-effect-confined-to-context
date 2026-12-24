"""SentencePiece (BPE / unigram) and character tokenizers over isolated words ending in '$'.

train_tokenizer(words, counts, V, model_type, variant, workdir, tag) -> Tokenizer
char_tokenizer() -> Tokenizer (a..z, '$'; V = 27)
`python tok.py` runs the smoke test (tsv counts are frequencies; main and dsep variants).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import random
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm
from loguru import logger

WS = Path(__file__).resolve().parent
LETTERS = "abcdefghijklmnopqrstuvwxyz"


class Tokenizer:
    def __init__(self, pieces: list[str], sp: spm.SentencePieceProcessor | None, *,
                 variant: str = "main", hard_vocab_limit: bool = True, dsep_fallback: bool = False) -> None:
        self.pieces = pieces
        self.V_actual = len(pieces)
        self.variant = variant
        self.hard_vocab_limit = hard_vocab_limit
        self.dsep_fallback = dsep_fallback
        self._sp = sp

    def encode(self, words: list[str]) -> list[list[int]]:
        """Symbol ids (0..V_actual-1) of word+'$' for every word, with all assertions."""
        if self._sp is None:  # character model
            index = {p: j for j, p in enumerate(self.pieces)}
            return [[index[ch] for ch in w + "$"] for w in words]
        if self.dsep_fallback:  # tokenizer was trained on bare words; '$' is the last symbol
            end = self.V_actual - 1
            raw = self._sp.encode(list(words), out_type=int)
            seqs = [[i - 1 for i in ids] + [end] for ids in raw]
        else:
            raw = self._sp.encode([w + "$" for w in words], out_type=int)
            seqs = [[i - 1 for i in ids] for ids in raw]
        pieces = self.pieces
        for w, s in zip(words, seqs):
            assert s and min(s) >= 0, f"unk id while encoding {w!r}"
            assert "".join([pieces[j] for j in s]) == w + "$", f"pieces do not spell {w!r}"
            if self.variant == "dsep":
                assert pieces[s[-1]] == "$" and not any("$" in pieces[j] for j in s[:-1]), \
                    f"'$' is not a separate last piece for {w!r}"
        return seqs


def char_tokenizer() -> Tokenizer:
    return Tokenizer(list(LETTERS) + ["$"], None)


def _train(rows: list[tuple[str, int]], vocab_size: int, model_type: str, workdir: Path, tag: str,
           extra: dict) -> tuple[spm.SentencePieceProcessor, bool]:
    """Train on 'text<TAB>count' rows; returns the model and the hard_vocab_limit used."""
    workdir.mkdir(parents=True, exist_ok=True)
    tsv, prefix = workdir / f"{tag}.tsv", workdir / f"{tag}"
    model, vocab = workdir / f"{tag}.model", workdir / f"{tag}.vocab"
    tsv.write_text("".join(f"{t}\t{c}\n" for t, c in rows), encoding="utf-8")
    args = dict(input=str(tsv), input_format="tsv", model_prefix=str(prefix), model_type=model_type,
                vocab_size=vocab_size, character_coverage=1.0, normalization_rule_name="identity",
                add_dummy_prefix=False, split_by_unicode_script=False, bos_id=-1, eos_id=-1,
                pad_id=-1, unk_id=0, num_threads=1, minloglevel=2, **extra)
    hard = True
    try:
        try:
            spm.SentencePieceTrainer.train(**args)
        except RuntimeError as e:
            if "Vocabulary size too high" not in str(e):
                raise
            hard = False
            spm.SentencePieceTrainer.train(**args, hard_vocab_limit=False)
        sp = spm.SentencePieceProcessor(model_proto=model.read_bytes())
    finally:
        for f in (tsv, model, vocab):
            f.unlink(missing_ok=True)
    return sp, hard


def _pieces(sp: spm.SentencePieceProcessor) -> list[str]:
    return [sp.id_to_piece(i) for i in range(1, sp.get_piece_size())]  # id 0 is unk


def train_tokenizer(words: list[str], counts, V: int, model_type: str, variant: str,
                    workdir: Path, tag: str) -> Tokenizer:
    if model_type not in ("bpe", "unigram") or variant not in ("main", "dsep"):
        raise ValueError(f"unknown model_type/variant {model_type}/{variant}")
    # rows sorted by the bare word (order matters to SentencePiece)
    bare = sorted((w, int(c)) for w, c in zip(words, np.asarray(counts).tolist()) if c > 0)
    rows = [(w + "$", c) for w, c in bare]
    if variant == "main":
        sp, hard = _train(rows, V + 1, model_type, Path(workdir), tag, {})
        return Tokenizer(_pieces(sp), sp, hard_vocab_limit=hard)
    try:
        sp, hard = _train(rows, V + 1, model_type, Path(workdir), tag, {"user_defined_symbols": "$"})
        tok = Tokenizer(_pieces(sp), sp, variant="dsep", hard_vocab_limit=hard)
        tok.encode([w for w, _ in bare])  # asserts '$' stays separate
        return tok
    except (AssertionError, RuntimeError) as e:
        logger.warning(f"dsep fallback (bare words + '$' symbol) for {tag}: {str(e)[:300]}")
        sp, hard = _train(bare, V, model_type, Path(workdir), tag, {})
        return Tokenizer(_pieces(sp) + ["$"], sp, variant="dsep", hard_vocab_limit=hard,
                         dsep_fallback=True)


def verify_tsv_counts(workdir: Path) -> None:
    """With one merge available, BPE must take the pair from the row with the large count."""
    for heavy, light in (("ab", "cd"), ("cd", "ab")):
        rows = sorted([(heavy, 1000), (light, 1), (light + light, 1), (light + heavy[0], 1)])
        sp, _ = _train(rows, 6, "bpe", workdir, "verify_tsv", {})  # unk + a b c d + 1 merge
        merged = [p for p in _pieces(sp) if len(p) > 1]
        assert merged == [heavy], f"tsv counts not used as frequencies: {merged} != {[heavy]}"


@logger.catch(reraise=True)
def main() -> None:
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    (WS / "logs").mkdir(exist_ok=True)
    logger.add(WS / "logs" / "tok_smoke.log", level="INFO")
    work = WS / "scratch" / "spm"
    verify_tsv_counts(work)
    logger.info("tsv count column is used as frequency: ok")
    rng = random.Random(0)
    syll = [a + b for a in "bcdfglmnprst" for b in "aeiou"] + list(LETTERS)
    vocab: set[str] = set(LETTERS)
    while len(vocab) < 3000:
        vocab.add("".join(rng.choices(syll, k=rng.randint(1, 5))))
    words = sorted(vocab)
    counts = [max(1, int(3000 / (rng.random() * 3000 + 1))) for _ in words]
    for model_type in ("bpe", "unigram"):
        for variant in ("main", "dsep"):
            for V in (60, 500, 30000):
                t = train_tokenizer(words, counts, V, model_type, variant, work, f"smoke_{os.getpid()}")
                seqs = t.encode(words)
                assert t.V_actual <= V and len(t.pieces) == t.V_actual
                logger.info(f"{model_type} {variant} V={V}: V_actual={t.V_actual} hard={t.hard_vocab_limit} "
                            f"dsep_fallback={t.dsep_fallback} symbols/word={np.mean([len(s) for s in seqs]):.2f}")
    c = char_tokenizer()
    assert c.V_actual == 27 and c.encode(["az"]) == [[0, 25, 26]]


if __name__ == "__main__":
    main()
