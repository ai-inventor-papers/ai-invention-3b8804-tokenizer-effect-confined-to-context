"""SentencePiece (BPE / unigram) training on a weighted word list, segmentation, and the character baseline.

Every word is tokenised as `word + '$'` ('$' marks the end of the word). Piece ids used by the n-gram
models are SentencePiece ids minus one (id 0 is <unk> and never occurs in a segmentation).
"""
from __future__ import annotations

import string
import time
from pathlib import Path

import sentencepiece as spm

SYMBOLS = list(string.ascii_lowercase) + ["$"]
_SYMBOL_ID = {c: i for i, c in enumerate(SYMBOLS)}
CHECK_PIECES_V1000 = ("the$", "of$", "and$")

SP_OPTIONS = dict(
    input_format="tsv",
    character_coverage=1.0,
    normalization_rule_name="identity",
    add_dummy_prefix=False,
    split_by_unicode_script=False,
    bos_id=-1,
    eos_id=-1,
    pad_id=-1,
    unk_id=0,
    num_threads=1,
    minloglevel=2,
)


def _is_vocab_size_error(e: Exception) -> bool:
    msg = str(e).lower()
    return "vocabulary size" in msg or "vocab_size" in msg


def train_sp(words, counts, model_type: str, V: int, model_prefix) -> tuple[spm.SentencePieceProcessor, list[str], dict]:
    """Train on rows 'word$<TAB>count'. Returns (processor, pieces without <unk>, info)."""
    assert model_type in ("bpe", "unigram")
    prefix = Path(model_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    tsv = prefix.with_name(prefix.name + ".tsv")
    info: dict = {"hard_vocab_limit_false": False, "errors": []}
    t0 = time.time()
    with open(tsv, "w", encoding="utf-8") as f:
        f.writelines(f"{w}$\t{int(c)}\n" for w, c in zip(words, counts))
    kwargs = dict(SP_OPTIONS, input=str(tsv), model_prefix=str(prefix), model_type=model_type, vocab_size=V + 1)
    try:
        try:
            spm.SentencePieceTrainer.train(**kwargs)
        except RuntimeError as e:
            if not _is_vocab_size_error(e):
                raise
            info["hard_vocab_limit_false"] = True
            info["vocab_size_error"] = str(e)
            spm.SentencePieceTrainer.train(**kwargs, hard_vocab_limit=False)
    finally:
        tsv.unlink(missing_ok=True)
    sp = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
    pieces = [sp.id_to_piece(i) for i in range(1, sp.get_piece_size())]
    missing = [c for c in SYMBOLS if c not in set(pieces)]
    assert not missing, f"single symbols missing from the pieces: {missing}"
    info["n_pieces"] = len(pieces)
    if V == 1000:
        absent = [p for p in CHECK_PIECES_V1000 if p not in set(pieces)]
        if absent:
            info["errors"].append(f"{model_type} V=1000: expected pieces absent: {absent}")
    info["seconds"] = time.time() - t0
    return sp, pieces, info


def segment(sp: spm.SentencePieceProcessor, pieces: list[str], words: list[str], batch: int = 20000) -> list[list[int]]:
    """Piece ids (0..n_pieces-1) of every word; asserts no <unk> and that the pieces spell word + '$'."""
    out: list[list[int]] = []
    for i in range(0, len(words), batch):
        chunk = [w + "$" for w in words[i:i + batch]]
        # one thread: the default is one per host core (112 here), which exceeds the container's process limit
        for s, ids in zip(chunk, sp.encode(chunk, num_threads=1)):
            seq = [j - 1 for j in ids]
            assert seq and min(seq) >= 0, f"<unk> in the segmentation of {s!r}"
            assert "".join([pieces[j] for j in seq]) == s, f"pieces do not spell {s!r}"
            out.append(seq)
    return out


def segment_chars(words: list[str]) -> list[list[int]]:
    """Character baseline: ids of the letters followed by the id of '$' (V = 27)."""
    end = _SYMBOL_ID["$"]
    return [[_SYMBOL_ID[c] for c in w] + [end] for w in words]
