"""Word encodings, SentencePiece training and segmentation (plan section 4).

Symbol id = SentencePiece id - 1 (id 0 is <unk> and never part of a model).
"""
from __future__ import annotations

import os
import string
from dataclasses import dataclass, field

import sentencepiece as spm

ENCODINGS = ('optional', 'separate', 'fused')
KINDS = ('bpe', 'unigram')
LOWER = string.ascii_lowercase
UPPER = string.ascii_uppercase
_NEG = float('-inf')


def encode_word(w: str, encoding: str) -> str:
    """optional / separate: w + '$'; fused: the last letter upper-cased."""
    if encoding == 'fused':
        return w[:-1] + w[-1].upper()
    if encoding in ('optional', 'separate'):
        return w + '$'
    raise ValueError(f'unknown encoding {encoding!r}')


@dataclass
class Tok:
    """A trained tokenizer; `pieces[i]` and `scores[i]` belong to symbol id i."""

    sp: spm.SentencePieceProcessor
    encoding: str
    kind: str
    pieces: list[str]
    scores: list[float]
    flags: dict
    pid: dict[str, int] = field(init=False)
    maxlen: int = field(init=False)
    V_actual: int = field(init=False)
    lone_id: int | None = field(init=False)

    def __post_init__(self) -> None:
        self.pid = {p: i for i, p in enumerate(self.pieces)}
        self.maxlen = max(map(len, self.pieces))
        self.V_actual = len(self.pieces)
        self.lone_id = self.pid.get('$')


def _fit(rows: list[tuple[str, int]], kind: str, vocab_size: int, work_prefix: str,
         extra: dict, flags: dict) -> spm.SentencePieceProcessor:
    """Train one SentencePiece model from (text, count) rows; temporary files are removed."""
    tsv = work_prefix + '.tsv'
    try:
        with open(tsv, 'w', encoding='utf-8') as fh:
            fh.writelines(f'{s}\t{c}\n' for s, c in rows)
        args = dict(input=tsv, input_format='tsv', model_prefix=work_prefix, model_type=kind,
                    vocab_size=vocab_size, character_coverage=1.0, normalization_rule_name='identity',
                    add_dummy_prefix=False, split_by_unicode_script=False, bos_id=-1, eos_id=-1,
                    pad_id=-1, unk_id=0, num_threads=1, minloglevel=2, **extra)
        try:
            spm.SentencePieceTrainer.train(**args)
        except RuntimeError as exc:
            if 'Vocabulary size too high' not in str(exc):
                raise
            flags['hard_vocab_limit_false'] = True
            spm.SentencePieceTrainer.train(**args, hard_vocab_limit=False)
        return spm.SentencePieceProcessor(model_file=work_prefix + '.model')
    finally:
        for suffix in ('.tsv', '.model', '.vocab'):
            if os.path.exists(work_prefix + suffix):
                os.remove(work_prefix + suffix)


def _vocab(sp: spm.SentencePieceProcessor) -> tuple[list[str], list[float]]:
    """Pieces and scores without <unk>."""
    ids = range(1, sp.get_piece_size())
    return [sp.id_to_piece(i) for i in ids], [sp.get_score(i) for i in ids]


def _separate_ok(tk: Tok, words: list[str]) -> bool:
    """True if native segmentation always ends in a lone '$' that occurs in no other piece."""
    lone = tk.lone_id
    if lone is None:
        return False
    bad = {i + 1 for i, p in enumerate(tk.pieces) if '$' in p and i != lone}
    for ids in tk.sp.encode([w + '$' for w in words], out_type=int, num_threads=1):
        if ids[-1] != lone + 1 or ids.count(lone + 1) != 1 or not bad.isdisjoint(ids):
            return False
    return True


def train(train_items: list[tuple[str, int]], encoding: str, kind: str, V: int, work_prefix: str) -> Tok:
    """Train a tokenizer with V pieces on (bare word, count) pairs sorted by the bare word.

    `work_prefix` is a path prefix (unique per call) for temporary files.
    """
    if encoding not in ENCODINGS or kind not in KINDS:
        raise ValueError(f'bad encoding/kind: {encoding!r}, {kind!r}')
    assert all(a[0] < b[0] for a, b in zip(train_items, train_items[1:])), 'train_items must be sorted by word'
    flags = dict(required_chars_used=False, hard_vocab_limit_false=False, separate_fallback=False)
    rows = [(encode_word(w, encoding), c) for w, c in train_items]
    extra: dict = {}
    missing: list[str] = []
    if encoding == 'separate':
        extra['user_defined_symbols'] = '$'
    elif encoding == 'fused':
        present = set().union(*(s for s, _ in rows))
        missing = [ch for ch in LOWER + UPPER if ch not in present]
        if missing:
            extra['required_chars'] = LOWER + UPPER
            flags['required_chars_used'] = True
    # Characters with zero count are left out by the trainer even when listed in required_chars
    # (and it may reject the option): reserve their slots and append them (fallback_plan).
    size = V + 1 - len(missing)
    try:
        sp = _fit(rows, kind, size, work_prefix, extra, flags)
    except RuntimeError:
        if 'required_chars' not in extra:
            raise
        flags.update(required_chars_used=False, required_chars_rejected=True)
        sp = _fit(rows, kind, size, work_prefix, {}, flags)
    pieces, scores = _vocab(sp)
    have = set(pieces)
    new = [ch for ch in missing if ch not in have]
    if new:
        flags.update(appended_symbols=''.join(new), fused_fallback_words=0)
    tk = Tok(sp, encoding, kind, pieces + new, scores + [0.0] * len(new), flags)
    if encoding == 'separate' and not _separate_ok(tk, [w for w, _ in train_items]):
        flags['separate_fallback'] = True
        sp = _fit(list(train_items), kind, V, work_prefix, {}, flags)  # V - 1 pieces + '$'
        pieces, scores = _vocab(sp)
        assert not any('$' in p for p in pieces)
        tk = Tok(sp, encoding, kind, pieces + ['$'], scores + [0.0], flags)
    return tk


def segment(tk: Tok, words: list[str]) -> list[list[int]]:
    """Native SentencePiece segmentation of the encoded words as symbol ids, checked word by word."""
    encoded = [encode_word(w, tk.encoding) for w in words]
    fallback = tk.encoding == 'separate' and tk.flags['separate_fallback']
    raw = tk.sp.encode(list(words) if fallback else encoded, out_type=int, num_threads=1)
    pieces, lone = tk.pieces, tk.lone_id
    if tk.flags.get('appended_symbols'):
        n_fallback = 0
        for j, ids in enumerate(raw):
            if 0 in ids:
                head = tk.sp.encode(encoded[j][:-1], out_type=int)
                raw[j] = head + [tk.pid[encoded[j][-1]] + 1]
                n_fallback += 1
        tk.flags['fused_fallback_words'] = n_fallback  # words of the latest call
    has_dollar = ['$' in p for p in pieces]
    inner_upper = [p[:-1] != p[:-1].lower() for p in pieces]
    out: list[list[int]] = []
    for s, ids in zip(encoded, raw):
        seq = [i - 1 for i in ids]
        if fallback:
            seq.append(lone)
        assert seq and min(seq) >= 0, f'unknown piece in {s!r}'
        assert ''.join([pieces[i] for i in seq]) == s, f'pieces do not spell {s!r}'
        if tk.encoding == 'separate':
            assert seq[-1] == lone and not any(has_dollar[i] for i in seq[:-1]), f'marker not separate in {s!r}'
        elif tk.encoding == 'fused':
            assert not any(inner_upper[i] for i in seq), f'inner uppercase in a piece of {s!r}'
        out.append(seq)
    return out


def viterbi(s: str, pid: dict[str, int], score: list[float], maxlen: int,
            ban: int | None = None) -> list[int] | None:
    """Highest-scoring segmentation of s (ties: longer last piece); None if there is none."""
    m = len(s)
    best = [_NEG] * (m + 1)
    best[0] = 0.0
    bp: list = [None] * (m + 1)
    for a in range(m):
        if best[a] == _NEG:
            continue
        for e in range(a + 1, min(m, a + maxlen) + 1):
            p = pid.get(s[a:e])
            if p is None or p == ban:
                continue
            v = best[a] + score[p]
            if v > best[e]:  # ascending a + strict > : ties go to the longer last piece
                best[e] = v
                bp[e] = (a, p)
    if bp[m] is None:
        return None
    return _backtrack(bp, m)


def _backtrack(bp: list, e: int) -> list[int]:
    out = []
    while e:
        e, p = bp[e]
        out.append(p)
    out.reverse()
    return out


def longest(s: str, pid: dict[str, int], maxlen: int) -> list[int] | None:
    """Greedy left-to-right longest match; None if some position matches no piece."""
    out: list[int] = []
    i, n = 0, len(s)
    while i < n:
        for e in range(min(n, i + maxlen), i, -1):
            p = pid.get(s[i:e])
            if p is not None:
                out.append(p)
                i = e
                break
        else:
            return None
    return out


def _viterbi_both(s: str, pid: dict[str, int], score: list[float], maxlen: int,
                  lone: int | None) -> tuple[list[int] | None, list[int] | None]:
    """(viterbi(s), viterbi(s, ban=lone)) in one DP pass.

    Requires that '$' occurs only as the last character of s: the piece '$' is then
    a single candidate, the last one considered at the final position.
    """
    m = len(s)
    best = [_NEG] * (m + 1)
    best[0] = 0.0
    bp: list = [None] * (m + 1)
    get = pid.get
    for a in range(m):
        base = best[a]
        if base == _NEG:
            continue
        for e in range(a + 1, (m if m - a <= maxlen else a + maxlen) + 1):
            p = get(s[a:e])
            if p is None or p == lone:
                continue
            v = base + score[p]
            if v > best[e]:
                best[e] = v
                bp[e] = (a, p)
    banned = None if bp[m] is None else _backtrack(bp, m)
    if lone is not None and s[-1] == '$' and best[m - 1] + score[lone] > best[m]:
        return _backtrack(bp, m - 1) + [lone], banned
    return banned, banned


def unigram_variants(tk: Tok, words: list[str], native_seqs: list[list[int]]
                     ) -> tuple[list[list[int]], list[list[int]], dict]:
    """Lone-marker-ban and greedy-longest-match segmentations on the same vocabulary.

    Returns (nolone_seqs, longest_seqs, info). Words with no segmentation under the ban
    keep the native one.
    """
    assert len(words) == len(native_seqs) and words
    pid, score, maxlen, lone = tk.pid, tk.scores, tk.maxlen, tk.lone_id
    nolone: list[list[int]] = []
    greedy: list[list[int]] = []
    agree = none = 0
    for w, native in zip(words, native_seqs):
        s = encode_word(w, tk.encoding)
        free, banned = _viterbi_both(s, pid, score, maxlen, lone)
        agree += free == native
        if banned is None:
            none += 1
            banned = native
        nolone.append(banned)
        g = longest(s, pid, maxlen)
        assert g is not None, f'longest match fails on {s!r}'
        greedy.append(g)
    info = dict(viterbi_agreement=agree / len(words), ban_none_share=none / len(words))
    return nolone, greedy, info


_CHAR27 = {c: i for i, c in enumerate(LOWER + '$')}
_CHAR52 = {c: i for i, c in enumerate(LOWER + UPPER)}


def char_seqs(words: list[str], encoding: str) -> tuple[list[list[int]], int]:
    """Character symbol sequences: char27 = a-z + '$' on w+'$'; char52 = a-z A-Z, fused marker."""
    if encoding == 'char27':
        return [[_CHAR27[c] for c in w + '$'] for w in words], 27
    if encoding == 'char52':
        return [[_CHAR52[c] for c in encode_word(w, 'fused')] for w in words], 52
    raise ValueError(f'unknown character encoding {encoding!r}')
