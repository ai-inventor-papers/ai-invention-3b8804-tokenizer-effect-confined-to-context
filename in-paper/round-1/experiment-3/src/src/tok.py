"""SentencePiece vocabularies and the segmentation rules (native, longest match, Viterbi).

A segmentation of n strings is (ids, offsets): flat int32 piece ids and int64 offsets of length n+1.
Our piece id is the SentencePiece id minus one (<unk> is dropped).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sentencepiece as spm
from loguru import logger
from numba import njit

from symbols import SYMBOLS, build_trie, encode_strings

CHUNK = 200_000


class Vocab:
    def __init__(self, kind: str, pieces: list[str], prefix: str):
        self.kind = kind
        self.pieces = pieces
        self.V = len(pieces)
        self.prefix = prefix
        self.end_mask = np.array([p.endswith("$") for p in pieces], dtype=np.bool_)
        self.trie_child, self.trie_piece = build_trie(pieces)
        self._sp = None

    @property
    def sp(self) -> spm.SentencePieceProcessor:
        if self._sp is None:
            self._sp = spm.SentencePieceProcessor(model_file=self.prefix + ".model")
        return self._sp

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_sp"] = None
        return state


def load_vocab(prefix: str, kind: str) -> Vocab:
    sp = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
    pieces = [sp.id_to_piece(i) for i in range(1, sp.get_piece_size())]
    return Vocab(kind, pieces, str(prefix))


def train_vocab(words_sorted: list[str], counts, kind: str, V: int, prefix: str,
                require_all_symbols: bool = True) -> Vocab:
    prefix = str(prefix)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    tsv = prefix + ".tsv"
    with open(tsv, "w") as f:
        f.writelines(f"{w}$\t{int(c)}\n" for w, c in zip(words_sorted, counts) if c > 0)
    args = dict(input=tsv, input_format="tsv", model_prefix=prefix, model_type=kind, vocab_size=V + 1,
                character_coverage=1.0, normalization_rule_name="identity", add_dummy_prefix=False,
                split_by_unicode_script=False, bos_id=-1, eos_id=-1, pad_id=-1, unk_id=0, num_threads=1,
                minloglevel=2)
    try:
        spm.SentencePieceTrainer.train(**args)
    except RuntimeError as e:
        logger.warning(f"{kind} V={V}: hard vocabulary limit failed ({e}); retrying with hard_vocab_limit=False")
        spm.SentencePieceTrainer.train(**args, hard_vocab_limit=False)
    vocab = load_vocab(prefix, kind)
    if vocab.V != V:
        logger.warning(f"{kind}: requested V={V}, actual V={vocab.V}")
    assert vocab.V <= V
    if require_all_symbols:
        missing = set(SYMBOLS) - set(vocab.pieces)
        assert not missing, f"symbols missing from pieces: {missing}"
    Path(tsv).unlink()
    Path(prefix + ".vocab").unlink(missing_ok=True)
    return vocab


def _pack(seqs: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    np.cumsum(np.fromiter((len(s) for s in seqs), np.int64, len(seqs)), out=offsets[1:])
    ids = np.fromiter((i for s in seqs for i in s), np.int32, int(offsets[-1]))
    return ids, offsets


def segment_native(vocab: Vocab, strings: list[str]) -> tuple[np.ndarray, np.ndarray]:
    seqs: list[list[int]] = []
    pieces = vocab.pieces
    for a in range(0, len(strings), CHUNK):
        chunk = strings[a:a + CHUNK]
        for s, e in zip(chunk, vocab.sp.encode(chunk)):
            ids = [i - 1 for i in e]
            assert min(ids, default=0) >= 0 and "".join([pieces[i] for i in ids]) == s, f"bad encoding of {s!r}"
            seqs.append(ids)
    return _pack(seqs)


@njit(cache=True)
def _longest(flat, off, child, piece):
    out = np.empty(flat.size, np.int32)
    ooff = np.zeros(off.size, np.int64)
    k = 0
    for w in range(off.size - 1):
        i = off[w]
        end = off[w + 1]
        while i < end:
            node, best, best_end = 0, -1, i
            for j in range(i, end):
                node = child[node, flat[j]]
                if node < 0:
                    break
                if piece[node] >= 0:
                    best, best_end = piece[node], j + 1
            if best < 0:
                raise ValueError("no piece matches")
            out[k] = best
            k += 1
            i = best_end
        ooff[w + 1] = k
    return out[:k].copy(), ooff


def segment_longest(vocab: Vocab, strings: list[str]) -> tuple[np.ndarray, np.ndarray]:
    flat, off = encode_strings(strings)
    return _longest(flat, off, vocab.trie_child, vocab.trie_piece)


@njit(cache=True)
def _viterbi(flat, off, child, piece, logp):
    out = np.empty(flat.size, np.int32)
    ooff = np.zeros(off.size, np.int64)
    k = 0
    for w in range(off.size - 1):
        a = off[w]
        m = off[w + 1] - a
        best = np.full(m + 1, -np.inf)
        bp = np.full(m + 1, -1)
        bs = np.zeros(m + 1, np.int64)
        best[0] = 0.0
        # ascending start + strict '>' : ties go to the longer last piece
        for s in range(m):
            if best[s] == -np.inf:
                continue
            node = 0
            for e in range(s, m):
                node = child[node, flat[a + e]]
                if node < 0:
                    break
                p = piece[node]
                if p >= 0:
                    score = best[s] + logp[p]
                    if score > best[e + 1]:
                        best[e + 1], bp[e + 1], bs[e + 1] = score, p, s
        if m > 0 and bp[m] < 0:
            raise ValueError("no segmentation")
        cnt = 0
        e = m
        while e > 0:
            cnt += 1
            e = bs[e]
        e = m
        for t in range(cnt - 1, -1, -1):
            out[k + t] = bp[e]
            e = bs[e]
        k += cnt
        ooff[w + 1] = k
    return out[:k].copy(), ooff


def segment_viterbi(vocab: Vocab, strings: list[str], logp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat, off = encode_strings(strings)
    return _viterbi(flat, off, vocab.trie_child, vocab.trie_piece, np.asarray(logp, np.float64))


@njit(cache=True)
def _logadd(x, y):
    if x == -np.inf:
        return y
    if y == -np.inf:
        return x
    if x < y:
        x, y = y, x
    return x + np.log1p(np.exp(y - x))


@njit(cache=True)
def _estep(flat, off, weights, child, piece, logp):
    exp_counts = np.zeros(logp.size)
    ll = 0.0
    for w in range(off.size - 1):
        a = off[w]
        m = off[w + 1] - a
        alpha = np.full(m + 1, -np.inf)
        beta = np.full(m + 1, -np.inf)
        alpha[0] = 0.0
        beta[m] = 0.0
        for s in range(m):
            node = 0
            for e in range(s, m):
                node = child[node, flat[a + e]]
                if node < 0:
                    break
                p = piece[node]
                if p >= 0:
                    alpha[e + 1] = _logadd(alpha[e + 1], alpha[s] + logp[p])
        z = alpha[m]
        if not np.isfinite(z):
            raise ValueError("no segmentation")
        for s in range(m - 1, -1, -1):
            node = 0
            for e in range(s, m):
                node = child[node, flat[a + e]]
                if node < 0:
                    break
                p = piece[node]
                if p >= 0:
                    beta[s] = _logadd(beta[s], logp[p] + beta[e + 1])
                    exp_counts[p] += weights[w] * np.exp(alpha[s] + logp[p] + beta[e + 1] - z)
        ll += weights[w] * z
    return exp_counts, ll


def fit_viterbi_probs(vocab: Vocab, words_strings: list[str], counts, max_iter: int = 30, tol: float = 1e-5):
    """EM for unigram piece probabilities over all segmentations of the training words."""
    flat, off = encode_strings(words_strings)
    weights = np.asarray(counts, np.float64)
    logp = np.full(vocab.V, -np.log(vocab.V))
    history: list[float] = []
    for _ in range(max_iter):
        c, ll = _estep(flat, off, weights, vocab.trie_child, vocab.trie_piece, logp)
        logp = np.log(np.maximum(c / c.sum(), 1e-12))
        history.append(float(ll))
        if len(history) > 1 and (history[-1] - history[-2]) / abs(history[-2]) < tol:
            break
    return logp, history


def bpe_pair_matrix(vocab: Vocab) -> tuple[np.ndarray, np.ndarray]:
    """A1[j]: piece j alone encodes to [j]. A[i,j]: piece_i+piece_j encodes to [i,j] (i not an end piece)."""
    V, pieces, sp = vocab.V, vocab.pieces, vocab.sp
    A1 = np.array([e == [j + 1] for j, e in enumerate(sp.encode(pieces))], dtype=np.bool_)
    A = np.zeros((V, V), dtype=np.bool_)
    rows = np.flatnonzero(~vocab.end_mask)
    per = max(1, CHUNK // V)
    for a in range(0, len(rows), per):
        block = rows[a:a + per]
        enc = iter(sp.encode([pieces[i] + q for i in block for q in pieces]))
        for i in block:
            want = int(i) + 1
            A[i] = [next(enc) == [want, j] for j in range(1, V + 1)]
    return A, A1


def pair_test(vocab: Vocab, A: np.ndarray, A1: np.ndarray, p1: np.ndarray, n: int = 100_000,
              seed: int = 0, max_len: int = 60) -> dict:
    """Check that pairwise validity of adjacent pieces is equivalent to canonicality of the whole sequence."""
    rng = np.random.default_rng(seed)
    pieces, end = vocab.pieces, vocab.end_mask.tolist()

    # (a) random walks through valid pairs
    first = np.flatnonzero(A1)
    succ = [np.flatnonzero(A[i]) for i in range(vocab.V)]
    seqs: list[list[int]] = []
    attempts = 0
    while len(seqs) < n and attempts < 50 * n:
        u = rng.random((n, max_len))
        for row in u:
            attempts += 1
            t = int(first[int(row[0] * len(first))])
            seq = [t]
            while not end[t] and len(seq) < max_len and len(succ[t]):
                t = int(succ[t][int(row[len(seq)] * len(succ[t]))])
                seq.append(t)
            if end[t]:
                seqs.append(seq)
                if len(seqs) == n:
                    break
    enc = vocab.sp.encode(["".join([pieces[i] for i in s]) for s in seqs])
    a_failures = sum(e != [i + 1 for i in s] for s, e in zip(seqs, enc))

    # (b) i.i.d. unigram draws
    cdf = np.cumsum(p1)
    cdf /= cdf[-1]
    draws: list[list[int]] = []
    for _ in range(n):
        seq = []
        while len(seq) < max_len:
            block = np.minimum(np.searchsorted(cdf, rng.random(8), side="right"), vocab.V - 1).tolist()
            for t in block[: max_len - len(seq)]:
                seq.append(t)
                if end[t]:
                    break
            if end[seq[-1]]:
                draws.append(seq)
                break
    enc = vocab.sp.encode(["".join([pieces[i] for i in s]) for s in draws])
    disagree = noncanon = 0
    for s, e in zip(draws, enc):
        by_string = e == [i + 1 for i in s]
        by_pairs = bool(A1[s[0]]) and all(A[x, y] for x, y in zip(s[:-1], s[1:]))
        disagree += by_string != by_pairs
        noncanon += not by_string
    return {"V": vocab.V, "a_n": len(seqs), "a_attempts": attempts, "a_failures": int(a_failures),
            "b_n": len(draws), "b_disagreements": int(disagree),
            "b_noncanonical_share": noncanon / max(1, len(draws))}
