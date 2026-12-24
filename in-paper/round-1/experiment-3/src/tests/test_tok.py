"""Tests of src/tok.py on a synthetic corpus. Run: .venv/bin/python tests/test_tok.py"""

import pickle
import sys
from pathlib import Path

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tok  # noqa: E402
from symbols import SYMBOLS  # noqa: E402


def all_segs(s, index):
    if not s:
        yield []
        return
    for k in range(1, len(s) + 1):
        if s[:k] in index:
            for rest in all_segs(s[k:], index):
                yield [index[s[:k]]] + rest


def naive_longest(s, index):
    out = []
    while s:
        k = max(k for k in range(1, len(s) + 1) if s[:k] in index)
        out.append(index[s[:k]])
        s = s[k:]
    return out


def split(seg):
    ids, off = seg
    return [ids[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)]


def main():
    logger.remove()
    logger.add(sys.stdout, format="{message}")
    (ROOT / "logs").mkdir(exist_ok=True)
    logger.add(ROOT / "logs/test_tok.log", mode="w", format="{message}")
    out = ROOT / "scratch/test_tok"
    rng = np.random.default_rng(0)
    letters = list(SYMBOLS[:-1])
    p = np.array([0.1] * 8 + [0.002] * 18)
    p /= p.sum()
    words = sorted({"".join(rng.choice(letters, size=rng.integers(1, 10), p=p)) for _ in range(20000)}
                   | set(letters))
    counts = (rng.zipf(1.6, len(words)) % 1000) + 1
    strings = [w + "$" for w in words]

    for kind in ("bpe", "unigram"):
        v = tok.train_vocab(words, counts, kind, 300, str(out / kind))
        assert pickle.loads(pickle.dumps(v)).sp.get_piece_size() == v.V + 1
        index = {q: i for i, q in enumerate(v.pieces)}
        logp, hist = tok.fit_viterbi_probs(v, strings, counts)
        segs = {"native": split(tok.segment_native(v, strings)),
                "longest": split(tok.segment_longest(v, strings)),
                "viterbi": split(tok.segment_viterbi(v, strings, logp))}
        for name, seg in segs.items():
            assert all("".join(v.pieces[i] for i in q) == s for q, s in zip(seg, strings)), name
        logger.info(f"PASS {kind}: native/longest/viterbi concatenate to w$ on {len(strings)} words (V={v.V})")

        short = [i for i, s in enumerate(strings) if len(s) <= 8][:300]
        assert len(short) == 300
        for i in short:
            best = max(sum(logp[j] for j in q) for q in all_segs(strings[i], index))
            assert abs(sum(logp[j] for j in segs["viterbi"][i]) - best) < 1e-9, strings[i]
        logger.info(f"PASS {kind}: Viterbi score equals brute force on 300 words")
        assert all(naive_longest(s, index) == q for s, q in zip(strings, segs["longest"]))
        logger.info(f"PASS {kind}: longest match equals naive reference")
        gains = np.diff(hist) / np.abs(hist[:-1])
        assert len(hist) > 1 and gains.min() >= -1e-9, gains.min()
        logger.info(f"PASS {kind}: EM log-likelihood non-decreasing ({len(hist)} iterations, "
                    f"min relative gain {gains.min():.3g})")

        if kind == "bpe":
            A, A1 = tok.bpe_pair_matrix(v)
            p1 = np.exp(logp)
            res = tok.pair_test(v, A, A1, p1 / p1.sum(), n=20000)
            logger.info(f"PASS bpe: pair matrix and pair test ran: A1 true {int(A1.sum())}/{v.V}, "
                        f"A true {int(A.sum())}, {res}")


if __name__ == "__main__":
    main()
