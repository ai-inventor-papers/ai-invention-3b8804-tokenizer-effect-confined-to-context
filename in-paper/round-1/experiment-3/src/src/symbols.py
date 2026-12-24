"""Shared symbol alphabet and piece trie used by the segmentation rules and the n-gram models.

Words are lowercase a-z and are always terminated by '$' (end-of-word symbol).
"""

from __future__ import annotations

import numpy as np

SYMBOLS = "abcdefghijklmnopqrstuvwxyz$"
N_SYM = len(SYMBOLS)  # 27
SYM_ID = {c: i for i, c in enumerate(SYMBOLS)}
_LUT = np.full(128, -1, dtype=np.int32)
for _c, _i in SYM_ID.items():
    _LUT[ord(_c)] = _i


def encode_strings(strings: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Encode strings over SYMBOLS into (flat int32 symbol ids, int64 offsets of length len+1)."""
    lengths = np.fromiter((len(s) for s in strings), dtype=np.int64, count=len(strings))
    offsets = np.zeros(len(strings) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    buf = np.frombuffer("".join(strings).encode("ascii"), dtype=np.uint8)
    flat = _LUT[buf]
    assert flat.size == 0 or flat.min() >= 0, "string contains a character outside a-z and '$'"
    return flat, offsets


def build_trie(pieces: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Trie over the 27 symbols. child[node, sym] = node id or -1; piece[node] = piece id or -1; root = 0."""
    children: list[list[int]] = [[-1] * N_SYM]
    piece_of: list[int] = [-1]
    for pid, p in enumerate(pieces):
        node = 0
        for ch in p:
            s = SYM_ID[ch]
            if children[node][s] < 0:
                children[node][s] = len(children)
                children.append([-1] * N_SYM)
                piece_of.append(-1)
            node = children[node][s]
        assert piece_of[node] == -1, f"duplicate piece {p!r}"
        piece_of[node] = pid
    return np.array(children, dtype=np.int32), np.array(piece_of, dtype=np.int32)
