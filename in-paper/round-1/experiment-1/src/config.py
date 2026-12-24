"""Shared configuration, paths, checks-file helpers and logging setup.

Importing this module pins the BLAS/OpenMP thread counts to 1 *before* any
numeric library gets imported.  Everything else in the project imports this
module first.

Public API (see the names below):
    WS                      absolute path of the workspace root
    CORPORA                 ("wikitext", "gutenberg")
    REPS                    (0, 1, 2, 3, 4)
    PREDICTIONS             frozen predictions file (shared by both modes, NEVER edit)
    get_config(mode)        -> Config (mode in {"full", "test"})
    CFG                     {"full": Config, "test": Config}
    paths(mode)             -> Paths (root, DATA, RES, UNITS, PERWORD, SPMDIR, LOGS)
    add_check(mode, name, value, limit, passed, note="")
                            atomic read-modify-write of RES/checks.json
    atomic_write_json / read_json / sha256_file / library_versions
    setup_logging(mode, name)   loguru: stdout + LOGS/<name>.log
    counts_path / docs_path / manifest_path / checks_path
"""
from __future__ import annotations

import os

# Must happen before numpy / scipy / pandas / pyarrow are imported anywhere.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("PYTHONHASHSEED", "0")

import fcntl
import hashlib
import json
import platform
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from loguru import logger

# ---------------------------------------------------------------------------
# Workspace-level constants
# ---------------------------------------------------------------------------
WS: Path = Path(__file__).resolve().parent
CORPORA: tuple[str, ...] = ("wikitext", "gutenberg")
REPS: tuple[int, ...] = (0, 1, 2, 3, 4)
MODES: tuple[str, ...] = ("full", "test")
PREDICTIONS: Path = WS / "results" / "predictions_frozen.md"
SPLITS: tuple[str, ...] = ("train", "train500k", "dev", "test")
CORPUS_FILES: dict[str, tuple[str, str]] = {
    "wikitext": ("wikitext-103-raw-v1/train-00000-of-00002.parquet",
                 "wikitext-103-raw-v1/train-00001-of-00002.parquet"),
}
WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"  # revision used for the results
WIKITEXT_FILES: tuple[str, ...] = CORPUS_FILES["wikitext"]
GUTENBERG_REPO = "sedthh/gutenberg_english"
GUTENBERG_REVISION = "28973b04f28fd7be4a6186a042bc26159d4366ca"  # revision used for the results
GUTENBERG_FILES: tuple[str, ...] = (
    "data/train-00000-of-00037-f5fce855b93d2d02.parquet",
    "data/train-00001-of-00037-9f227d74fc154ce9.parquet",
    "data/train-00002-of-00037-bea1b37be317e1da.parquet",
    "data/train-00003-of-00037-04e66b9f8137658b.parquet",
)
GUTENBERG_SPARE: str = "data/train-00004-of-00037-f6c07110175b63c4.parquet"

# Source-corpus facts asserted by prep_data.py (both modes).
WIKITEXT_ARTICLES = 29443
WIKITEXT_WORDS = 83681267
WIKITEXT_REST_SIZE = 23034
GUTENBERG_MIN_ELIGIBLE = 3250
GUTENBERG_MIN_BOOK_WORDS = 20000
GUTENBERG_DOC_WORDS = 10000
MAX_WORD_LEN = 30


# ---------------------------------------------------------------------------
# Per-mode configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    """Everything that differs between the full run and the smoke-test run."""

    MODE: str
    TRAIN_WORDS: int
    DEV_WORDS: int
    TEST_WORDS: int
    TRAIN500K_WORDS: int
    V_GRID: tuple[int, ...]
    V_BATCH1: tuple[int, ...]
    V_BATCH2: tuple[int, ...]
    TS_V: tuple[int, ...]
    PIECE_ORDERS: tuple[int, ...]
    CHAR_ORDERS: tuple[int, ...]
    BUDGETS: tuple[int, ...]
    FIXED: tuple[tuple[int, int], ...]  # ((n, B), ...) = ((2, B0), (2, B1), (3, B2))
    REF_V: int

    # lowercase aliases (same values)
    @property
    def mode(self) -> str:
        return self.MODE

    @property
    def train_words(self) -> int:
        return self.TRAIN_WORDS

    @property
    def dev_words(self) -> int:
        return self.DEV_WORDS

    @property
    def test_words(self) -> int:
        return self.TEST_WORDS

    @property
    def train500k_words(self) -> int:
        return self.TRAIN500K_WORDS

    @property
    def v_grid(self) -> tuple[int, ...]:
        return self.V_GRID

    @property
    def v_batch1(self) -> tuple[int, ...]:
        return self.V_BATCH1

    @property
    def v_batch2(self) -> tuple[int, ...]:
        return self.V_BATCH2

    @property
    def ts_v(self) -> tuple[int, ...]:
        return self.TS_V

    @property
    def piece_orders(self) -> tuple[int, ...]:
        return self.PIECE_ORDERS

    @property
    def char_orders(self) -> tuple[int, ...]:
        return self.CHAR_ORDERS

    @property
    def budgets(self) -> tuple[int, ...]:
        return self.BUDGETS

    @property
    def fixed(self) -> tuple[tuple[int, int], ...]:
        return self.FIXED

    @property
    def ref_v(self) -> int:
        return self.REF_V

    @property
    def fixed_names(self) -> tuple[str, ...]:
        return tuple(fixed_name(n, b) for n, b in self.FIXED)


def fixed_name(n: int, b: int) -> str:
    """Canonical contrast name, e.g. fixed_n2_B20000."""
    return f"fixed_n{n}_B{b}"


def best_name(b: int) -> str:
    """Canonical best-within-budget contrast name, e.g. best_B20000."""
    return f"best_B{b}"


CONFIGS: dict[str, Config] = {
    "full": Config(
        MODE="full",
        TRAIN_WORDS=5_000_000,
        DEV_WORDS=500_000,
        TEST_WORDS=1_000_000,
        TRAIN500K_WORDS=500_000,
        V_GRID=(60, 100, 150, 220, 330, 500, 750, 1000, 1500, 2200, 3300, 5000, 7500,
                11000, 16000, 24000, 32000),
        V_BATCH1=(500, 1000, 750, 330, 1500, 220, 2200),
        V_BATCH2=(3300, 150, 5000, 100, 7500, 60, 11000, 16000, 24000, 32000),
        TS_V=(60, 150, 330, 750, 1500, 3300, 7500, 16000),
        PIECE_ORDERS=(1, 2, 3, 4, 5, 6),
        CHAR_ORDERS=(1, 2, 3, 4, 5, 6, 7, 8),
        BUDGETS=(20000, 50000, 200000),
        FIXED=((2, 20000), (2, 50000), (3, 200000)),
        REF_V=1000,
    ),
    "test": Config(
        MODE="test",
        TRAIN_WORDS=100_000,
        DEV_WORDS=20_000,
        TEST_WORDS=40_000,
        TRAIN500K_WORDS=30_000,
        V_GRID=(60, 100, 220, 500),
        V_BATCH1=(220, 500),
        V_BATCH2=(60, 100),
        TS_V=(60, 220),
        PIECE_ORDERS=(1, 2, 3, 4),
        CHAR_ORDERS=(1, 2, 3, 4, 5),
        BUDGETS=(1500, 4000, 12000),
        FIXED=((2, 1500), (2, 4000), (3, 12000)),
        REF_V=220,
    ),
}
CFG: dict[str, Config] = CONFIGS


def get_config(mode: str) -> Config:
    if mode not in CONFIGS:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    return CONFIGS[mode]


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Paths:
    mode: str
    root: Path
    DATA: Path
    RES: Path
    UNITS: Path
    PERWORD: Path
    SPMDIR: Path
    LOGS: Path

    def ensure(self, *which: str) -> "Paths":
        """mkdir -p the named directories (default: DATA, RES, UNITS, PERWORD, SPMDIR, LOGS)."""
        names = which or ("DATA", "RES", "UNITS", "PERWORD", "SPMDIR", "LOGS")
        for n in names:
            getattr(self, n).mkdir(parents=True, exist_ok=True)
        return self


_PATHS: dict[str, Paths] = {
    "full": Paths(
        mode="full",
        root=WS,
        DATA=WS / "data",
        RES=WS / "results",
        UNITS=WS / "results" / "units",
        PERWORD=WS / "scratch" / "perword",
        SPMDIR=WS / "scratch" / "spm",
        LOGS=WS / "logs",
    ),
    "test": Paths(
        mode="test",
        root=WS / "test_run",
        DATA=WS / "test_run" / "data",
        RES=WS / "test_run" / "results",
        UNITS=WS / "test_run" / "results" / "units",
        PERWORD=WS / "test_run" / "scratch" / "perword",
        SPMDIR=WS / "test_run" / "scratch" / "spm",
        LOGS=WS / "test_run" / "logs",
    ),
}


def paths(mode: str) -> Paths:
    if mode not in _PATHS:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    return _PATHS[mode]


def counts_path(mode: str, corpus: str, rep: int, split: str) -> Path:
    """DATA/counts_{corpus}_r{rep}_{split}.parquet (split: train|train500k|dev|test)."""
    return paths(mode).DATA / f"counts_{corpus}_r{rep}_{split}.parquet"


def docs_path(mode: str, corpus: str, rep: int) -> Path:
    """DATA/docs_{corpus}_r{rep}.parquet (dev/test documents only)."""
    return paths(mode).DATA / f"docs_{corpus}_r{rep}.parquet"


def manifest_path(mode: str) -> Path:
    """RES/data_manifest.json."""
    return paths(mode).RES / "data_manifest.json"


def checks_path(mode: str) -> Path:
    """RES/checks.json."""
    return paths(mode).RES / "checks.json"


# ---------------------------------------------------------------------------
# JSON helpers (atomic writes, numpy-aware serialisation)
# ---------------------------------------------------------------------------
def _jsonable(x: Any) -> Any:
    """Turn numpy scalars / arrays / tuples / Paths into plain JSON-able values."""
    if isinstance(x, bool) or x is None or isinstance(x, (str, int)):
        return x
    if isinstance(x, float):
        if x != x:
            return None
        if x == float("inf"):
            return "inf"
        if x == float("-inf"):
            return "-inf"
        return x
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(_jsonable(v) for v in x)
    if hasattr(x, "dtype") and hasattr(x, "item"):  # numpy scalar
        try:
            return _jsonable(x.item())
        except Exception:
            pass
    if hasattr(x, "tolist"):  # numpy array
        return _jsonable(x.tolist())
    return str(x)


def atomic_write_json(path: Path, obj: Any, indent: Optional[int] = 2) -> None:
    """Write JSON atomically: tmp file in the same directory, fsync, os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_jsonable(obj), ensure_ascii=False, indent=indent, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _jsonable_strict(x: Any) -> Any:
    """Like _jsonable but keeps NaN/inf as None (atomic_write_json uses allow_nan=False)."""
    return _jsonable(x)


# ---------------------------------------------------------------------------
# Checks file: RES/checks.json = {name: {"value", "limit", "pass", "note"}}
# ---------------------------------------------------------------------------
def read_checks(mode: str) -> dict[str, dict[str, Any]]:
    data = read_json(checks_path(mode), default={})
    if not isinstance(data, dict):
        raise ValueError(f"{checks_path(mode)} does not hold a JSON object")
    return data


def add_check(mode: str, name: str, value: Any, limit: Any, passed: bool, note: str = "") -> dict[str, Any]:
    """Atomic read-modify-write of RES/checks.json under an exclusive flock.

    Several processes may call this concurrently; the lock file lives next to
    checks.json.  Returns the entry written.
    """
    p = paths(mode)
    p.RES.mkdir(parents=True, exist_ok=True)
    cpath = checks_path(mode)
    lock_path = p.RES / ".checks.lock"
    entry: dict[str, Any] = {
        "value": _jsonable_strict(value),
        "limit": _jsonable_strict(limit),
        "pass": bool(passed),
        "note": str(note),
    }
    with open(lock_path, "a+", encoding="utf-8") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            checks = read_checks(mode)
            checks[str(name)] = entry
            atomic_write_json(cpath, checks, indent=2)
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)
    return entry


def remove_check(mode: str, name: str) -> None:
    """Delete a check entry (under the same lock); used before re-running a stage."""
    p = paths(mode)
    p.RES.mkdir(parents=True, exist_ok=True)
    lock_path = p.RES / ".checks.lock"
    cpath = checks_path(mode)
    with open(lock_path, "a+", encoding="utf-8") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            checks = read_checks(mode)
            if name in checks:
                del checks[name]
                atomic_write_json(cpath, checks, indent=2)
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Hashing / versions
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def predictions_sha256() -> str:
    """sha256 of the frozen predictions file (raises if it is missing)."""
    if not PREDICTIONS.exists():
        raise FileNotFoundError(f"frozen predictions missing: {PREDICTIONS}")
    return sha256_file(PREDICTIONS)


def library_versions() -> dict[str, str]:
    """Versions of the libraries used for reproducibility metadata."""
    import importlib.metadata as md

    out: dict[str, str] = {"python": platform.python_version()}
    for dist in ("numpy", "scipy", "pandas", "pyarrow", "huggingface_hub", "sentencepiece", "loguru", "psutil"):
        try:
            out[dist] = md.version(dist)
        except md.PackageNotFoundError:
            out[dist] = "unknown"
    return out


# ---------------------------------------------------------------------------
# Logging (loguru: stdout + file in LOGS/)
# ---------------------------------------------------------------------------
def setup_logging(mode: str, name: str, level: str = "INFO"):
    """Configure loguru to log to stdout and LOGS/<name>.log; returns the logger."""
    logs = paths(mode).LOGS
    logs.mkdir(parents=True, exist_ok=True)
    logger.remove()
    fmt = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>"
    logger.add(sys.stdout, level=level, format=fmt, colorize=False, backtrace=False, diagnose=False)
    logger.add(str(logs / f"{name}.log"), level=level, format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name} | {message}",
               encoding="utf-8", enqueue=False, backtrace=False, diagnose=False)
    logger.info(f"logging to {logs / (name + '.log')}")
    return logger


logger.info(f"config loaded (WS={WS})")
