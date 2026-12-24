#!/usr/bin/env python3
"""Brief A, Task 1: prepare the wikitext-103 and gutenberg_english corpora.

Outputs (all under the workspace root):
  data/doc_counts/{wikitext,gutenberg}_r{0..4}.parquet   per-document word counts
  data/splits.json                                      replicate -> split -> doc ids
  data/pilot_wikitext_ids.json                          pilot article ids
  data/reserved_wikitext_ids.json                       unused rest article ids
  data/reserved_gutenberg_ids.json                      unused eligible book ids
  data/train_hashes.json                                sha256 of canonical train word counts
  data/data_summary.json                                tokens / types / docs per split
  results/checks_data.json                              all data checks with pass flags

Run:  .venv/bin/python src/prepare_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from loguru import logger

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DOC_COUNTS_DIR = DATA_DIR / "doc_counts"
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"

WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_FILES = [
    "wikitext-103-raw-v1/train-00000-of-00002.parquet",
    "wikitext-103-raw-v1/train-00001-of-00002.parquet",
]
GUTENBERG_REPO = "sedthh/gutenberg_english"
GUTENBERG_FILES = [
    "data/train-00000-of-00037-f5fce855b93d2d02.parquet",
    "data/train-00001-of-00037-9f227d74fc154ce9.parquet",
    "data/train-00002-of-00037-bea1b37be317e1da.parquet",
    "data/train-00003-of-00037-04e66b9f8137658b.parquet",
    "data/train-00004-of-00037-f6c07110175b63c4.parquet",
]

N_ARTICLES = 29443
TOTAL_WORDS = 83_681_267
PILOT_SIZE = 6409
N_REPLICATES = 5
WIKITEXT_TARGETS = [("train", 5_000_000), ("dev", 500_000), ("test", 1_000_000)]
GUTENBERG_TAKE = [("train", 500), ("dev", 50), ("test", 100)]
GUTENBERG_TAKE_TARGETS = dict(GUTENBERG_TAKE)
GUTENBERG_MIN_ELIGIBLE = 3250
GUTENBERG_MIN_WORDS = 20000
GUTENBERG_EXCERPT_WORDS = 10000
SPLITS = ("train", "dev", "test")

HEADING_RE = re.compile(r"^= ([^=]+) =$")


def clean(text: str) -> list[str]:
    s = text.lower().replace('@-@', ' ').replace('@,@', ' ').replace('@.@', ' ')
    return [w for w in re.findall('[a-z]+', s) if len(w) <= 30]


# ---------------------------------------------------------------------------
# Parquet writer for per-document word counts
# ---------------------------------------------------------------------------

DOC_COUNTS_SCHEMA = pa.schema([
    pa.field("split", pa.string()),
    pa.field("doc_id", pa.int64()),
    pa.field("word", pa.string()),
    pa.field("count", pa.int64()),
])


class DocCountWriter:
    """Incremental zstd parquet writer for (split, doc_id, word, count) rows."""

    def __init__(self, path: Path, flush_rows: int = 400_000):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        self.path = Path(path)
        self.writer = pq.ParquetWriter(str(path), DOC_COUNTS_SCHEMA, compression="zstd")
        self.flush_rows = flush_rows
        self.splits: list[str] = []
        self.doc_ids: list[int] = []
        self.words: list[str] = []
        self.counts: list[int] = []
        self.n = 0

    def add_doc(self, split: str, doc_id: int, counter: Counter) -> None:
        items = sorted(counter.items())
        k = len(items)
        if k == 0:
            return
        self.splits.extend([split] * k)
        self.doc_ids.extend([doc_id] * k)
        ws, cs = self.words, self.counts
        for w, c in items:
            ws.append(w)
            cs.append(int(c))
        self.n += k
        if self.n >= self.flush_rows:
            self.flush()

    def flush(self) -> None:
        if self.n == 0:
            return
        table = pa.table(
            {
                "split": self.splits,
                "doc_id": self.doc_ids,
                "word": self.words,
                "count": self.counts,
            },
            schema=DOC_COUNTS_SCHEMA,
        )
        self.writer.write_table(table)
        self.splits = []
        self.doc_ids = []
        self.words = []
        self.counts = []
        self.n = 0

    def close(self) -> None:
        self.flush()
        self.writer.close()


# ---------------------------------------------------------------------------
# Wikitext
# ---------------------------------------------------------------------------

def download_wikitext() -> list[str]:
    return [
        hf_hub_download(repo_id=WIKITEXT_REPO, repo_type="dataset", filename=f)
        for f in WIKITEXT_FILES
    ]


def iter_wikitext_articles(paths: list[str]):
    """Yield (article_id, [row_text, ...]) one article at a time.

    An article starts at a heading row matching HEADING_RE after strip(); the
    heading row belongs to the article.  Rows before the first heading are
    dropped.  Article ids start at 0.
    """
    cur_id = None
    rows: list[str] = []
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=256, columns=["text"]):
            for text in batch.column(0).to_pylist():
                if HEADING_RE.match(text.strip()):
                    if cur_id is not None:
                        yield cur_id, rows
                    cur_id = 0 if cur_id is None else cur_id + 1
                    rows = [text]
                elif cur_id is not None:
                    rows.append(text)
    if cur_id is not None:
        yield cur_id, rows


def wikitext_article_lengths(paths: list[str]) -> list[int]:
    lengths: list[int] = []
    for aid, rows in iter_wikitext_articles(paths):
        assert aid == len(lengths), f"article id mismatch: {aid} vs {len(lengths)}"
        lengths.append(sum(len(clean(t)) for t in rows))
    return lengths


def build_wikitext_splits(lengths: list[int]):
    """Pilot ids and the 5 consecutive replicate cuts of the shuffled rest."""
    n = len(lengths)
    ids = list(range(n))
    random.Random(0).shuffle(ids)
    pilot = set(ids[0::3][:2103]) | set(ids[1::3][:2179]) | set(ids[2::3][:2127])
    assert len(pilot) == PILOT_SIZE, f"pilot size {len(pilot)} != {PILOT_SIZE}"
    rest = sorted(set(range(n)) - pilot)
    random.Random(1).shuffle(rest)
    assert len(rest) == n - PILOT_SIZE

    splits: dict[str, dict[str, list[int]]] = {}
    doc_to_split: dict[int, tuple[int, str]] = {}
    pos = 0
    for r in range(N_REPLICATES):
        rep: dict[str, list[int]] = {}
        for split, target in WIKITEXT_TARGETS:
            taken: list[int] = []
            total = 0
            while pos < len(rest) and total < target:
                aid = rest[pos]
                pos += 1
                taken.append(aid)
                total += lengths[aid]
                doc_to_split[aid] = (r, split)
            assert total >= target, f"wikitext ran out of rest ids at r{r}/{split}: {total} < {target}"
            rep[split] = taken
        splits[f"r{r}"] = rep
    reserved = sorted(rest[pos:])
    return pilot, rest, splits, doc_to_split, reserved


def write_wikitext_doc_counts(paths: list[str], doc_to_split: dict[int, tuple[int, str]]):
    writers = {
        r: DocCountWriter(DOC_COUNTS_DIR / f"wikitext_r{r}.parquet")
        for r in range(N_REPLICATES)
    }
    agg = {(r, s): Counter() for r in range(N_REPLICATES) for s in SPLITS}
    doc_counts = {(r, s): 0 for r in range(N_REPLICATES) for s in SPLITS}
    n_emitted = 0
    for aid, rows in iter_wikitext_articles(paths):
        key = doc_to_split.get(aid)
        if key is None:
            continue
        r, split = key
        counter = Counter()
        for t in rows:
            counter.update(clean(t))
        writers[r].add_doc(split, aid, counter)
        agg[(r, split)].update(counter)
        doc_counts[(r, split)] += 1
        n_emitted += 1
    for w in writers.values():
        w.close()
    logger.info(f"wikitext: emitted doc counts for {n_emitted} used articles")
    return agg, doc_counts


# ---------------------------------------------------------------------------
# Gutenberg
# ---------------------------------------------------------------------------

def _gutenberg_shard_worker(path: str) -> dict:
    """Process one gutenberg_english shard (top-level so spawn can pickle it).

    Returns eligible books as (text_id, lowercased title or None, joined excerpt).
    The cleaned word list w is dropped immediately after the excerpt is cut.
    """
    books: list[tuple[int, str | None, str]] = []
    n_seen = 0
    n_short = 0
    title_kinds: Counter = Counter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["TEXT", "METADATA"]):
        texts = batch.column("TEXT").to_pylist()
        metas = batch.column("METADATA").to_pylist()
        for text, meta in zip(texts, metas):
            n_seen += 1
            m = json.loads(meta) if isinstance(meta, (str, bytes)) else meta
            text_id = int(m["text_id"])
            raw_title = m.get("title")
            if raw_title is None:
                title_kinds["missing"] += 1
                title_norm = None
            elif isinstance(raw_title, list):
                title_kinds["list"] += 1
                title_norm = " ".join(
                    str(x) for x in raw_title if x is not None and str(x).strip() != ""
                ).lower() or None
            elif isinstance(raw_title, str):
                title_norm = raw_title.lower()
                if title_norm.strip() == "":
                    title_kinds["empty"] += 1
                    title_norm = None
            else:
                title_kinds["other"] += 1
                title_norm = str(raw_title).lower() or None

            w = clean(text)
            if len(w) >= GUTENBERG_MIN_WORDS:
                a = (len(w) - GUTENBERG_EXCERPT_WORDS) // 2
                excerpt = " ".join(w[a:a + GUTENBERG_EXCERPT_WORDS])
                books.append((text_id, title_norm, excerpt))
                # w is dropped when the loop moves on
            else:
                n_short += 1
    return {
        "path": path,
        "n_seen": n_seen,
        "n_short": n_short,
        "books": books,
        "title_kinds": dict(title_kinds),
    }


def process_gutenberg_shards(paths: list[str], workers: int) -> list[dict]:
    """Run the shard worker sequentially or with a spawn pool of `workers`.

    pool.map preserves the order of `paths`, so the returned results are
    identical to the sequential run.
    """
    if workers <= 1 or len(paths) == 1:
        return [_gutenberg_shard_worker(p) for p in paths]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(workers, len(paths))) as pool:
        return pool.map(_gutenberg_shard_worker, paths)


def dedupe_gutenberg_books(books: list[tuple[int, str | None, str]]):
    """Keep only the lowest text_id per lowercased title; missing/empty titles are unique."""
    seen: dict[str, int] = {}
    kept: list[tuple[int, str | None, str]] = []
    duplicate_ids: list[int] = []
    for text_id, title_norm, excerpt in sorted(books, key=lambda b: b[0]):
        if title_norm is None:
            kept.append((text_id, title_norm, excerpt))
        elif title_norm in seen:
            duplicate_ids.append(text_id)
        else:
            seen[title_norm] = text_id
            kept.append((text_id, title_norm, excerpt))
    return kept, duplicate_ids


def shuffle_gutenberg_books(books: list[tuple[int, str | None, str]]):
    """Sort eligible books by text_id, shuffle with Random(1), cut the 5 replicates."""
    ordered = sorted(books, key=lambda b: b[0])
    random.Random(1).shuffle(ordered)
    splits: dict[str, dict[str, list[int]]] = {}
    selected: list[tuple[int, str, int, str]] = []
    pos = 0
    for r in range(N_REPLICATES):
        rep: dict[str, list[int]] = {}
        for split, k in GUTENBERG_TAKE:
            window = ordered[pos:pos + k]
            assert len(window) == k, f"gutenberg ran out of eligible books at r{r}/{split}"
            pos += k
            rep[split] = [b[0] for b in window]
            for text_id, _title, excerpt in window:
                selected.append((r, split, text_id, excerpt))
        splits[f"r{r}"] = rep
    reserved = sorted(b[0] for b in ordered[pos:])
    return splits, selected, reserved


def write_gutenberg_doc_counts(selected: list[tuple[int, str, int, str]]):
    writers = {
        r: DocCountWriter(DOC_COUNTS_DIR / f"gutenberg_r{r}.parquet")
        for r in range(N_REPLICATES)
    }
    agg = {(r, s): Counter() for r in range(N_REPLICATES) for s in SPLITS}
    doc_counts = {(r, s): 0 for r in range(N_REPLICATES) for s in SPLITS}
    for r, split, text_id, excerpt in selected:
        words = excerpt.split(" ")
        assert len(words) == GUTENBERG_EXCERPT_WORDS, (
            f"book {text_id}: excerpt has {len(words)} words"
        )
        counter = Counter(words)
        writers[r].add_doc(split, text_id, counter)
        agg[(r, split)].update(counter)
        doc_counts[(r, split)] += 1
    for w in writers.values():
        w.close()
    return agg, doc_counts


# ---------------------------------------------------------------------------
# Shared outputs
# ---------------------------------------------------------------------------

def train_hash(train_counter: Counter) -> str:
    payload = "".join(f"{w}\t{c}\n" for w, c in sorted(train_counter.items())).encode()
    return hashlib.sha256(payload).hexdigest()


def replicate_summary(agg, doc_counts) -> dict:
    out = {}
    for r in range(N_REPLICATES):
        rep = {}
        for split in SPLITS:
            c = agg[(r, split)]
            rep[split] = {
                "docs": int(doc_counts[(r, split)]),
                "tokens": int(sum(c.values())),
                "types": int(len(c)),
            }
        out[f"r{r}"] = rep
    return out


def pairwise_overlap_count(sets: dict[str, set]) -> int:
    names = list(sets)
    total = 0
    for i in range(len(names)):
        si = sets[names[i]]
        for j in range(i + 1, len(names)):
            total += len(si & sets[names[j]])
    return total


def checks_for_corpus(corpus: str, splits: dict, agg, doc_counts, targets) -> list[dict]:
    checks = []
    for r in range(N_REPLICATES):
        for split in SPLITS:
            tokens = int(sum(agg[(r, split)].values()))
            docs = int(doc_counts[(r, split)])
            if corpus == "wikitext":
                # target is a token (word) count for wikitext
                limit = targets[split]
                checks.append({
                    "name": f"{corpus}_r{r}_{split}_tokens",
                    "value": tokens,
                    "limit": limit,
                    "pass": bool(tokens >= limit),
                })
            else:
                doc_limit = targets[split]
                token_limit = doc_limit * GUTENBERG_EXCERPT_WORDS
                checks.append({
                    "name": f"{corpus}_r{r}_{split}_docs",
                    "value": docs,
                    "limit": doc_limit,
                    "pass": bool(docs >= doc_limit),
                })
                checks.append({
                    "name": f"{corpus}_r{r}_{split}_tokens",
                    "value": tokens,
                    "limit": token_limit,
                    "pass": bool(tokens >= token_limit),
                })
    return checks


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
        f.write("\n")
    logger.info(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(workers: int = 2, data_dir: Path = DATA_DIR, checks_out: Path = RESULTS_DIR / "checks_data.json") -> None:
    global DATA_DIR, DOC_COUNTS_DIR
    DATA_DIR, DOC_COUNTS_DIR = data_dir, data_dir / "doc_counts"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOC_COUNTS_DIR.mkdir(parents=True, exist_ok=True)
    checks_out.parent.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss} | {level:<7} | {message}")
    logger.add(LOGS_DIR / "prepare_data.log", level="INFO")

    t_start = time.time()

    # ---- wikitext ---------------------------------------------------------
    logger.info("wikitext: locating parquet files")
    wt_paths = download_wikitext()
    logger.info(f"wikitext: {len(wt_paths)} parquet files ready")
    t0 = time.time()
    lengths = wikitext_article_lengths(wt_paths)
    n_articles = len(lengths)
    total_words = int(sum(lengths))
    logger.info(
        f"wikitext: pass 1 done in {time.time() - t0:.1f}s: "
        f"n_articles={n_articles}, total_words={total_words}"
    )
    assert n_articles == N_ARTICLES, f"n_articles {n_articles} != {N_ARTICLES}"
    assert total_words == TOTAL_WORDS, f"total_words {total_words} != {TOTAL_WORDS}"

    wt_pilot, wt_rest, wt_splits, wt_doc_to_split, wt_reserved = build_wikitext_splits(lengths)
    logger.info(
        f"wikitext: pilot={len(wt_pilot)}, rest={len(wt_rest)}, "
        f"used={len(wt_doc_to_split)}, reserved={len(wt_reserved)}"
    )

    t0 = time.time()
    wt_agg, wt_doc_counts = write_wikitext_doc_counts(wt_paths, wt_doc_to_split)
    logger.info(f"wikitext: pass 2 (doc counts) done in {time.time() - t0:.1f}s")

    # ---- gutenberg --------------------------------------------------------
    logger.info("gutenberg: locating parquet files")
    gb_paths = [
        hf_hub_download(repo_id=GUTENBERG_REPO, repo_type="dataset", filename=f)
        for f in GUTENBERG_FILES
    ]
    base_paths = gb_paths[:4]
    extra_path = gb_paths[4]
    shards_used = list(GUTENBERG_FILES[:4])

    t0 = time.time()
    logger.info(f"gutenberg: processing 4 shards with {workers} worker(s)")
    results = process_gutenberg_shards(base_paths, workers)
    cum = {}
    for r in results:
        for k, v in r["title_kinds"].items():
            cum[k] = cum.get(k, 0) + v
    n_books_seen = sum(r["n_seen"] for r in results)
    base_books = [b for r in results for b in r["books"]]
    kept, duplicate_ids = dedupe_gutenberg_books(base_books)
    logger.info(
        f"gutenberg: shards 0-3 done in {time.time() - t0:.1f}s: books_seen={n_books_seen}, "
        f"eligible_before_dedupe={len(base_books)}, duplicates_dropped={len(duplicate_ids)}, "
        f"eligible_after_dedupe={len(kept)}, title_kinds={cum}"
    )

    extra_shard_added = False
    if len(kept) < GUTENBERG_MIN_ELIGIBLE:
        logger.warning(
            f"gutenberg: only {len(kept)} eligible books with shards 0-3 "
            f"(< {GUTENBERG_MIN_ELIGIBLE}); adding shard 00004"
        )
        t0 = time.time()
        res_extra = process_gutenberg_shards([extra_path], workers)
        n_books_seen += res_extra[0]["n_seen"]
        for k, v in res_extra[0]["title_kinds"].items():
            cum[k] = cum.get(k, 0) + v
        merged = base_books + res_extra[0]["books"]
        kept, duplicate_ids = dedupe_gutenberg_books(merged)
        shards_used = list(GUTENBERG_FILES[:5])
        extra_shard_added = True
        logger.info(
            f"gutenberg: added shard 00004 in {time.time() - t0:.1f}s: "
            f"books_seen={n_books_seen}, eligible={len(kept)}, title_kinds={cum}"
        )
        del merged, res_extra
    del base_books, results

    n_eligible = len(kept)
    logger.info(
        f"gutenberg: n_books_seen={n_books_seen}, n_eligible={n_eligible}, "
        f"shards_used={len(shards_used)}, extra_shard_added={extra_shard_added}"
    )
    assert n_eligible >= GUTENBERG_MIN_ELIGIBLE, (
        f"gutenberg eligible books {n_eligible} < {GUTENBERG_MIN_ELIGIBLE}"
    )

    gb_splits, gb_selected, gb_reserved = shuffle_gutenberg_books(kept)
    logger.info(
        f"gutenberg: selected={len(gb_selected)}, reserved={len(gb_reserved)}"
    )
    t0 = time.time()
    gb_agg, gb_doc_counts = write_gutenberg_doc_counts(gb_selected)
    logger.info(f"gutenberg: doc counts written in {time.time() - t0:.1f}s")
    del kept, gb_selected

    # ---- JSON outputs -----------------------------------------------------
    splits_json = {
        "wikitext": wt_splits,
        "gutenberg": gb_splits,
    }
    write_json(DATA_DIR / "splits.json", splits_json)
    write_json(DATA_DIR / "pilot_wikitext_ids.json", sorted(wt_pilot))
    write_json(DATA_DIR / "reserved_wikitext_ids.json", wt_reserved)
    write_json(DATA_DIR / "reserved_gutenberg_ids.json", gb_reserved)

    train_hashes = {}
    for r in range(N_REPLICATES):
        train_hashes[f"wikitext_r{r}"] = train_hash(wt_agg[(r, "train")])
        train_hashes[f"gutenberg_r{r}"] = train_hash(gb_agg[(r, "train")])
    write_json(DATA_DIR / "train_hashes.json", train_hashes)

    # data_summary.json: both a nested corpus view and flat "<corpus>_r<r>" keys
    wt_summary = replicate_summary(wt_agg, wt_doc_counts)
    gb_summary = replicate_summary(gb_agg, gb_doc_counts)
    data_summary = {
        "wikitext": {
            "n_articles": n_articles,
            "total_words": total_words,
            "pilot_n": len(wt_pilot),
            "reserved_n": len(wt_reserved),
            "replicates": wt_summary,
        },
        "gutenberg": {
            "n_books_seen": n_books_seen,
            "n_eligible": n_eligible,
            "shards_used": shards_used,
            "extra_shard_added": extra_shard_added,
            "duplicates_dropped": len(duplicate_ids),
            "reserved_n": len(gb_reserved),
            "replicates": gb_summary,
        },
    }
    for corpus, rep_summary in (("wikitext", wt_summary), ("gutenberg", gb_summary)):
        for r, rep in rep_summary.items():
            data_summary[f"{corpus}_{r}"] = rep
    write_json(DATA_DIR / "data_summary.json", data_summary)

    # ---- checks -----------------------------------------------------------
    wt_sets = {}
    for r in range(N_REPLICATES):
        for split in SPLITS:
            wt_sets[f"wikitext_r{r}_{split}"] = set(wt_splits[f"r{r}"][split])
    gb_sets = {}
    for r in range(N_REPLICATES):
        for split in SPLITS:
            gb_sets[f"gutenberg_r{r}_{split}"] = set(gb_splits[f"r{r}"][split])
        assert len(gb_sets[f"gutenberg_r{r}_{split}"]) == len(gb_splits[f"r{r}"][split])

    wt_pilot_set = set(wt_pilot)
    wt_union = set().union(*wt_sets.values())
    pilot_overlap = len(wt_pilot_set & wt_union)
    wt_pairwise_overlap = pairwise_overlap_count(wt_sets)
    gb_pairwise_overlap = pairwise_overlap_count(gb_sets)

    checks = [
        {
            "name": "wikitext_n_articles",
            "value": n_articles,
            "limit": N_ARTICLES,
            "pass": bool(n_articles == N_ARTICLES),
        },
        {
            "name": "wikitext_total_words",
            "value": total_words,
            "limit": TOTAL_WORDS,
            "pass": bool(total_words == TOTAL_WORDS),
        },
        {
            "name": "wikitext_pilot_size",
            "value": len(wt_pilot_set),
            "limit": PILOT_SIZE,
            "pass": bool(len(wt_pilot_set) == PILOT_SIZE),
        },
        {
            "name": "wikitext_pilot_replicates_overlap",
            "value": pilot_overlap,
            "limit": 0,
            "pass": bool(pilot_overlap == 0),
        },
        {
            "name": "wikitext_replicate_sets_pairwise_overlap",
            "value": wt_pairwise_overlap,
            "limit": 0,
            "pass": bool(wt_pairwise_overlap == 0),
        },
        {
            "name": "gutenberg_replicate_sets_pairwise_overlap",
            "value": gb_pairwise_overlap,
            "limit": 0,
            "pass": bool(gb_pairwise_overlap == 0),
        },
        {
            "name": "gutenberg_n_eligible",
            "value": n_eligible,
            "limit": GUTENBERG_MIN_ELIGIBLE,
            "pass": bool(n_eligible >= GUTENBERG_MIN_ELIGIBLE),
        },
    ]
    checks += checks_for_corpus("wikitext", wt_splits, wt_agg, wt_doc_counts, dict(WIKITEXT_TARGETS))
    checks += checks_for_corpus(
        "gutenberg", gb_splits, gb_agg, gb_doc_counts, GUTENBERG_TAKE_TARGETS
    )
    for c in checks:
        logger.info(f"check {c['name']}: value={c['value']} limit={c['limit']} pass={c['pass']}")
    all_pass = all(c["pass"] for c in checks)
    write_json(checks_out, checks)
    logger.info(f"ALL CHECKS PASS: {all_pass} ({len(checks)} checks), total {time.time() - t_start:.1f}s")
    assert all_pass, "one or more data checks failed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2, help="gutenberg shard worker processes")
    parser.add_argument("--data-dir", default="data", help="output folder, relative to the repository folder")
    parser.add_argument("--checks-out", default="results/checks_data.json", help="data check file, same base")
    args = parser.parse_args()
    main(workers=args.workers, data_dir=(ROOT / args.data_dir).resolve(), checks_out=(ROOT / args.checks_out).resolve())
