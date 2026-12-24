"""prep_data.py -- clean WikiText-103 and Gutenberg, cut pilot/rest/replicates, write tables.

CLI:   .venv/bin/python prep_data.py --mode full|test
Import: prep_data.run(mode)

Outputs, under config.paths(mode):
    DATA/counts_{corpus}_r{r}_{split}.parquet   split in train|train500k|dev|test
        columns word(str), count(int64); rows sorted by word.
    DATA/docs_{corpus}_r{r}.parquet              columns doc_id(int64), split("dev"/"test"), word, count
        (dev rows first, then test rows; doc_id asc, word asc).  Train docs are not stored.
    RES/data_manifest.json                       ids / totals / train sha256 / diagnostics / versions
    RES/checks.json                              via config.add_check

Manifest schema (schema="data_manifest_v1"):
    {"schema", "mode", "generated_utc", "targets": {train,dev,test,train500k}, "versions",
     "corpora": {
       "wikitext": {"source_files": [...], "source": {"repo", "snapshot"},
                    "article_count", "total_cleaned_words", "pilot_ids", "reserved_ids",
                    "replicates": {str(r): {"ids": {"train": [...], "dev": [...], "test": [...]},
                                           "totals": {split: {"docs","words","types"}},
                                           "train_sha256", "train500k_sha256",
                                           "files": {...}, "seconds"}}},
       "gutenberg": {"source_files": [...], "source": {...}, "spare_used", "spare_file",
                     "books_scanned", "books_bad_metadata", "eligible_books_before_dedupe",
                     "eligible_books", "eligible_total_cleaned_words",
                     "reserved_ids", "reserved_titles",
                     "replicates": {str(r): {"ids": {...}, "titles": {...}, "totals": {...},
                                           "train_sha256", "train500k_sha256", "files": {...},
                                           "diagnostics": [{"doc_id","title","tokens","in_top5k","fraction"}],
                                           "seconds"}}}}}}

train_sha256 = sha256(''.join(f'{w}\\t{c}\\n' for w, c in sorted(train counts))), UTF-8.
"""
from __future__ import annotations

import config  # noqa: F401  -- must be first: it pins the BLAS/OpenMP thread env vars

import argparse
import gc
import hashlib
import json
import multiprocessing
import os
import random
import re
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from loguru import logger

HEAD_RE = re.compile(r"^= ([^=]+) =$")
WORD_RE = re.compile(r"[a-z]+")
SPLIT_NAMES: tuple[str, ...] = ("train", "dev", "test")


# ---------------------------------------------------------------------------
# Cleaning (spec)
# ---------------------------------------------------------------------------
def clean(text: str) -> list[str]:
    """lowercase; replace '@-@','@,@','@.@' by a space; [a-z]+; drop words > 30 letters."""
    if not text:
        return []
    t = text.lower().replace("@-@", " ").replace("@,@", " ").replace("@.@", " ")
    return [w for w in WORD_RE.findall(t) if len(w) <= config.MAX_WORD_LEN]


def is_heading(text: str) -> bool:
    """True iff stripped row matches ^= ([^=]+) =$ (starts a new article in WikiText)."""
    return bool(HEAD_RE.match((text or "").strip()))


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def must(mode: str, name: str, value: Any, limit: Any, passed: bool, note: str = "") -> dict[str, Any]:
    """Record a check via config.add_check, log it, and raise if it failed."""
    entry = config.add_check(mode, name, value, limit, bool(passed), note)
    logger.info(f"check {name}: {'PASS' if passed else 'FAIL'} | value={value!r} | limit={limit!r} | {note}")
    if not passed:
        raise AssertionError(f"check {name} failed: value={value!r} limit={limit!r} ({note})")
    return entry


def snapshot_rev(local_path: str) -> str:
    """Extract the HF snapshot commit sha from a cache path (never store absolute paths)."""
    parts = Path(local_path).parts
    if "snapshots" in parts:
        i = parts.index("snapshots")
        if i + 1 < len(parts):
            return parts[i + 1]
    return "unknown"


def atomic_write_parquet(table: pa.Table, path: Path, compression: str = "zstd") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        pq.write_table(table, tmp_name, compression=compression)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def write_counts(mode: str, corpus: str, rep: int, split: str, counter: Mapping[str, int]) -> Path:
    """Write DATA/counts_{corpus}_r{rep}_{split}.parquet sorted by word; word str, count int64."""
    path = config.counts_path(mode, corpus, rep, split)
    items = sorted(counter.items())
    words = [w for w, _ in items]
    counts = [int(c) for _, c in items]
    table = pa.Table.from_pydict(
        {"word": pa.array(words, type=pa.string()), "count": pa.array(counts, type=pa.int64())}
    )
    atomic_write_parquet(table, path)
    return path


def table_sha256(counter: Mapping[str, int]) -> str:
    """sha256(''.join(f'{w}\\t{c}\\n') over words sorted alphabetically, UTF-8)."""
    h = hashlib.sha256()
    for w in sorted(counter):
        h.update(f"{w}\t{int(counter[w])}\n".encode("utf-8"))
    return h.hexdigest()


def verify_counts_file(path: Path, counter: Mapping[str, int]) -> None:
    """Re-read a counts parquet and check schema, strict word order, positivity, values."""
    tbl = pq.read_table(path)
    if tbl.schema.names != ["word", "count"]:
        raise AssertionError(f"{path.name}: unexpected columns {tbl.schema.names}")
    if tbl.schema.field("word").type != pa.string() or tbl.schema.field("count").type != pa.int64():
        raise AssertionError(f"{path.name}: unexpected dtypes {tbl.schema}")
    words = tbl.column("word").to_pylist()
    counts = tbl.column("count").to_pylist()
    if len(words) != len(counter):
        raise AssertionError(f"{path.name}: {len(words)} rows != {len(counter)} types")
    if words != sorted(words) or len(set(words)) != len(words):
        raise AssertionError(f"{path.name}: rows not strictly sorted by word")
    if any(c <= 0 for c in counts):
        raise AssertionError(f"{path.name}: non-positive count")
    if [int(counter[w]) for w in words] != counts:
        raise AssertionError(f"{path.name}: re-read counts differ from in-memory counter")


# ---------------------------------------------------------------------------
# Replicate walk
# ---------------------------------------------------------------------------
def cut_replicates(seq: Sequence[tuple[int, int]], targets: Sequence[int],
                   n_reps: int) -> tuple[list[dict[str, list[int]]], list[int]]:
    """Walk seq = [(doc_id, n_words), ...] consecutively.

    For each rep: whole docs until >= train target, then until >= dev target,
    then until >= test target.  Returns (replicates, reserved doc ids).
    """
    pos = 0
    out: list[dict[str, list[int]]] = []
    for r in range(n_reps):
        rep: dict[str, list[int]] = {}
        for split, tgt in zip(SPLIT_NAMES, targets):
            ids: list[int] = []
            tot = 0
            while tot < tgt:
                if pos >= len(seq):
                    raise AssertionError(f"ran out of documents at rep {r}/{split}: {tot} < {tgt} words")
                did, n = seq[pos]
                pos += 1
                ids.append(did)
                tot += n
            rep[split] = ids
        out.append(rep)
    reserved = [did for did, _ in seq[pos:]]
    return out, reserved


def disjointness(groups: Sequence[tuple[str, Sequence[Any]]]) -> tuple[int, str]:
    """Count collisions (duplicates inside a group or shared elements between groups)."""
    collisions = 0
    seen: dict[Any, str] = {}
    details: list[str] = []
    for name, values in groups:
        s = set(values)
        dup = len(values) - len(s)
        if dup:
            collisions += dup
            details.append(f"{name}: {dup} duplicates")
        for x in s:
            prev = seen.get(x)
            if prev is not None and prev != name:
                collisions += 1
                if len(details) < 8:
                    details.append(f"{x!r} in {prev} & {name}")
            else:
                seen[x] = name
    note = "; ".join(details) if details else f"no overlaps among {len(groups)} groups"
    return collisions, note


# ---------------------------------------------------------------------------
# WikiText-103
# ---------------------------------------------------------------------------
def download_wikitext() -> list[str]:
    return [
        hf_hub_download(repo_id=config.WIKITEXT_REPO, filename=fn, repo_type="dataset",
                        revision=config.WIKITEXT_REVISION)
        for fn in config.WIKITEXT_FILES
    ]


def stream_wikitext(mode: str) -> tuple[list[str], list[int]]:
    """Read both WikiText train parquet files in order; return per-article joined words + counts."""
    files = download_wikitext()
    arts: list[str] = []
    counts: list[int] = []
    cur: list[str] | None = None  # None until the first level-1 heading is seen (preamble ignored)
    n_rows = 0
    t0 = time.time()
    for local in files:
        pf = pq.ParquetFile(local)
        for batch in pf.iter_batches(batch_size=4096, columns=["text"], use_threads=False):
            for row in batch.column("text").to_pylist():
                n_rows += 1
                if row is None:
                    continue
                if is_heading(row):
                    if cur is not None:
                        arts.append(" ".join(cur))
                        counts.append(len(cur))
                    cur = []
                if cur is not None:
                    cur.extend(clean(row))
        logger.info(f"wikitext: read {Path(local).name}; {len(arts) + (1 if cur is not None else 0)} articles so far, "
                    f"{time.time() - t0:.1f}s")
    if cur is not None:
        arts.append(" ".join(cur))
        counts.append(len(cur))
    logger.info(f"wikitext: {n_rows} rows -> {len(arts)} articles, {sum(counts)} cleaned words, {time.time() - t0:.1f}s")
    return arts, counts


def prep_wikitext(mode: str, cfg: config.Config) -> tuple[dict[str, Any], int, str, list[tuple[str, int, int]]]:
    """Returns (corpus manifest dict, collisions, disjoint note, [(corpus, rep, split, overshoot_words)])."""
    arts, counts = stream_wikitext(mode)
    n_art = len(arts)
    n_words = sum(counts)
    must(mode, "wikitext_article_count", n_art, config.WIKITEXT_ARTICLES, n_art == config.WIKITEXT_ARTICLES,
         "stripped heading regex ^= ([^=]+) =$ over train-00000 then train-00001; heading row belongs to its article")
    must(mode, "wikitext_word_count", n_words, config.WIKITEXT_WORDS, n_words == config.WIKITEXT_WORDS,
         "clean(): lowercase, @-@/@,@/@.@ -> space, [a-z]+, drop words longer than 30 letters")

    # pilot / rest
    ids = list(range(n_art))
    random.Random(0).shuffle(ids)
    pilot = ids[0::3][:2103] + ids[1::3][:2179] + ids[2::3][:2127]
    rest = sorted(set(ids) - set(pilot))
    must(mode, "wikitext_rest_size", len(rest), config.WIKITEXT_REST_SIZE, len(rest) == config.WIKITEXT_REST_SIZE,
         f"pilot={len(pilot)} ids; rest = sorted(set(ids)-set(pilot))")
    random.Random(1).shuffle(rest)

    targets = (cfg.TRAIN_WORDS, cfg.DEV_WORDS, cfg.TEST_WORDS)
    seq = [(doc_id, counts[doc_id]) for doc_id in rest]
    reps, reserved = cut_replicates(seq, targets, len(config.REPS))

    # disjointness: pilot, every replicate split, reserved
    groups = [("pilot", pilot)] + [(f"r{r}.{s}", reps[r][s]) for r in range(len(reps)) for s in SPLIT_NAMES]
    groups.append(("reserved", reserved))
    coll, note = disjointness(groups)
    if coll:
        logger.error(f"wikitext disjointness: {note}")
    if set(pilot) | set(rest) != set(range(n_art)):
        coll += 1
        note += "; pilot|rest != all ids"

    overs: list[tuple[str, int, int]] = []
    rep_man: dict[str, Any] = {}
    n_ok = 0
    n_total = 0
    t0 = time.time()
    for r, rep in enumerate(reps):
        tr = [(i, arts[i]) for i in rep["train"]]
        dv = [(i, arts[i]) for i in rep["dev"]]
        te = [(i, arts[i]) for i in rep["test"]]
        info = build_rep_tables(mode, "wikitext", r, cfg, tr, dv, te, titles=None, want_diagnostics=False)
        for split in SPLIT_NAMES:
            tgt = getattr(cfg, f"{split.upper()}_WORDS")
            tot = info["totals"][split]["words"]
            n_total += 1
            if tot >= tgt:
                n_ok += 1
            overs.append((f"wikitext_r{r}_{split}", tot - tgt, tgt))
        rep_man[str(r)] = {
            "ids": {s: list(rep[s]) for s in SPLIT_NAMES},
            "totals": info["totals"],
            "train_sha256": info["train_sha256"],
            "train500k_sha256": info["train500k_sha256"],
            "files": info["files"],
            "seconds": info["seconds"],
        }
        logger.info(f"wikitext r{r}: train={info['totals']['train']} dev={info['totals']['dev']} test={info['totals']['test']}")
    del arts, counts, seq
    gc.collect()
    logger.info(f"wikitext: all replicates written in {time.time() - t0:.1f}s")

    source_files = list(config.WIKITEXT_FILES)
    local = download_wikitext()
    man = {
        "source_files": source_files,
        "source": {
            "repo": config.WIKITEXT_REPO,
            "snapshot": snapshot_rev(local[0]),
            "column": "text",
        },
        "article_count": n_art,
        "total_cleaned_words": n_words,
        "pilot_ids": list(pilot),
        "reserved_ids": sorted(reserved),
        "replicates": rep_man,
    }
    return man, coll, note, overs


# ---------------------------------------------------------------------------
# Gutenberg
# ---------------------------------------------------------------------------
def _scan_gutenberg_file(local_path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Worker: stream one Gutenberg parquet; return eligible books + scan stats."""
    acc: list[dict[str, Any]] = []
    stats = {"books_scanned": 0, "books_bad_metadata": 0, "eligible": 0}
    n_doc = config.GUTENBERG_DOC_WORDS
    min_elig = config.GUTENBERG_MIN_BOOK_WORDS
    t0 = time.time()
    pf = pq.ParquetFile(local_path)
    for batch in pf.iter_batches(batch_size=8, columns=["TEXT", "METADATA"], use_threads=False):
        texts = batch.column("TEXT").to_pylist()
        metas = batch.column("METADATA").to_pylist()
        for text, meta in zip(texts, metas):
            stats["books_scanned"] += 1
            if meta is None or text is None:
                stats["books_bad_metadata"] += 1
                continue
            try:
                md = json.loads(meta)
                title = str(md["title"])
                text_id = int(md["text_id"])
            except (ValueError, KeyError, TypeError):
                stats["books_bad_metadata"] += 1
                continue
            words = clean(text)
            n = len(words)
            if n >= min_elig:
                start = (n - n_doc) // 2
                doc = " ".join(words[start:start + n_doc])
                acc.append({"text_id": text_id, "title": title, "n_words": n, "doc": doc})
                stats["eligible"] += 1
            del words, text
    stats["seconds"] = round(time.time() - t0, 2)
    return acc, stats


def _gutenberg_worker(arg: tuple[str, str]) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    local_path, rel_name = arg
    acc, stats = _scan_gutenberg_file(local_path)
    return rel_name, acc, stats


def dedupe_books(books: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Among equal lowercased titles keep the book with the lowest text_id."""
    best: dict[str, dict[str, Any]] = {}
    for b in books:
        key = b["title"].lower()
        prev = best.get(key)
        if prev is None or b["text_id"] < prev["text_id"]:
            best[key] = b
    return best


def _download_gutenberg(filenames: Sequence[str]) -> list[str]:
    return [hf_hub_download(repo_id=config.GUTENBERG_REPO, filename=fn, repo_type="dataset",
                        revision=config.GUTENBERG_REVISION) for fn in filenames]


def prep_gutenberg(mode: str, cfg: config.Config) -> tuple[dict[str, Any], int, str, list[tuple[str, int, int]]]:
    """Returns (corpus manifest dict, collisions, disjoint note, [(corpus, rep, split, overshoot_words)])."""
    files = _download_gutenberg(config.GUTENBERG_FILES)
    jobs = list(zip(files, config.GUTENBERG_FILES))
    t0 = time.time()
    acc: list[dict[str, Any]] = []
    total_scanned = 0
    total_bad = 0
    scanned_files = list(config.GUTENBERG_FILES)
    file_stats: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as ex:
        for rel_name, books, stats in ex.map(_gutenberg_worker, jobs):
            acc.extend(books)
            total_scanned += stats["books_scanned"]
            total_bad += stats["books_bad_metadata"]
            file_stats[rel_name] = stats
            logger.info(f"gutenberg {Path(rel_name).name}: scanned={stats['books_scanned']} eligible={stats['eligible']} "
                        f"bad_meta={stats['books_bad_metadata']} ({stats['seconds']}s)")
    logger.info(f"gutenberg: first 4 files scanned in {time.time() - t0:.1f}s; eligible before dedupe={len(acc) + 0}")

    best = dedupe_books(acc)
    eligible_before = sum(s["eligible"] for s in file_stats.values())
    spare_used = False
    spare_file = None
    if len(best) < config.GUTENBERG_MIN_ELIGIBLE:
        spare_file = config.GUTENBERG_SPARE
        local = _download_gutenberg([spare_file])[0]
        books, stats = _scan_gutenberg_file(local)
        acc.extend(books)
        total_scanned += stats["books_scanned"]
        total_bad += stats["books_bad_metadata"]
        eligible_before += stats["eligible"]
        file_stats[spare_file] = stats
        scanned_files.append(spare_file)
        spare_used = True
        best = dedupe_books(acc)
        logger.info(f"gutenberg spare used: {Path(spare_file).name} eligible={stats['eligible']} -> pool={len(best)}")
    del acc
    gc.collect()

    pool = sorted(best.values(), key=lambda b: b["text_id"])
    n_pool = len(pool)
    must(mode, "gutenberg_eligible_books", n_pool, config.GUTENBERG_MIN_ELIGIBLE,
         n_pool >= config.GUTENBERG_MIN_ELIGIBLE,
         f"books scanned={total_scanned}, eligible before title-dedupe={eligible_before}, after dedupe={n_pool}, "
         f"spare_used={spare_used}, bad_metadata={total_bad}")
    elig_words = sum(b["n_words"] for b in pool)
    title_by_id = {b["text_id"]: b["title"] for b in pool}
    book_by_id = {b["text_id"]: b for b in pool}

    random.Random(1).shuffle(pool)
    seq: list[tuple[int, int]] = []
    for b in pool:
        n_doc = b["doc"].count(" ") + 1
        if n_doc != config.GUTENBERG_DOC_WORDS:
            raise AssertionError(f"book {b['text_id']} doc has {n_doc} words != {config.GUTENBERG_DOC_WORDS}")
        seq.append((b["text_id"], n_doc))
    # pool is shuffled: seq is the walk order
    targets = (cfg.TRAIN_WORDS, cfg.DEV_WORDS, cfg.TEST_WORDS)
    reps, reserved = cut_replicates(seq, targets, len(config.REPS))

    # disjointness on BOTH text_id and lowercased title
    groups_id = [(f"r{r}.{s}", reps[r][s]) for r in range(len(reps)) for s in SPLIT_NAMES] + [("reserved", reserved)]
    groups_title = [(f"r{r}.{s}", [title_by_id[i].lower() for i in reps[r][s]]) for r in range(len(reps)) for s in SPLIT_NAMES]
    groups_title.append(("reserved", [title_by_id[i].lower() for i in reserved]))
    coll_id, note_id = disjointness(groups_id)
    coll_title, note_title = disjointness(groups_title)
    coll = coll_id + coll_title
    note = f"text_id: {note_id}; lower(title): {note_title}"

    overs: list[tuple[str, int, int]] = []
    rep_man: dict[str, Any] = {}
    n_ok = 0
    n_total = 0
    t0 = time.time()
    for r, rep in enumerate(reps):
        tr_ids = rep["train"]
        tr = [(i, book_by_id[i]["doc"]) for i in tr_ids]
        dv = [(i, book_by_id[i]["doc"]) for i in rep["dev"]]
        te = [(i, book_by_id[i]["doc"]) for i in rep["test"]]
        titles = {i: title_by_id[i] for i in tr_ids + rep["dev"] + rep["test"]}
        info = build_rep_tables(mode, "gutenberg", r, cfg, tr, dv, te, titles=titles, want_diagnostics=True)
        # gutenberg docs are exactly 10,000 words: full-mode walk must be 500/50/100 books per rep
        if mode == "full":
            got = tuple(len(rep[s]) for s in SPLIT_NAMES)
            if got != (500, 50, 100):
                raise AssertionError(f"gutenberg r{r}: expected (500,50,100) books, got {got}")
        else:
            got = tuple(len(rep[s]) for s in SPLIT_NAMES)
            exp = tuple(getattr(cfg, f"{s.upper()}_WORDS") // config.GUTENBERG_DOC_WORDS for s in SPLIT_NAMES)
            if got != exp:
                raise AssertionError(f"gutenberg r{r}: expected {exp} books, got {got}")
        for split in SPLIT_NAMES:
            tgt = getattr(cfg, f"{split.upper()}_WORDS")
            tot = info["totals"][split]["words"]
            n_total += 1
            if tot >= tgt:
                n_ok += 1
            overs.append((f"gutenberg_r{r}_{split}", tot - tgt, tgt))
        rep_man[str(r)] = {
            "ids": {s: list(rep[s]) for s in SPLIT_NAMES},
            "titles": {s: [title_by_id[i] for i in rep[s]] for s in SPLIT_NAMES},
            "totals": info["totals"],
            "train_sha256": info["train_sha256"],
            "train500k_sha256": info["train500k_sha256"],
            "files": info["files"],
            "diagnostics": info["diagnostics"],
            "seconds": info["seconds"],
        }
        logger.info(f"gutenberg r{r}: train={info['totals']['train']} dev={info['totals']['dev']} test={info['totals']['test']} "
                    f"diag={len(info['diagnostics'])}")
    del pool, book_by_id, best
    gc.collect()
    logger.info(f"gutenberg: all replicates written in {time.time() - t0:.1f}s")

    reserved_sorted = sorted(reserved)
    man = {
        "source_files": scanned_files,
        "source": {
            "repo": config.GUTENBERG_REPO,
            "snapshot": snapshot_rev(files[0]),
            "columns": ["TEXT", "METADATA"],
        },
        "spare_used": spare_used,
        "spare_file": spare_file,
        "books_scanned": total_scanned,
        "books_bad_metadata": total_bad,
        "eligible_books_before_dedupe": eligible_before,
        "eligible_books": n_pool,
        "eligible_total_cleaned_words": elig_words,
        "file_stats": file_stats,
        "reserved_ids": reserved_sorted,
        "reserved_titles": [title_by_id[i] for i in reserved_sorted],
        "replicates": rep_man,
    }
    return man, coll, note, overs


# ---------------------------------------------------------------------------
# Per-replicate tables (shared by both corpora)
# ---------------------------------------------------------------------------
def build_rep_tables(mode: str, corpus: str, r: int, cfg: config.Config,
                     train_docs: Sequence[tuple[int, str]],
                     dev_docs: Sequence[tuple[int, str]],
                     test_docs: Sequence[tuple[int, str]],
                     titles: Mapping[int, str] | None = None,
                     want_diagnostics: bool = False) -> dict[str, Any]:
    """Write the 4 counts tables + docs table for one (corpus, rep); return totals/sha/diagnostics."""
    t0 = time.time()
    need500 = cfg.TRAIN500K_WORDS
    counters: dict[str, Counter[str]] = {}

    # ---- train (document order = walk order) ----------------------------------------
    train_counter: Counter[str] = Counter()
    train_tokens = 0
    prefix: list[str] = []
    prefix_docs = 0
    for _did, s in train_docs:
        ws = s.split()
        if not ws:
            continue
        train_tokens += len(ws)
        train_counter.update(ws)
        if len(prefix) < need500:
            piece = ws[: need500 - len(prefix)]
            prefix.extend(piece)
            if piece:
                prefix_docs += 1
    if len(prefix) != need500:
        raise AssertionError(f"{corpus} r{r}: train has {train_tokens} words, fewer than train500k target {need500}")
    c500: Counter[str] = Counter(prefix)
    del prefix
    if sum(c500.values()) != need500:
        raise AssertionError(f"{corpus} r{r}: train500k token sum {sum(c500.values())} != {need500}")
    counters["train"] = train_counter
    counters["train500k"] = c500

    totals: dict[str, dict[str, int]] = {
        "train": {"docs": len(train_docs), "words": train_tokens, "types": len(train_counter)},
        "train500k": {"docs": prefix_docs, "words": need500, "types": len(c500)},
    }

    # top-5000 most frequent training words (ties alphabetical) for the diagnostic
    top5k: set[str] | None = None
    if want_diagnostics:
        top_items = sorted(train_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:5000]
        top5k = {w for w, _ in top_items}

    # ---- dev / test ----------------------------------------------------------------
    diagnostics: list[dict[str, Any]] = []
    rows_doc: list[int] = []
    rows_split: list[str] = []
    rows_word: list[str] = []
    rows_count: list[int] = []
    for split, docs in (("dev", dev_docs), ("test", test_docs)):
        counter: Counter[str] = Counter()
        for did, s in sorted(docs, key=lambda d: d[0]):
            ws = s.split()
            dc = Counter(ws)
            counter.update(dc)
            for w, c in sorted(dc.items()):
                rows_doc.append(int(did))
                rows_split.append(split)
                rows_word.append(w)
                rows_count.append(int(c))
            if want_diagnostics and split == "test" and top5k is not None:
                n_tok = len(ws)
                in_top = sum(c for w, c in dc.items() if w in top5k)
                frac = in_top / n_tok if n_tok else 0.0
                if frac < 0.5:
                    diagnostics.append({
                        "doc_id": int(did),
                        "title": (titles or {}).get(did, ""),
                        "tokens": n_tok,
                        "in_top5k": int(in_top),
                        "fraction": round(frac, 6),
                    })
        counters[split] = counter
        totals[split] = {"docs": len(docs), "words": sum(counter.values()), "types": len(counter)}

    # ---- write counts tables -------------------------------------------------------
    files: dict[str, str] = {}
    for split in ("train", "train500k", "dev", "test"):
        path = write_counts(mode, corpus, r, split, counters[split])
        files[f"counts_{split}"] = path.name
        verify_counts_file(path, counters[split])

    # ---- write docs table ------------------------------------------------------------
    docs_table = pa.Table.from_pydict({
        "doc_id": pa.array(rows_doc, type=pa.int64()),
        "split": pa.array(rows_split, type=pa.string()),
        "word": pa.array(rows_word, type=pa.string()),
        "count": pa.array(rows_count, type=pa.int64()),
    })
    docs_p = config.docs_path(mode, corpus, r)
    atomic_write_parquet(docs_table, docs_p)
    md = pq.ParquetFile(docs_p).metadata
    if md.num_rows != len(rows_doc):
        raise AssertionError(f"{docs_p.name}: {md.num_rows} rows != {len(rows_doc)}")
    files["docs"] = docs_p.name
    del rows_doc, rows_split, rows_word, rows_count, docs_table, top5k

    train_sha = table_sha256(train_counter)
    sha500 = table_sha256(c500)
    # re-verify the sha from what is actually on disk
    for split, sha in (("train", train_sha), ("train500k", sha500)):
        tbl = pq.read_table(config.counts_path(mode, corpus, r, split))
        h = hashlib.sha256()
        for w, c in zip(tbl.column("word").to_pylist(), tbl.column("count").to_pylist()):
            h.update(f"{w}\t{c}\n".encode("utf-8"))
        if h.hexdigest() != sha:
            raise AssertionError(f"{corpus} r{r} {split}: on-disk sha mismatch")

    seconds = round(time.time() - t0, 2)
    logger.info(f"{corpus} r{r}: tables written in {seconds}s; train types={len(train_counter)}")
    return {
        "totals": totals,
        "train_sha256": train_sha,
        "train500k_sha256": sha500,
        "files": files,
        "diagnostics": diagnostics,
        "seconds": seconds,
    }


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def run(mode: str) -> dict[str, Any]:
    """Run data preparation for mode ('full' or 'test'); returns the manifest dict."""
    cfg = config.get_config(mode)
    p = config.paths(mode)
    p.ensure("DATA", "RES", "LOGS")
    t_all = time.time()
    logger.info(f"prep_data start: mode={mode}, targets train/dev/test/train500k = "
                f"{cfg.TRAIN_WORDS}/{cfg.DEV_WORDS}/{cfg.TEST_WORDS}/{cfg.TRAIN500K_WORDS}")

    wiki_man, coll_w, note_w, overs_w = prep_wikitext(mode, cfg)
    gut_man, coll_g, note_g, overs_g = prep_gutenberg(mode, cfg)

    all_overs = overs_w + overs_g
    n_total = len(all_overs)
    n_ok = sum(1 for _, ov, _ in all_overs if ov >= 0)
    min_ov = min(ov for _, ov, _ in all_overs)
    max_ov = max(ov for _, ov, _ in all_overs)
    must(mode, "replicate_targets_met", n_ok, n_total, n_ok == n_total,
         f"{n_ok}/{n_total} (corpus, rep, split) word targets met; overshoot min={min_ov} max={max_ov} words")

    # train500k exactness: every (corpus, rep) has exactly TRAIN500K_WORDS tokens
    n_exact = 0
    n_rt = 0
    for corpus_man in (wiki_man, gut_man):
        for rep_info in corpus_man["replicates"].values():
            n_rt += 1
            if rep_info["totals"]["train500k"]["words"] == cfg.TRAIN500K_WORDS:
                n_exact += 1
    must(mode, "train500k_exact", n_exact, n_rt, n_exact == n_rt,
         f"first {cfg.TRAIN500K_WORDS} training words in document order for every (corpus, rep)")

    coll = coll_w + coll_g
    must(mode, "pairwise_disjointness", coll, 0, coll == 0,
         f"wikitext ids: {note_w} | gutenberg text_id and lower(title): {note_g}")

    manifest = {
        "schema": "data_manifest_v1",
        "mode": mode,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "targets": {"train": cfg.TRAIN_WORDS, "dev": cfg.DEV_WORDS, "test": cfg.TEST_WORDS,
                    "train500k": cfg.TRAIN500K_WORDS},
        "versions": config.library_versions(),
        "corpora": {"wikitext": wiki_man, "gutenberg": gut_man},
    }
    config.atomic_write_json(config.manifest_path(mode), manifest)
    logger.info(f"manifest written: {config.manifest_path(mode).name} ({config.manifest_path(mode).stat().st_size} bytes)")
    logger.info(f"prep_data done in {time.time() - t_all:.1f}s; checks: "
                + ", ".join(f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in config.read_checks(mode).items()
                            if k in {"wikitext_article_count", "wikitext_word_count", "wikitext_rest_size",
                                     "gutenberg_eligible_books", "pairwise_disjointness", "replicate_targets_met",
                                     "train500k_exact"}))
    return manifest


@logger.catch(reraise=True)
def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare WikiText-103 and Gutenberg data tables.")
    ap.add_argument("--mode", required=True, choices=config.MODES)
    args = ap.parse_args()
    config.setup_logging(args.mode, "prep_data")
    run(args.mode)


if __name__ == "__main__":
    main()
