#!/usr/bin/env python3
"""prep_data.py -- build per-document word count tables for the wikitext and gutenberg corpora.

Usage (from the directory holding this file):
    .venv/bin/python prep_data.py

Outputs (under <script_dir>/data):
    doc_counts_{corpus}_r{r}.parquet   zstd; rows: corpus, replicate, split, doc_id, word, count
    doc_ids.json                       document ids per corpus/replicate/split, wikitext pilot & unused ids
    hashes.json                        sha256 of the full training word-count table per corpus/replicate
    data_summary.json                  counts, vocab sizes and the gutenberg 'the' diagnostic

Rules implemented (see README.md):
  clean(text): lowercase; replace literal '@-@', '@,@', '@.@' by a space; re.findall('[a-z]+', t);
               drop words with len > 30.
  wikitext:   wikitext-103-raw-v1 train parquet (2 shards, row = one line, file order).
               An article starts at a row whose stripped text matches ^= ([^=]+) =$ (the heading row
               belongs to that article); rows before the first heading are ignored.
               Article word list = clean() of its rows concatenated.
  gutenberg:  sedthh/gutenberg_english, first 4 parquet shards (+ 5th shard only if the 4 give
               fewer than the 3250 books needed). Streamed in batches of 32 rows (TEXT, METADATA).
               words = clean(TEXT); keep if N=len(words) >= 20000; document = words[s:s+10000],
               s = (N-10000)//2; only the Counter of the document is kept.
               Dedup by lowercased stripped title (missing/empty title is unique), lowest int(text_id)
               kept; sort by int(text_id); random.Random(1).shuffle; cut 5 replicates consecutively
               with the same word targets as wikitext (5M train / 0.5M dev / 1M test -> 500/50/100 books).
"""
from __future__ import annotations

import gc
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import psutil
from huggingface_hub import hf_hub_download
from loguru import logger

# --------------------------------------------------------------------------- paths
W = Path(__file__).resolve().parent
DATA = W / "data"
LOGS = W / "logs"
DATA.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")
logger.add(LOGS / "prep_data.log", level="DEBUG",
           format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}", mode="w")

# --------------------------------------------------------------------------- constants
N_WIKI_ARTICLES_EXPECTED = 29443
N_WIKI_WORDS_EXPECTED = 83681267
SPLITS = (("train", 5_000_000), ("dev", 500_000), ("test", 1_000_000))
N_REPLICATES = 5

WIKI_REPO = "Salesforce/wikitext"
WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"  # revision used for the reported results
WIKI_FILES = [
    "wikitext-103-raw-v1/train-00000-of-00002.parquet",
    "wikitext-103-raw-v1/train-00001-of-00002.parquet",
]

GUT_REPO = "sedthh/gutenberg_english"
GUT_REVISION = "28973b04f28fd7be4a6186a042bc26159d4366ca"  # revision used for the reported results
GUT_FILES = [
    "data/train-00000-of-00037-f5fce855b93d2d02.parquet",
    "data/train-00001-of-00037-9f227d74fc154ce9.parquet",
    "data/train-00002-of-00037-bea1b37be317e1da.parquet",
    "data/train-00003-of-00037-04e66b9f8137658b.parquet",
]
GUT_EXTRA_FILE = "data/train-00004-of-00037-f6c07110175b63c4.parquet"
GUT_MIN_WORDS = 20_000
GUT_DOC_LEN = 10_000

WORDS_RE = re.compile(r"[a-z]+")
WIKI_HEADING_RE = re.compile(r"^= ([^=]+) =$")

DOC_COUNTS_SCHEMA = pa.schema([
    pa.field("corpus", pa.string()),
    pa.field("replicate", pa.int8()),
    pa.field("split", pa.string()),
    pa.field("doc_id", pa.int32()),
    pa.field("word", pa.string()),
    pa.field("count", pa.int32()),
])

FLUSH_ROWS = 262_144


def clean(text: str) -> list[str]:
    """lowercase; @-@/@,@/@.@ -> ' '; re.findall('[a-z]+'); drop words with len > 30."""
    t = text.lower().replace("@-@", " ").replace("@,@", " ").replace("@.@", " ")
    return [w for w in WORDS_RE.findall(t) if len(w) <= 30]


def log_mem(tag: str) -> None:
    rss = psutil.Process().memory_info().rss / 2**30
    logger.info(f"[mem] {tag}: rss={rss:.2f} GiB")


# --------------------------------------------------------------------------- parquet writing
class DocCountWriter:
    """Incrementally writes doc_counts rows for one (corpus, replicate) file (zstd parquet)."""

    def __init__(self, path: Path, corpus: str, replicate: int):
        self.path = path
        self.corpus = corpus
        self.replicate = int(replicate)
        self.writer = pq.ParquetWriter(str(path), DOC_COUNTS_SCHEMA, compression="zstd",
                                       use_dictionary=["corpus", "split", "word"])
        self._words: list[str] = []
        self._docs: list[int] = []
        self._splits: list[str] = []
        self._counts: list[int] = []
        self.n_rows = 0

    def add_doc(self, doc_id: int, split: str, counter: Counter) -> None:
        # deterministic row order inside a document: alphabetical by word
        for w, c in sorted(counter.items()):
            self._words.append(w)
            self._docs.append(int(doc_id))
            self._splits.append(split)
            self._counts.append(int(c))
        if len(self._words) >= FLUSH_ROWS:
            self.flush()

    def flush(self) -> None:
        n = len(self._words)
        if n == 0:
            return
        arrays = [
            pa.array([self.corpus] * n, type=pa.string()),
            pa.array(np.full(n, self.replicate, dtype=np.int8), type=pa.int8()),
            pa.array(self._splits, type=pa.string()),
            pa.array(np.asarray(self._docs, dtype=np.int32), type=pa.int32()),
            pa.array(self._words, type=pa.string()),
            pa.array(np.asarray(self._counts, dtype=np.int32), type=pa.int32()),
        ]
        tbl = pa.Table.from_arrays(arrays, schema=DOC_COUNTS_SCHEMA)
        self.writer.write_table(tbl, row_group_size=n)
        self.n_rows += n
        self._words.clear()
        self._docs.clear()
        self._splits.clear()
        self._counts.clear()

    def close(self) -> None:
        self.flush()
        self.writer.close()
        logger.info(f"wrote {self.path.name}: {self.n_rows:,} rows")


# --------------------------------------------------------------------------- wikitext
def iter_wikitext_articles(paths: list[str]):
    """Yield (article_id, cleaned word list) in file order.

    A new article starts at each row whose stripped text matches ^= ([^=]+) =$; the
    heading row belongs to the new article. Rows before the first heading are ignored.
    """
    art_id = -1
    started = False
    words: list[str] = []
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=32_768, columns=["text"]):
            for raw in batch.column("text").to_pylist():
                raw = raw or ""
                if WIKI_HEADING_RE.match(raw.strip()):
                    if started:
                        yield art_id, words
                    art_id = art_id + 1 if started else 0
                    started = True
                    words = clean(raw)          # heading row belongs to the new article
                elif started:
                    words.extend(clean(raw))
    if started:
        yield art_id, words


def cut_consecutive(items: list, weights: list[int], splits=SPLITS, n_reps=N_REPLICATES):
    """Walk `items` with one pointer; for each rep take whole items until each split target is met.

    Returns (reps, unused_ids, assign) where reps[r][split] = list of item ids taken,
    unused_ids = remaining ids, and assign[item_id] = (r, split_index) or (-1, -1).
    """
    ptr = 0
    reps = []
    assign = {}
    for r in range(n_reps):
        rep = {}
        for si, (split, target) in enumerate(splits):
            taken = []
            total = 0
            while total < target:
                if ptr >= len(items):
                    raise RuntimeError(
                        f"ran out of items at replicate {r} split {split}: "
                        f"needed >{target:,} words, only {len(items)} items available")
                item = items[ptr]
                ptr += 1
                taken.append(item)
                total += weights[item]
            rep[split] = taken
            for item in taken:
                assign[item] = (r, si)
        reps.append(rep)
    unused = items[ptr:]
    return reps, unused, assign


def prepare_wikitext(wiki_paths: list[str]) -> dict:
    logger.info("=== wikitext ===")
    t0 = time.time()

    # ---- pass 1: article word counts (two passes keep memory low; no per-article Counters held)
    counts: list[int] = []
    for aid, words in iter_wikitext_articles(wiki_paths):
        if aid != len(counts):
            raise AssertionError(f"article ids not consecutive: got {aid}, expected {len(counts)}")
        counts.append(len(words))
        if len(counts) % 5000 == 0:
            logger.info(f"wikitext pass 1: {len(counts)} articles, {sum(counts):,} words, {time.time()-t0:.1f}s")
    n_articles = len(counts)
    total_words = sum(counts)
    logger.info(f"wikitext pass 1 done: n_articles={n_articles} total_words={total_words:,} "
                f"({time.time()-t0:.1f}s)")
    logger.info(f"expected: n_articles={N_WIKI_ARTICLES_EXPECTED} total_words={N_WIKI_WORDS_EXPECTED:,}")
    if n_articles != N_WIKI_ARTICLES_EXPECTED or total_words != N_WIKI_WORDS_EXPECTED:
        logger.error(f"WIKITEXT ASSERTION FAILED: n_articles={n_articles} total_words={total_words} "
                     f"(expected {N_WIKI_ARTICLES_EXPECTED} / {N_WIKI_WORDS_EXPECTED}). Stopping.")
        raise AssertionError("wikitext article/word count assertion failed")
    assert n_articles == N_WIKI_ARTICLES_EXPECTED
    assert total_words == N_WIKI_WORDS_EXPECTED
    zero_word_ids = [i for i, c in enumerate(counts) if c == 0]
    logger.info(f"wikitext: {len(zero_word_ids)} articles have zero cleaned words: {zero_word_ids}")
    log_mem("after wikitext pass 1")

    # ---- id splits
    ids = list(range(n_articles))
    random.Random(0).shuffle(ids)
    pilot = ids[0::3][:2103] + ids[1::3][:2179] + ids[2::3][:2127]
    rest = sorted(set(range(n_articles)) - set(pilot))
    assert len(rest) == 23034, len(rest)
    random.Random(1).shuffle(rest)

    reps, unused, assign = cut_consecutive(rest, counts)
    logger.info(f"wikitext cut: pilot={len(pilot)} unused={len(unused)} "
                f"reps={[sum(len(rep[s]) for s, _ in SPLITS) for rep in reps]}")

    # ---- disjointness assertions
    seen = set(pilot)
    assert len(seen) == len(pilot) == 6409
    for r, rep in enumerate(reps):
        for split, _ in SPLITS:
            st = set(rep[split])
            assert len(st) == len(rep[split]), f"duplicate id within rep {r} {split}"
            assert st.isdisjoint(seen), f"overlap rep {r} {split}"
            seen |= st
    assert set(unused).isdisjoint(seen)
    assert len(unused) == len(set(unused))
    assert seen | set(unused) == set(range(n_articles))
    assert len(seen) + len(unused) == n_articles
    logger.info("wikitext disjointness assertions passed")

    doc_ids_wiki = {str(r): {split: rep[split] for split, _ in SPLITS} for r, rep in enumerate(reps)}
    zero_by_rep_split = {
        str(r): {split: [aid for aid in rep[split] if counts[aid] == 0] for split, _ in SPLITS}
        for r, rep in enumerate(reps)
    }
    assign_rep = np.full(n_articles, -1, dtype=np.int8)
    assign_split = np.full(n_articles, -1, dtype=np.int8)
    for aid, (r, si) in assign.items():
        assign_rep[aid] = r
        assign_split[aid] = si

    # ---- pass 2: per-article Counters -> parquet + stats + full_train counters
    writers = {r: DocCountWriter(DATA / f"doc_counts_wikitext_r{r}.parquet", "wikitext", r)
               for r in range(N_REPLICATES)}
    vocab = {(r, s): Counter() for r in range(N_REPLICATES) for s, _ in SPLITS}
    stats = {str(r): {s: {"n_docs": 0, "n_docs_nonempty": 0, "n_words": 0} for s, _ in SPLITS}
             for r in range(N_REPLICATES)}
    t1 = time.time()
    n_seen = 0
    for aid, words in iter_wikitext_articles(wiki_paths):
        n_seen += 1
        r = int(assign_rep[aid])
        if r < 0:
            continue                     # pilot / unused: nothing computed on the text
        si = int(assign_split[aid])
        split = SPLITS[si][0]
        c = Counter(words)
        writers[r].add_doc(aid, split, c)
        st = stats[str(r)][split]
        st["n_docs"] += 1
        if words:
            st["n_docs_nonempty"] += 1
        st["n_words"] += len(words)
        vocab[(r, split)].update(c)
        if n_seen % 5000 == 0:
            logger.info(f"wikitext pass 2: {n_seen}/{n_articles} articles, {time.time()-t1:.1f}s")
    assert n_seen == n_articles, n_seen
    for w in writers.values():
        w.close()
    logger.info(f"wikitext pass 2 done in {time.time()-t1:.1f}s")
    log_mem("after wikitext pass 2")

    for r in range(N_REPLICATES):
        for split, _ in SPLITS:
            stats[str(r)][split]["n_types"] = len(vocab[(r, split)])
    hashes_wiki = {str(r): hash_counter(vocab[(r, "train")]) for r in range(N_REPLICATES)}

    summary_wiki = {
        "n_articles": n_articles,
        "total_words": total_words,
        "n_pilot_articles": len(pilot),
        "n_pilot_words": sum(counts[i] for i in pilot),
        "n_unused_articles": len(unused),
        "n_unused_words": sum(counts[i] for i in unused),
        "n_zero_word_articles": len(zero_word_ids),
        "n_zero_word_article_ids": zero_word_ids,
        "zero_word_articles_by_rep_split": zero_by_rep_split,
        "replicates": stats,
    }
    logger.info(f"wikitext all done in {time.time()-t0:.1f}s")
    return {
        "doc_ids": doc_ids_wiki,
        "hashes": hashes_wiki,
        "summary": summary_wiki,
        "pilot": pilot,
        "unused": unused,
    }


def hash_counter(counter: Counter) -> str:
    payload = "".join(f"{w}\t{c}\n" for w, c in sorted(counter.items()))
    return hashlib.sha256(payload.encode()).hexdigest()


# --------------------------------------------------------------------------- gutenberg
def load_gutenberg_file(path: str) -> tuple[list[dict], dict]:
    """Stream one parquet shard in batches of 32 rows; return kept books (counters only)."""
    t0 = time.time()
    pf = pq.ParquetFile(path)
    books: list[dict] = []
    n_rows = 0
    n_none_text = 0
    n_bad_meta = 0
    for batch in pf.iter_batches(batch_size=32, columns=["TEXT", "METADATA"]):
        texts = batch.column("TEXT").to_pylist()
        metas = batch.column("METADATA").to_pylist()
        for text, meta in zip(texts, metas):
            n_rows += 1
            if text is None:
                n_none_text += 1
                continue
            words = clean(text)
            N = len(words)
            if N < GUT_MIN_WORDS:
                continue
            s = (N - GUT_DOC_LEN) // 2
            doc = words[s:s + GUT_DOC_LEN]
            # intern word strings so the ~4k Counters share one string object per word
            c = Counter(sys.intern(w) for w in doc)
            try:
                m = json.loads(meta) if meta is not None else {}
            except Exception:
                n_bad_meta += 1
                m = {}
            text_id = m.get("text_id")
            title = m.get("title")
            if text_id is None:
                n_bad_meta += 1
                continue
            books.append({
                "text_id": int(text_id),
                "title": title if isinstance(title, str) else "",
                "counter": c,
                "N": N,
            })
    info = {"path": "/".join(Path(path).parts[-2:]), "n_rows": n_rows, "n_kept": len(books),
            "n_none_text": n_none_text, "n_bad_meta": n_bad_meta,
            "sec": round(time.time() - t0, 1)}
    logger.info(f"gutenberg {Path(path).name}: rows={n_rows} kept={len(books)} "
                f"none_text={n_none_text} bad_meta={n_bad_meta} ({info['sec']}s)")
    return books, info


def dedup_gutenberg(books: list[dict]) -> list[dict]:
    """Dedup by lowercased stripped title; missing/empty title is unique; keep lowest int(text_id)."""
    best: dict = {}
    n_untitled = 0
    for b in books:
        key = b["title"].strip().lower()
        if key == "":
            best[("__untitled__", n_untitled)] = b
            n_untitled += 1
        else:
            prev = best.get(key)
            if prev is None or b["text_id"] < prev["text_id"]:
                best[key] = b
    kept = list(best.values())
    kept.sort(key=lambda b: b["text_id"])
    return kept


def docs_needed_for_targets(splits=SPLITS, n_reps=N_REPLICATES, doc_len=GUT_DOC_LEN) -> int:
    """Number of fixed-length documents the consecutive walk consumes (500/50/100 per rep)."""
    ptr = 0
    for _ in range(n_reps):
        for _, target in splits:
            total = 0
            while total < target:
                total += doc_len
                ptr += 1
    return ptr


def cut_gutenberg(ordered_books: list[dict], splits=SPLITS, n_reps=N_REPLICATES):
    """Consecutive walk with word targets (document weight = sum of its Counter values)."""
    ptr = 0
    reps = []
    for r in range(n_reps):
        rep = {}
        for split, target in splits:
            taken = []
            total = 0
            while total < target:
                if ptr >= len(ordered_books):
                    return None, None
                b = ordered_books[ptr]
                ptr += 1
                taken.append(b)
                total += sum(b["counter"].values())
            rep[split] = taken
        reps.append(rep)
    return reps, ordered_books[ptr:]


def prepare_gutenberg() -> dict:
    logger.info("=== gutenberg ===")
    t0 = time.time()
    needed = docs_needed_for_targets()
    logger.info(f"gutenberg: books needed for 5 replicates = {needed}")

    used_file_names = list(GUT_FILES)
    all_books: list[dict] = []
    file_infos = []
    for name in GUT_FILES:
        path = hf_hub_download(GUT_REPO, name, repo_type="dataset", revision=GUT_REVISION)
        books, info = load_gutenberg_file(path)
        file_infos.append(info)
        all_books.extend(books)
        log_mem(f"after gutenberg {Path(name).name}")

    books_before_dedup = len(all_books)
    kept = dedup_gutenberg(all_books)
    logger.info(f"gutenberg: before dedup={books_before_dedup} after dedup={len(kept)}")
    if len(kept) < needed:
        logger.info(f"four files give {len(kept)} deduped books < {needed} needed -> loading 5th shard")
        path = hf_hub_download(GUT_REPO, GUT_EXTRA_FILE, repo_type="dataset", revision=GUT_REVISION)
        books, info = load_gutenberg_file(path)
        file_infos.append(info)
        used_file_names.append(GUT_EXTRA_FILE)
        all_books.extend(books)
        books_before_dedup = len(all_books)
        kept = dedup_gutenberg(all_books)
        logger.info(f"gutenberg (+extra): before dedup={books_before_dedup} after dedup={len(kept)}")
        log_mem("after gutenberg extra shard")
    assert len(kept) >= needed, f"still too few books: {len(kept)} < {needed}"

    # check text_id uniqueness among kept books (diagnostic only)
    tids = [b["text_id"] for b in kept]
    n_dup_tid = len(tids) - len(set(tids))
    if n_dup_tid:
        logger.warning(f"gutenberg: {n_dup_tid} duplicate text_id values among deduped books")
    # dict of counters for keeping only what is needed: text_id -> book
    rng = random.Random(1)
    rng.shuffle(kept)
    reps, unused = cut_gutenberg(kept)
    assert reps is not None, "not enough books after shuffle cut (should not happen)"
    n_unused = len(unused)
    logger.info(f"gutenberg cut: used={sum(len(rep[s]) for rep in reps for s, _ in SPLITS)} "
                f"unused={n_unused}")

    # free counters of unused books ("unused files and books are not touched")
    for b in unused:
        b["counter"] = None
    del unused
    del all_books
    gc.collect()

    doc_ids_gut = {str(r): {split: [b["text_id"] for b in rep[split]] for split, _ in SPLITS}
                   for r, rep in enumerate(reps)}

    # disjointness / word target checks
    seen = set()
    for r, rep in enumerate(reps):
        for split, target in SPLITS:
            ids = doc_ids_gut[str(r)][split]
            assert len(set(ids)) == len(ids), f"duplicate doc id rep {r} {split}"
            assert seen.isdisjoint(ids), f"overlap rep {r} {split}"
            seen |= set(ids)
            wsum = sum(sum(b["counter"].values()) for b in rep[split])
            assert wsum >= target, (r, split, wsum, target)
            if split == "train":
                assert wsum - GUT_DOC_LEN < target, "train overshoot unexpected"
    logger.info("gutenberg disjointness and target assertions passed")

    # write parquet + stats + hash counters + 'the' diagnostic
    writers = {r: DocCountWriter(DATA / f"doc_counts_gutenberg_r{r}.parquet", "gutenberg", r)
               for r in range(N_REPLICATES)}
    vocab = {(r, s): Counter() for r in range(N_REPLICATES) for s, _ in SPLITS}
    stats = {str(r): {s: {"n_docs": 0, "n_docs_nonempty": 0, "n_words": 0} for s, _ in SPLITS}
             for r in range(N_REPLICATES)}
    the_low = {str(r): 0 for r in range(N_REPLICATES)}
    the_low_overall = 0
    the_total = {str(r): 0 for r in range(N_REPLICATES)}
    the_total_overall = 0
    t1 = time.time()
    for r, rep in enumerate(reps):
        for split, _ in SPLITS:
            for b in rep[split]:
                c = b["counter"]
                tid = b["text_id"]
                writers[r].add_doc(tid, split, c)
                st = stats[str(r)][split]
                st["n_docs"] += 1
                if len(c) > 0:
                    st["n_docs_nonempty"] += 1
                st["n_words"] += sum(c.values())
                vocab[(r, split)].update(c)
                # diagnostic only (never filters): 'the' share < 2% of the document's tokens
                ntok = sum(c.values())
                share_the = c.get("the", 0) / ntok
                the_total[str(r)] += 1
                the_total_overall += 1
                if share_the < 0.02:
                    the_low[str(r)] += 1
                    the_low_overall += 1
        logger.info(f"gutenberg replicate {r} written ({time.time()-t1:.1f}s)")
    for w in writers.values():
        w.close()
    for r in range(N_REPLICATES):
        for split, _ in SPLITS:
            stats[str(r)][split]["n_types"] = len(vocab[(r, split)])
    hashes_gut = {str(r): hash_counter(vocab[(r, "train")]) for r in range(N_REPLICATES)}
    log_mem("after gutenberg write")

    the_diag = {
        "threshold": 0.02,
        "definition": "number of used documents (train+dev+test) whose 'the' count is < 2% of the document's tokens (10000 tokens per document)",
        "per_replicate": {
            str(r): {"n_docs_used": the_total[str(r)], "n_the_lt_2pct": the_low[str(r)],
                     "share": the_low[str(r)] / the_total[str(r)]}
            for r in range(N_REPLICATES)
        },
        "overall": {"n_docs_used": the_total_overall, "n_the_lt_2pct": the_low_overall,
                    "share": the_low_overall / the_total_overall},
    }

    summary_gut = {
        "files_used": used_file_names,
        "extra_file_used": len(used_file_names) > len(GUT_FILES),
        "per_file": file_infos,
        "books_before_dedup": books_before_dedup,
        "books_after_dedup": len(kept),
        "books_used": sum(len(rep[s]) for rep in reps for s, _ in SPLITS),
        "books_unused": n_unused,
        "n_duplicate_text_ids": n_dup_tid,
        "replicates": stats,
        "the_lt_2pct": the_diag,
    }
    logger.info(f"gutenberg all done in {time.time()-t0:.1f}s")
    return {"doc_ids": doc_ids_gut, "hashes": hashes_gut, "summary": summary_gut}


# --------------------------------------------------------------------------- main
def main() -> None:
    t_all = time.time()
    logger.info(f"prep_data.py start; workspace={W}")

    logger.info("resolving wikitext files")
    wiki_paths = [hf_hub_download(WIKI_REPO, f, repo_type="dataset", revision=WIKI_REVISION) for f in WIKI_FILES]
    for p in wiki_paths:
        logger.info(f"  {p}")
    log_mem("after wikitext download")

    wt = prepare_wikitext(wiki_paths)
    gt = prepare_gutenberg()

    # ---- doc_ids.json
    doc_ids = {
        "wikitext": wt["doc_ids"],
        "gutenberg": gt["doc_ids"],
        "wikitext_pilot": wt["pilot"],
        "wikitext_unused": wt["unused"],
    }
    with open(DATA / "doc_ids.json", "w", encoding="utf-8") as f:
        json.dump(doc_ids, f)
    logger.info(f"wrote doc_ids.json ({len(doc_ids['wikitext_pilot'])} pilot ids, "
                f"{len(doc_ids['wikitext_unused'])} unused ids)")

    # ---- hashes.json
    hashes = {
        "wikitext": wt["hashes"],
        "gutenberg": gt["hashes"],
    }
    with open(DATA / "hashes.json", "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=0)
    logger.info("wrote hashes.json")

    # ---- data_summary.json
    data_summary = {
        "wikitext": wt["summary"],
        "gutenberg": gt["summary"],
    }
    with open(DATA / "data_summary.json", "w", encoding="utf-8") as f:
        json.dump(data_summary, f, indent=2)
    logger.info("wrote data_summary.json")

    logger.info(f"ALL DONE in {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
