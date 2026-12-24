#!/usr/bin/env python3
"""Data preparation (docs/plan.md section 2; table formats in docs/interfaces.md).

Usage:
    .venv/bin/python prep.py wikitext
    .venv/bin/python prep.py gutenberg

Each call writes data/<corpus>/rep<r>/ and merges its part into results/data_manifest.json.
The wikitext call also writes data/codecheck/ and data/smoke/ (round-1 replicate 0).
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from loguru import logger

from download import GUT_FILES, GUT_REPO, GUT_REV, WIKI_FILES, WIKI_REPO, WIKI_REV

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MANIFEST = ROOT / "results" / "data_manifest.json"
SPLITS = ("train", "dev", "test")
TARGETS = (5_000_000, 500_000, 1_000_000)
N_REPS = 5
MIN_TEST_TARGET = 600_000
TEST_STEP = 1_000
ROUND1_SHA = "09680be70dca1c8830fce5119e009dc2ecb77a3e3e5c5f1434447c18a7a490cb"
HEADING = re.compile(r"^= ([^=]+) =$")
WORD = re.compile("[a-z]+")
SMOKE_WORDS = 100_000
GUT_DOC_WORDS = 10_000
GUT_MIN_WORDS = 20_000
GUT_NEW_TARGET = 2_556

# A document is stored as its cleaned words joined by single spaces (compact in memory).
Docs = dict[int, str]
Rep = dict[str, list[int]]


def clean(text: str) -> list[str]:
    """Lower-case, undo WikiText's '@x@' tokens and keep runs of a-z of at most 30 letters."""
    text = text.lower().replace("@-@", " ").replace("@,@", " ").replace("@.@", " ")
    return [w for w in WORD.findall(text) if len(w) <= 30]


def n_words(doc: str) -> int:
    return doc.count(" ") + 1 if doc else 0


def cut(seq: list[tuple[int, int]], targets: tuple[int, int, int], reps: int) -> tuple[list[Rep], list[int]]:
    """Walk seq of (id, n_words) once, filling train/dev/test of each replicate with whole documents.

    Returns the complete replicates and the ids of the unused tail (which includes the
    documents of an incomplete replicate).
    """
    out: list[Rep] = []
    pos = 0
    for _ in range(reps):
        start = pos
        rep: Rep = {}
        for split, target in zip(SPLITS, targets):
            ids: list[int] = []
            total = 0
            while total < target and pos < len(seq):
                ids.append(seq[pos][0])
                total += seq[pos][1]
                pos += 1
            if total < target:
                return out, [i for i, _ in seq[start:]]
            rep[split] = ids
        out.append(rep)
    return out, [i for i, _ in seq[pos:]]


class Manifest:
    """One corpus' part of results/data_manifest.json, plus its assertion log."""

    def __init__(self, corpus: str):
        self.corpus = corpus
        self.info: dict[str, Any] = {}
        self.assertions: list[dict[str, Any]] = []

    def save(self) -> None:
        full = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
        others = [a for a in full.get("assertions", []) if a["corpus"] != self.corpus]
        full["assertions"] = others + self.assertions
        full[self.corpus] = self.info
        write_json(MANIFEST, full, indent=1)

    def check(self, name: str, value: Any, expected: Any) -> None:
        """Record an assertion; on failure save the manifest and stop."""
        ok = value == expected
        self.assertions.append(
            {"corpus": self.corpus, "name": name, "value": value, "expected": expected, "pass": ok}
        )
        logger.log("INFO" if ok else "ERROR", f"assert {name}: {'PASS' if ok else 'FAIL'} value={value} expected={expected}")
        if not ok:
            self.save()
            raise AssertionError(f"{name}: got {value!r}, expected {expected!r}")


def write_json(path: Path, obj: Any, indent: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent))
    os.replace(tmp, path)


def write_parquet(path: Path, columns: dict[str, pa.Array]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(pa.table(columns), tmp)
    os.replace(tmp, path)


def count_words(docs: Docs, ids: Iterable[int]) -> Counter:
    counter: Counter = Counter()
    for i in ids:
        counter.update(docs[i].split())
    return counter


def sha_counts(counter: Counter) -> str:
    return hashlib.sha256("".join(f"{w}\t{c}\n" for w, c in sorted(counter.items())).encode()).hexdigest()


def write_counts(path: Path, counter: Counter) -> None:
    words = sorted(counter)
    write_parquet(path, {"word": pa.array(words, pa.string()), "count": pa.array([counter[w] for w in words], pa.int64())})


def write_rep(out: Path, docs: Docs, rep: Rep, train_words: int | None = None) -> dict[str, Any]:
    """Write one replicate directory and return its summary.

    With train_words, training is cut to the first train_words words in document order.
    """
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    doc_ids = {s: list(rep[s]) for s in SPLITS}
    for split in SPLITS:
        if split == "train" and train_words is not None:
            counter: Counter = Counter()
            used: list[int] = []
            left = train_words
            for i in rep[split]:
                if left <= 0:
                    break
                words = docs[i].split()[:left]
                counter.update(words)
                left -= len(words)
                used.append(i)
            doc_ids[split] = used
        else:
            counter = count_words(docs, rep[split])
        write_counts(out / f"{split}_counts.parquet", counter)
        summary[split] = {"documents": len(doc_ids[split]), "words": sum(counter.values()), "types": len(counter)}
        if split == "train":
            summary["train_sha256"] = sha_counts(counter)

    ids_col: list[int] = []
    word_col: list[str] = []
    count_col: list[int] = []
    for i in sorted(rep["test"]):
        for word, c in sorted(Counter(docs[i].split()).items()):
            ids_col.append(i)
            word_col.append(word)
            count_col.append(c)
    write_parquet(out / "test_docs.parquet", {
        "doc_id": pa.array(ids_col, pa.int64()),
        "word": pa.array(word_col, pa.string()),
        "count": pa.array(count_col, pa.int64()),
    })
    write_json(out / "doc_ids.json", doc_ids)
    logger.info(f"wrote {out.relative_to(ROOT)}: {summary}")
    return summary


def check_disjoint(man: Manifest, reps: list[Rep], forbidden: set[int], forbidden_name: str) -> None:
    """Within and across replicates no document is used twice, and none is a forbidden one."""
    used = [i for rep in reps for s in SPLITS for i in rep[s]]
    man.check("confirmation_splits_disjoint_duplicate_ids", len(used) - len(set(used)), 0)
    man.check(f"confirmation_overlap_with_{forbidden_name}", len(set(used) & forbidden), 0)


def local_path(repo: str, rev: str, name: str) -> str:
    """Path in the HF cache; downloads (or resumes) the file if it is not there yet."""
    return hf_hub_download(repo, name, repo_type="dataset", revision=rev)


# ---------------------------------------------------------------- WikiText

def read_wikitext() -> list[str]:
    """Return the cleaned articles in file order."""
    articles: list[str] = []
    current: list[str] | None = None
    for name in WIKI_FILES:
        logger.info(f"reading {name}")
        pf = pq.ParquetFile(local_path(WIKI_REPO, WIKI_REV, name))
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            for row in batch.column(0).to_pylist():
                if row is None:
                    continue
                if HEADING.match(row.strip()):
                    if current is not None:
                        articles.append(" ".join(current))
                    current = []
                if current is not None:
                    current.extend(clean(row))
    if current is not None:
        articles.append(" ".join(current))
    return articles


def prep_wikitext() -> None:
    man = Manifest("wikitext")
    docs: Docs = dict(enumerate(read_wikitext()))
    lengths = {i: n_words(d) for i, d in docs.items()}
    man.check("articles", len(docs), 29_443)
    man.check("words", sum(lengths.values()), 83_681_267)

    ids = list(range(29_443))
    random.Random(0).shuffle(ids)
    pilot = ids[0::3][:2103] + ids[1::3][:2179] + ids[2::3][:2127]
    rest = sorted(set(range(29_443)) - set(pilot))
    man.check("non_pilot_articles", len(rest), 23_034)
    random.Random(1).shuffle(rest)
    round1, reserved = cut([(i, lengths[i]) for i in rest], TARGETS, N_REPS)
    reserved = sorted(reserved)
    man.check("round1_replicates", len(round1), N_REPS)
    man.check("reserved_count", len(reserved), 11_665)
    man.check("reserved_first10", reserved[:10], [1, 3, 4, 8, 13, 16, 19, 20, 22, 24])
    man.check("reserved_last5", reserved[-5:], [29430, 29433, 29434, 29438, 29442])

    r0 = round1[0]
    expected = {"train": (1743, 5_003_582, 107_799), "dev": (173, 502_725, 30_919), "test": (360, 1_002_101, 44_426)}
    for split, exp in expected.items():
        counter = count_words(docs, r0[split])
        man.check(f"round1_rep0_{split}_articles_words_types",
                  [len(r0[split]), sum(counter.values()), len(counter)], list(exp))
        if split == "train":
            man.check("round1_rep0_train_sha256", sha_counts(counter), ROUND1_SHA)

    man.info["codecheck"] = write_rep(DATA / "codecheck" / "wikitext" / "rep0", docs, r0)
    man.info["smoke"] = write_rep(DATA / "smoke" / "wikitext" / "rep0", docs, r0, train_words=SMOKE_WORDS)
    man.check("smoke_train_words", man.info["smoke"]["train"]["words"], SMOKE_WORDS)

    seq_ids = list(reserved)
    random.Random(2).shuffle(seq_ids)
    seq = [(i, lengths[i]) for i in seq_ids]
    test_target = TARGETS[2]
    while True:
        reps, tail = cut(seq, (TARGETS[0], TARGETS[1], test_target), N_REPS)
        if len(reps) == N_REPS or test_target - TEST_STEP < MIN_TEST_TARGET:
            break
        test_target -= TEST_STEP
    logger.info(f"confirmation: {len(reps)} replicates, test target {test_target}, {len(tail)} unused articles")
    man.check("confirmation_replicates", len(reps), N_REPS)
    pilot_round1 = set(pilot) | {i for rep in round1 for s in SPLITS for i in rep[s]}
    check_disjoint(man, reps, pilot_round1, "pilot_or_round1")

    man.info.update({
        "n_replicates": len(reps),
        "test_target": test_target,
        "test_target_lowered": test_target != TARGETS[2],
        "reserved_words": sum(n for _, n in seq),
        "unused_articles": len(tail),
        "replicates": {},
    })
    for r, rep in enumerate(reps):
        man.info["replicates"][f"rep{r}"] = write_rep(DATA / "wikitext" / f"rep{r}", docs, rep)
        man.save()
    man.save()


# ---------------------------------------------------------------- Gutenberg

def read_shard(index: int) -> Iterator[tuple[int, str, str]]:
    """Yield (text_id, lower-cased title, TEXT) for every row of one shard."""
    name = GUT_FILES[index]
    logger.info(f"reading {name}")
    pf = pq.ParquetFile(local_path(GUT_REPO, GUT_REV, name))
    for batch in pf.iter_batches(batch_size=8, columns=["TEXT", "METADATA"]):
        for text, meta in zip(batch.column("TEXT").to_pylist(), batch.column("METADATA").to_pylist()):
            md = json.loads(meta)
            yield int(md["text_id"]), str(md["title"]).lower(), text or ""


def middle_window(text: str) -> str | None:
    """The middle GUT_DOC_WORDS words of an eligible book, else None."""
    words = clean(text)
    n = len(words)
    if n < GUT_MIN_WORDS:
        return None
    start = (n - GUT_DOC_WORDS) // 2
    return " ".join(words[start:start + GUT_DOC_WORDS])


def keep_lowest(best: dict[str, tuple[int, str]], title: str, text_id: int, doc: str) -> None:
    if title not in best or text_id < best[title][0]:
        best[title] = (text_id, doc)


def prep_gutenberg() -> None:
    man = Manifest("gutenberg")
    old_ids: set[int] = set()
    old_titles: set[str] = set()
    best: dict[str, tuple[int, str]] = {}
    for shard in range(4):
        for text_id, title, text in read_shard(shard):
            old_ids.add(text_id)
            old_titles.add(title)
            doc = middle_window(text)
            if doc is not None:
                keep_lowest(best, title, text_id, doc)
        logger.info(f"shard {shard}: {len(best)} eligible titles so far")

    docs: Docs = {tid: doc for tid, doc in best.values()}
    man.check("pool_duplicate_text_ids", len(best) - len(docs), 0)
    pool = sorted(docs)
    man.check("pool_size", len(pool), 3_944)
    random.Random(1).shuffle(pool)
    round1, reserved = cut([(i, n_words(docs[i])) for i in pool], TARGETS, N_REPS)
    reserved = sorted(reserved)
    man.check("round1_replicates", len(round1), N_REPS)
    man.check("reserved_count", len(reserved), 694)
    man.check("reserved_first10", reserved[:10], [18, 20, 46, 62, 72, 76, 81, 84, 85, 94])
    man.check("reserved_last5", reserved[-5:], [9371, 9376, 9415, 9455, 9460])
    round1_ids = {i for rep in round1 for s in SPLITS for i in rep[s]}
    docs = {i: docs[i] for i in reserved}  # free the round-1 books

    new: dict[str, tuple[int, str]] = {}
    shards_new: list[int] = []
    for shard in range(4, len(GUT_FILES)):
        for text_id, title, text in read_shard(shard):
            if text_id in old_ids or title in old_titles:
                continue
            doc = middle_window(text)
            if doc is not None:
                keep_lowest(new, title, text_id, doc)
        shards_new.append(shard)
        logger.info(f"shard {shard}: {len(new)} new books so far")
        if len(new) >= GUT_NEW_TARGET:
            break

    new_docs: Docs = {tid: doc for tid, doc in new.values()}
    man.check("new_duplicate_text_ids", len(new) - len(new_docs), 0)
    docs.update(new_docs)
    man.check("confirmation_pool_size", len(docs), len(reserved) + len(new))

    conf = sorted(docs)
    random.Random(2).shuffle(conf)
    reps, tail = cut([(i, n_words(docs[i])) for i in conf], TARGETS, N_REPS)
    logger.info(f"confirmation: {len(reps)} replicates, {len(tail)} unused books")
    man.check("confirmation_replicates", len(reps), N_REPS)
    check_disjoint(man, reps, round1_ids, "round1")

    man.info.update({
        "n_replicates": len(reps),
        "test_target": TARGETS[2],
        "test_target_lowered": False,
        "new_shards": shards_new,
        "new_books": len(new),
        "reserved_books": len(reserved),
        "unused_books": len(tail),
        "replicates": {},
    })
    for r, rep in enumerate(reps):
        summary = write_rep(DATA / "gutenberg" / f"rep{r}", docs, rep)
        summary["reserved_books_used"] = len(set(reserved) & {i for s in SPLITS for i in rep[s]})
        man.info["replicates"][f"rep{r}"] = summary
        man.save()
    man.save()


@logger.catch(reraise=True)
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpus", choices=["wikitext", "gutenberg"])
    corpus = parser.parse_args().corpus
    (ROOT / "logs").mkdir(exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} | {level:<7} | {message}")
    logger.add(ROOT / "logs" / "prep.log", format="{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {message}")
    logger.info(f"prep {corpus} start")
    prep_wikitext() if corpus == "wikitext" else prep_gutenberg()
    logger.info(f"prep {corpus} done")


if __name__ == "__main__":
    main()
