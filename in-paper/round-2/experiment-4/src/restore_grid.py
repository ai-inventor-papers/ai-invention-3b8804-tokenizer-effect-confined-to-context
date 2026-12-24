#!/usr/bin/env python3
"""Restore the per-unit npz arrays deleted with scratch/ and run the remaining grid units.

The stored results/rows/*.jsonl are never rewritten: a unit whose rows are complete and whose
settings fingerprint matches is recomputed in memory, compared with the stored rows (identical
except 'seconds' and 'settings'), and only its npz is written atomically. Any other unit is run
through run_units.run_unit (npz then jsonl), exactly as the grid driver would.

Usage: .venv/bin/python restore_grid.py [--deadline <unix epoch>]
No new job is submitted after the deadline; running jobs are allowed to finish.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import multiprocessing
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
from loguru import logger

import run_units as ru
from interp import interpolate

ROOT = Path(__file__).resolve().parent
WORKERS = 2
MAX_ROUNDS = 6
SMOOTHERS = ru.SMOOTHERS
CHARS = ru.CHARS
VARIANTS = ru.VARIANTS


# ---------------------------------------------------------------- one unit

def _strip(r: dict) -> dict:
    """A row without the two fields that legitimately change between runs."""
    return {k: v for k, v in r.items() if k not in ("seconds", "settings")}


def _row_key(r: dict) -> tuple:
    return (r["condition"], r["order"], r["smoother"])


def _stored_variants(u: dict, stored: list[dict]) -> list[str]:
    """Variants to compute: driver.unit's list plus any variant condition present in the stored rows.

    driver.unit marks the variants for sizes of the unigram_nolone/longest grid; a few midpoint
    units (chosen for a variant condition, force_variants=True in run_units) carry them too.
    """
    have = list(u.get("variants") or [])
    if u.get("encoding") != "optional" or u.get("tokenizer") != "unigram" or not stored:
        return have
    present = {r["condition"] for r in stored}
    return [v for v in VARIANTS if v in have or v in present]


def job(cfg: dict, u: dict) -> dict:
    """Worker entry point: restore one unit from its stored rows, or run it when that is impossible."""
    t0 = time.time()
    uid = ru.make_uid(u)
    rec = dict(uid=uid, mode="skip", seconds=0.0, n_rows=0, n_rows_differing=0, max_abs_diff_ce_test=0.0)
    if ru.is_done(cfg, u):
        return rec
    stored = ru.read_rows(cfg, uid)
    u2 = dict(u)
    u2["variants"] = _stored_variants(u, stored)
    need = {"char"} if u2["encoding"] in CHARS else {u2["tokenizer"], *u2["variants"]}
    key = ru.settings_key(cfg, u2["corpus"], u2["rep"])
    stored_conds = {r["condition"] for r in stored}
    can_restore = (bool(stored) and need <= stored_conds
                   and all(r.get("settings") == key for r in stored))
    if can_restore:
        rows, arrays = ru.compute_unit(cfg, u2)
        seconds = round(time.time() - t0, 2)
        new_rows = [json.loads(json.dumps(r, allow_nan=False)) for r in rows]
        new_by = {_row_key(r): _strip(r) for r in new_rows}
        old_by = {_row_key(r): _strip(r) for r in stored}
        differing = sum(new_by[k] != old_by.get(k) for k in new_by) + len(set(old_by) - set(new_by))
        # duplicate (condition, order, smoother) keys would also be a mismatch
        differing += abs(len(new_rows) - len(new_by)) + abs(len(stored) - len(old_by))
        diff_ce = 0.0
        for k, nr in new_by.items():
            orow = old_by.get(k)
            if orow is None:
                continue
            a, b = nr.get("ce_test"), orow.get("ce_test")
            if a is not None and b is not None:
                diff_ce = max(diff_ce, abs(float(a) - float(b)))
        units_dir = ROOT / cfg["units_dir"]
        units_dir.mkdir(parents=True, exist_ok=True)
        tmp = units_dir / f"{uid}.npz.tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, units_dir / f"{uid}.npz")
        rec.update(mode="restore", seconds=seconds, n_rows=len(new_rows),
                   n_rows_differing=differing, max_abs_diff_ce_test=diff_ce)
        return rec
    seconds = ru.run_unit(cfg, u)
    rec.update(mode="new", seconds=round(float(seconds), 2), n_rows=len(ru.read_rows(cfg, uid)),
               n_rows_differing=0, max_abs_diff_ce_test=0.0)
    return rec


# ---------------------------------------------------------------- unit sets

def make_driver(cfg: dict) -> ru.Driver:
    args = argparse.Namespace(deadline=None, stop_file=None, no_gut_32000=False, no_gut_longest=False,
                              gut34_bracket_sizes_only=False, only_V=None, only_corpus=None, only_rep=None,
                              gut_reps=None)
    return ru.Driver(cfg, args)


def char_unit(corpus: str, rep: int, enc: str) -> dict:
    return dict(corpus=corpus, rep=rep, encoding=enc, tokenizer=None, V=None, variants=[])


def clamp_unit(subs: int, rnd: str) -> str:
    return rnd


def bracket_units(driver: ru.Driver, cfg: dict, corpus: str, mid: dict, src_rep: int, dst_rep: int) -> dict:
    """{(enc, tk, V) unit of dst_rep: sizes that are V_lo / V_hi (incl. 'others') bracketing a cell in src_rep}."""
    out: dict = {}
    for enc, tk, cond in driver.conditions(corpus):
        grid = driver.grid(corpus, mid, cond)
        pts = driver.points(corpus, src_rep, enc, tk, cond, grid)
        for n, B in cfg["cells"]:
            for sm in SMOOTHERS:
                res = interpolate(pts.get((n, sm), {}), B, grid)
                if res is None:
                    continue
                for r in [res] + list(res.get("others", [])):
                    for V in (r["V_lo"], r["V_hi"]):
                        u = driver.unit(corpus, dst_rep, enc, tk, V, mid)
                        out[ru.make_uid(u)] = u
    return out


def attainable_cells(driver: ru.Driver, cfg: dict, corpus: str, mid: dict) -> list:
    """(enc, tk, cond, order, B, smoother, grid) that rep 0 can interpolate."""
    out = []
    for enc, tk, cond in driver.conditions(corpus):
        grid = driver.grid(corpus, mid, cond)
        pts = driver.points(corpus, 0, enc, tk, cond, grid)
        for n, B in cfg["cells"]:
            for sm in SMOOTHERS:
                if interpolate(pts.get((n, sm), {}), B, grid) is not None:
                    out.append((enc, tk, cond, n, B, sm, grid))
    return out


def missing_sizes(p: dict, B: float, grid: list[int]) -> list[int]:
    """Grid sizes to add after interpolate(p, B, grid) returned None (never extrapolates)."""
    if not p:
        return []
    s = {V: v[0] for V, v in p.items()}
    vals = list(s.values())
    if all(x < B for x in vals):
        bigger = [g for g in grid if g > max(p)]
        return bigger[:1]
    if all(x > B for x in vals):
        smaller = [g for g in grid if g < min(p)]
        return smaller[-1:]
    below = sorted(V for V, x in s.items() if x < B)
    above = sorted(V for V, x in s.items() if x > B)
    if below and above:
        pairs = [(vb, va) for vb in below for va in above if vb < va]
        if pairs:
            vb, va = min(pairs, key=lambda t: t[1] - t[0])  # tightest gap that straddles B
        else:  # non-monotone S: no below V precedes an above V, fill the nearest span anyway
            vb, va = max(below), min(above)
            if vb > va:
                vb, va = va, vb
        return [g for g in grid if vb < g < va and g not in p]
    # only S == B points (equal is bracketed, so this means no adjacent grid value has a point)
    if below:
        bigger = [g for g in grid if g > max(p)]
        return bigger[:1]
    if above:
        smaller = [g for g in grid if g < min(p)]
        return smaller[-1:]
    return []


def adaptive_additions(driver: ru.Driver, cfg: dict, corpus: str, rep: int, mid: dict, cells: list,
                       attempted: set) -> dict:
    """Units to add for rep: cells attainable in rep 0 that rep cannot interpolate yet."""
    out: dict = {}
    points: dict = {}
    for enc, tk, cond, n, B, sm, grid in cells:
        ck = (enc, tk, cond)
        if ck not in points:
            points[ck] = driver.points(corpus, rep, enc, tk, cond, grid)
        p = points[ck].get((n, sm), {})
        if interpolate(p, B, grid) is not None:
            continue
        for V in missing_sizes(p, B, grid):
            u = driver.unit(corpus, rep, enc, tk, V, mid)
            uid = ru.make_uid(u)
            if uid in attempted:
                continue
            out[uid] = u
    return out


# ---------------------------------------------------------------- driver-like scheduler

class Runner:
    def __init__(self, cfg: dict, deadline: float | None):
        self.cfg = cfg
        self.deadline = deadline
        self.pool: ProcessPoolExecutor | None = None
        self.check = dict(n_restored=0, n_restored_identical=0, n_restored_differing=0, differing_uids=[],
                          max_abs_diff_ce_test=0.0, n_new=0, failed_uids=[], groups_done=[],
                          groups_complete_flags={})
        self._differing: set = set()
        self._failed: set = set()
        self.check_path = ROOT / cfg["out_dir"] / "restore_check.json"
        self.save()

    def save(self) -> None:
        self.check["differing_uids"] = sorted(self._differing)
        self.check["failed_uids"] = sorted(self._failed)
        path = self.check_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.check, indent=1))
        os.replace(tmp, path)

    def halted(self) -> bool:
        return self.deadline is not None and time.time() >= self.deadline

    def new_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn"))

    def record(self, rec: dict, group: str) -> None:
        mode = rec["mode"]
        if mode == "restore":
            self.check["n_restored"] += 1
            if rec["n_rows_differing"] == 0:
                self.check["n_restored_identical"] += 1
            else:
                self.check["n_restored_differing"] += 1
                self._differing.add(rec["uid"])
            self.check["max_abs_diff_ce_test"] = max(self.check["max_abs_diff_ce_test"],
                                                     float(rec["max_abs_diff_ce_test"]))
            logger.info(f"job restore {rec['uid']} {rec['seconds']:.1f}s rows={rec['n_rows']} "
                        f"differing={rec['n_rows_differing']} max|dce|={rec['max_abs_diff_ce_test']:.3g} [{group}]")
            if rec["n_rows_differing"]:
                logger.warning(f"job restore {rec['uid']} differs from stored rows "
                               f"({rec['n_rows_differing']}/{rec['n_rows']}); stored rows kept, npz written [{group}]")
        elif mode == "new":
            self.check["n_new"] += 1
            logger.info(f"job new {rec['uid']} {rec['seconds']:.1f}s rows={rec['n_rows']} [{group}]")
        else:
            logger.info(f"job skip {rec['uid']} (already done) [{group}]")
        self.save()

    def record_failure(self, uid: str, group: str, exc: BaseException) -> None:
        self._failed.add(uid)
        self.save()
        msg = f"{type(exc).__name__}: {str(exc)[:400]!r}"
        logger.error(f"job failed {uid} [{group}] {msg}")
        logger.debug("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))

    def run_batch(self, units: list[dict], group: str) -> dict:
        """Run units long-first; respect the deadline for new submissions; never stop on a failure."""
        order = {}
        for u in sorted(units, key=lambda u: (u["encoding"] not in CHARS, u["tokenizer"] != "unigram",
                                              -(u["V"] or 0))):
            order.setdefault(ru.make_uid(u), u)
        todo = list(order.items())
        running: dict = {}
        n_done, failed_here = 0, []
        if self.pool is None:
            self.pool = self.new_pool()
        while todo or running:
            while todo and len(running) < WORKERS and not self.halted():
                uid, u = todo.pop(0)
                try:
                    fut = self.pool.submit(job, self.cfg, u)
                except Exception as exc:  # e.g. a pool that died between submissions
                    failed_here.append(uid)
                    self.record_failure(uid, group, exc)
                    self.pool = self.new_pool()
                    continue
                running[fut] = (uid, u)
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            broken = False
            for fut in done:
                uid, u = running.pop(fut)
                try:
                    rec = fut.result()
                except Exception as exc:
                    broken |= isinstance(exc, BrokenProcessPool)
                    failed_here.append(uid)
                    self.record_failure(uid, group, exc)
                    continue
                self.record(rec, group)
                n_done += 1
            if broken:
                for fut in list(running):
                    uid, u = running.pop(fut)
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        failed_here.append(uid)
                        self.record_failure(uid, group, exc)
                        continue
                    self.record(rec, group)
                    n_done += 1
                self.pool.shutdown(wait=False, cancel_futures=True)
                self.pool = self.new_pool()
        if todo:
            logger.warning(f"deadline reached in group {group}: {len(todo)} units not submitted")
        return dict(n_planned=len(order), n_done=n_done, n_unsubmitted=len(todo), failed=failed_here,
                    complete=not todo and not failed_here)

    def finish_group(self, name: str, complete: bool) -> None:
        self.check["groups_complete_flags"][name] = bool(complete)
        if complete:
            self.check["groups_done"].append(name)
            self.save()
            logger.info(f"GROUP {name} done")
        else:
            self.save()
            logger.warning(f"GROUP {name} incomplete: deadline, failed job, or adaptive round limit reached")

    def shutdown(self) -> None:
        if self.pool:
            self.pool.shutdown()
            self.pool = None


# ---------------------------------------------------------------- groups

def group_a(runner: Runner, driver: ru.Driver, cfg: dict, mid: dict, cells: list, rep: int) -> None:
    """gutenberg rep 1..4: rep-0 bracket sizes + both character models, then adaptive additions."""
    name = f"gutenberg_r{rep}_bracket"
    units = bracket_units(driver, cfg, "gutenberg", mid, 0, rep)
    for c in CHARS:
        cu = char_unit("gutenberg", rep, c)
        units[ru.make_uid(cu)] = cu
    attempted = set(units)
    res = runner.run_batch(list(units.values()), name)
    complete = res["complete"]
    rounds_used = 0
    converged = False
    if complete:
        for rnd in range(1, MAX_ROUNDS + 1):
            if runner.halted():
                complete = False
                break
            add = adaptive_additions(driver, cfg, "gutenberg", rep, mid, cells, attempted)
            if not add:
                converged = True
                break
            rounds_used = rnd
            attempted |= set(add)
            r = runner.run_batch(list(add.values()), name)
            logger.info(f"{name} adaptive round {rnd}: {r['n_planned']} units, {r['n_done']} done")
            if not r["complete"]:
                complete = False
                break
        else:
            pending = adaptive_additions(driver, cfg, "gutenberg", rep, mid, cells, attempted)
            if pending:
                logger.warning(f"{name}: {len(pending)} units still to add after {MAX_ROUNDS} rounds; stopping")
                complete = False
            else:
                converged = True
    if complete:
        if converged:
            logger.info(f"{name}: converged after {rounds_used} adaptive rounds")
        driver.gap_rows("gutenberg", rep, mid)
    runner.finish_group(name, complete)


def group_restore(runner: Runner, driver: ru.Driver, cfg: dict, mid: dict, corpus: str, rep: int) -> None:
    """gutenberg rep 0 or wikitext rep 0..4: bracket endpoints from the rep's own rows + char27."""
    name = f"{corpus}_r{rep}_restore"
    units = bracket_units(driver, cfg, corpus, mid, rep, rep)
    cu = char_unit(corpus, rep, "char27")
    units[ru.make_uid(cu)] = cu
    res = runner.run_batch(list(units.values()), name)
    runner.finish_group(name, res["complete"])


def group_grid(runner: Runner, driver: ru.Driver, cfg: dict, mid: dict, corpus: str, rep: int) -> None:
    """gutenberg rep 1..4: every grid unit (and the unigram_nolone grid sizes for optional/unigram)."""
    name = f"{corpus}_r{rep}_grid"
    units: dict = {}
    for enc in cfg["encodings"]:
        for tk in cfg["tokenizers"]:
            sizes = set(driver.grid(corpus, mid, tk))
            if enc == "optional" and tk == "unigram":
                sizes |= set(driver.grid(corpus, mid, VARIANTS[0]))
            for V in sorted(sizes):
                u = driver.unit(corpus, rep, enc, tk, V, mid)
                units[ru.make_uid(u)] = u
    res = runner.run_batch(list(units.values()), name)
    complete = res["complete"]
    if complete:
        driver.gap_rows(corpus, rep, mid)
    runner.finish_group(name, complete)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deadline", type=float, default=None,
                   help="unix epoch after which no new job is submitted")
    args = p.parse_args()
    cfg = json.loads((ROOT / "configs" / "full.json").read_text())
    (ROOT / "logs").mkdir(exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} | {level:<7} | {message}", level="INFO")
    logger.add(ROOT / "logs" / "restore_grid.log", format="{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {message}",
               level="DEBUG")
    logger.info(f"start restore_grid {sys.argv[1:]} pid={os.getpid()} deadline={args.deadline}")
    mid = {c: json.loads((ROOT / cfg["out_dir"] / f"midpoint_{c}.json").read_text()) for c in cfg["corpora"]}
    driver = make_driver(cfg)
    runner = Runner(cfg, args.deadline)

    # A: gutenberg reps 1..4, bracket units + char27 + char52, then adaptive rounds, then gap_rows
    cells = attainable_cells(driver, cfg, "gutenberg", mid["gutenberg"])
    logger.info(f"gutenberg rep 0 attainable cells: {len(cells)}")
    for rep in (1, 2, 3, 4):
        group_a(runner, driver, cfg, mid["gutenberg"], cells, rep)

    # B: gutenberg rep 0 restore units + char27
    group_restore(runner, driver, cfg, mid["gutenberg"], "gutenberg", 0)

    # C: wikitext reps 0..4 restore units + char27
    for rep in (0, 1, 2, 3, 4):
        group_restore(runner, driver, cfg, mid["wikitext"], "wikitext", rep)

    # D: gutenberg reps 1..4 all remaining grid units, then gap_rows
    for rep in (1, 2, 3, 4):
        group_grid(runner, driver, cfg, mid["gutenberg"], "gutenberg", rep)

    runner.shutdown()
    runner.save()
    logger.info(f"restore_grid end pid={os.getpid()} halted={runner.halted()} "
                f"restored={runner.check['n_restored']} identical={runner.check['n_restored_identical']} "
                f"differing={runner.check['n_restored_differing']} new={runner.check['n_new']} "
                f"failed={len(runner.check['failed_uids'])} groups_done={len(runner.check['groups_done'])}")


if __name__ == "__main__":
    main()
