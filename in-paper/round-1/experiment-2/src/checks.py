"""Sanity checks measured from the files of the run.

    .venv/bin/python checks.py [--outdir results]

Writes <outdir>/checks.csv and <outdir>/extra_metadata.json (merged into method_out.json by
`analyse.py --export`). Imports nothing from core, scoring or analyse: check 26 is an independent
recomputation of G_H and I from the grid units.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UNITS = ROOT / "scratch" / "units"
RESULTS = ROOT / "results"
FROZEN = ROOT / "frozen_predictions_2026-12-23.json"
# schema validator of the aii-json skill (published with the repository under tools/)
VALIDATOR = Path("/ai-inventor/.claude/skills/aii-json/scripts/aii_json_validate_schema.py")
if not VALIDATOR.exists():
    VALIDATOR = next((p for base in (ROOT, ROOT.parent, ROOT.parent.parent)
                      for p in [base / "tools" / "aii-json" / "scripts" / "aii_json_validate_schema.py"]
                      if p.exists()), VALIDATOR)
CORPORA = ["wikitext", "gutenberg"]
REPS = range(5)
SPLIT_WORDS = {"train": 5_000_000, "dev": 500_000, "test": 1_000_000}
N_UNITS = 2 * 5 * 2 * (13 + 1)
N_ARTICLES, N_WORDS, N_REMAINING = 29443, 83681267, 23034

CHECKS: list[dict] = []


def plain(o):
    """NaN -> None, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def add(check: str, value, limit, ok, note: str = "") -> None:
    """ok: True/False, or None for skipped."""
    result = "skipped" if ok is None else ("pass" if ok else "fail")
    CHECKS.append(plain({"check": check, "value": value, "limit": limit, "result": result, "note": note}))
    logger.info(f"{result:7s} {check}: {value} (limit {limit}) {note}")


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def load_sets(c: str, r: int) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"sets_{c}_r{r}.parquet")


# ---------------------------------------------------------------- data checks (1-12)
def data_checks(units: list[dict]) -> None:
    sha = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    bad = [u["name"] for u in units if u["meta"].get("frozen_sha256") != sha]
    early = [u["name"] for u in units if u["mtime"] <= FROZEN.stat().st_mtime]
    add("frozen_file_before_units", {"sha256": sha, "units": len(units), "sha_mismatch": len(bad),
                                     "units_not_newer": len(early)},
        "0 mismatches, 0 units older than the frozen file", None if not units else not bad and not early,
        ", ".join((bad + early)[:5]))

    summ = read_json(DATA / "data_summary.json")
    ids = read_json(DATA / "doc_ids.json")
    wiki = summ["wikitext"]
    splits = [wiki["replicates"][str(r)][s] for r in REPS for s in SPLIT_WORDS]
    n_docs = wiki["n_pilot_articles"] + wiki["n_unused_articles"] + sum(s["n_docs"] for s in splits)
    n_words = wiki["n_pilot_words"] + wiki["n_unused_words"] + sum(s["n_words"] for s in splits)
    add("wikitext_articles", wiki["n_articles"], N_ARTICLES, wiki["n_articles"] == N_ARTICLES == n_docs,
        f"sum over pilot, unused and replicate splits = {n_docs}")
    add("wikitext_words", wiki["total_words"], N_WORDS, wiki["total_words"] == N_WORDS == n_words,
        f"sum over pilot, unused and replicate splits = {n_words}")

    rest = set(ids["wikitext_unused"])
    for r in REPS:
        for s in SPLIT_WORDS:
            rest.update(ids["wikitext"][str(r)][s])
    add("wikitext_non_pilot_ids", len(rest), N_REMAINING,
        len(rest) == N_REMAINING == N_ARTICLES - len(ids["wikitext_pilot"]), f"pilot ids {len(ids['wikitext_pilot'])}")

    # per replicate quantities, all recomputed from the parquet files
    words, share_w, share_half, leaks, partner_bad, match, the_share = {}, {}, {}, {}, {}, {}, {}
    for c in CORPORA:
        for r in REPS:
            key = f"{c}_r{r}"
            dc = pd.read_parquet(DATA / f"doc_counts_{c}_r{r}.parquet", columns=["split", "doc_id", "word", "count"])
            dc["split"] = dc["split"].astype(str)
            tot = dc.groupby("split")["count"].sum()
            words[key] = {s: int(tot.get(s, 0)) for s in SPLIT_WORDS}
            types = dc.groupby("word", sort=False)["count"].sum().reset_index()
            types = types.sort_values(["count", "word"], ascending=[False, True])
            eligible = set(types["word"].iloc[500:])
            df = load_sets(c, r)
            w = df[df["in_W"]]
            assert set(w["word"]) <= eligible, f"{key}: a withheld word is not an eligible type"
            share_w[key] = len(w) / len(eligible)
            share_half[key] = float((w["half"] == 0).mean())
            leaks[key] = int(((w["train_reduced"] != 0) | (w["dev_reduced"] != 0)).sum())

            m = w[w["partner"].fillna("") != ""]
            p = df.set_index("word").reindex(m["partner"])
            found = p["y"].notna().to_numpy()
            y_w = m["y"].to_numpy(float)
            y_p = p["y"].fillna(1).to_numpy(float)
            len_p = m["partner"].str.len().to_numpy()
            partner_bad[key] = {
                "missing": int((~found).sum()),
                "not_in_training": int((~(p["train_reduced"].fillna(0).to_numpy() >= 1)).sum()),
                "other_log2_bin": int((np.floor(np.log2(y_w)) != np.floor(np.log2(y_p))).sum()),
                "length_gap_over_1": int((np.abs(m["word"].str.len().to_numpy() - len_p) > 1).sum()),
                "reused": int(m["partner"].duplicated().sum()),
                "in_W": int(m["partner"].isin(set(w["word"])).sum())}
            match[key] = len(m) / len(w)

            if c == "gutenberg":
                doc = [dc["split"], dc["doc_id"]]
                total = dc.groupby(doc)["count"].sum()
                the = dc["count"].where(dc["word"] == "the", 0).groupby(doc).sum()
                the_share[key] = {"n_docs": int(len(total)), "the_below_2pct": int((the / total < 0.02).sum())}

    short = [f"{k}:{s}" for k, v in words.items() for s, n in SPLIT_WORDS.items() if v[s] < n]
    add("word_targets", {s: min(v[s] for v in words.values()) for s in SPLIT_WORDS},
        "every split >= 5e6 / 5e5 / 1e6", not short, "minimum over corpora and replicates; " + ", ".join(short))

    overlaps = {}
    for c in CORPORA:
        groups = [(f"r{r}_{s}", ids[c][str(r)][s]) for r in REPS for s in SPLIT_WORDS]
        if c == "wikitext":
            groups += [("pilot", ids["wikitext_pilot"]), ("unused", ids["wikitext_unused"])]
        total = sum(len(g) for _, g in groups)
        union = set().union(*[set(g) for _, g in groups])
        overlaps[c] = total - len(union)
    add("document_sets_disjoint", overlaps, "0 repeated ids", not any(overlaps.values()),
        "replicate splits (wikitext also pilot and unused)")

    add("share_eligible_withheld", [min(share_w.values()), max(share_w.values())], "[0.19, 0.21]",
        all(0.19 <= v <= 0.21 for v in share_w.values()), "min, max over corpora and replicates")
    add("share_W_development_half", [min(share_half.values()), max(share_half.values())], "[0.48, 0.52]",
        all(0.48 <= v <= 0.52 for v in share_half.values()), "min, max")
    add("withheld_train_dev_counts_zero", sum(leaks.values()), 0, not any(leaks.values()),
        "withheld words with a non-zero reduced train or dev count")
    totals = {k: sum(v[k] for v in partner_bad.values()) for k in next(iter(partner_bad.values()))}
    add("partner_constraints", totals, "all 0", not any(totals.values()), "violations summed over 10 replicates")
    add("match_share", [min(match.values()), max(match.values())], ">= 0.95", min(match.values()) >= 0.95,
        "min, max share of withheld types with a partner")
    n_low = sum(v["the_below_2pct"] for v in the_share.values())
    n_all = sum(v["n_docs"] for v in the_share.values())
    add("gutenberg_the_below_2pct", {"docs": n_low, "of": n_all, "share": n_low / n_all},
        "diagnostic only", True, "documents are not filtered on this")


# ---------------------------------------------------------------- unit checks (13-18, 30, 31)
def read_units() -> list[dict]:
    out = []
    for path in sorted(UNITS.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            pieces = {k[len("pieces_"):]: [str(p) for p in z[k]] for k in z.files if k.startswith("pieces_")}
        out.append({"name": path.stem, "meta": meta, "pieces": pieces, "mtime": path.stat().st_mtime})
    return out


def unit_tests() -> None:
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "test_ngram.py", "test_analysis.py"], cwd=ROOT, capture_output=True, text=True, timeout=900)
    tail = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else res.stderr[-200:]
    n = {k: int(m.group(1)) if (m := re.search(rf"(\d+) {k}", tail)) else 0 for k in ("passed", "failed", "error")}
    add("unit_tests", n, "0 failed, 0 errors, >0 passed",
        res.returncode == 0 and n["passed"] > 0 and not n["failed"] and not n["error"], tail)


def unit_checks(units: list[dict]) -> None:
    add("units_written_segmentation_asserted", len(units), N_UNITS, len(units) == N_UNITS,
        "no-<unk>, pieces-spell-word and 27-symbol assertions run inside every written unit")

    wrong = [f"{u['name']}:{t}={len(p)}" for u in units if u["meta"]["V"] != "char"
             for t, p in u["pieces"].items() if len(p) != u["meta"]["V"]]
    add("pieces_equal_V", len(wrong), "0 exceptions", None if not units else not wrong, ", ".join(wrong[:20]))

    for weighting in ("token", "type"):
        sel = [u for u in units if u["meta"]["V"] == 1000 and u["meta"]["weighting"] == weighting]
        miss = [f"{u['name']}:{t}:{w}" for u in sel for t, p in u["pieces"].items()
                for w in ("the$", "of$", "and$") if w not in set(p)]
        n = sum(len(u["pieces"]) for u in sel)
        note = f"{n} tokenizers checked; " + ", ".join(miss[:6])
        if weighting == "type":
            note += "; type counts carry no token frequency, the plan does not restrict the rule to token weighting"
        add(f"frequent_words_are_pieces_V1000_{weighting}", len(miss), "0 missing", None if not sel else not miss, note)

    fits = [v for u in units for v in u["meta"]["tune"].values()]
    bad = sum(not v["converged"] for v in fits)
    share = 1 - bad / len(fits) if fits else np.nan
    add("lbfgsb_converged", {"share": share, "not_converged": bad, "fits": len(fits)}, "share >= 0.95",
        None if not fits else share >= 0.95)

    hours = sum(u["meta"]["seconds_unit"] for u in units) / 3600
    add("grid_unit_time_hours", round(hours, 3), "<= about 3 h", None if not units else hours <= 3,
        "sum of per-unit wall seconds over all units (across workers)")


def memory_check() -> None:
    path = Path("/sys/fs/cgroup/memory.peak")
    try:
        gb = int(path.read_text()) / 1e9
    except (OSError, ValueError):
        add("peak_memory_GB", None, "<= 16", None, "cgroup memory.peak not readable")
        return
    add("peak_memory_GB", round(gb, 2), "<= 16", gb <= 16, "cgroup memory.peak of the whole container")


# ---------------------------------------------------------------- result checks (19-25, 27-29)
def result_checks(outdir: Path) -> None:
    path = outdir / "grid.parquet"
    if path.exists():
        g = pd.read_parquet(path)
        hi = g[g["order"] >= 2]
        a = hi[["a_W", "a_Wm", "a_I"]].to_numpy()
        outside = int((~((a > 0) & (a < 5))).sum())
        add("exponents_inside_0_5", {"share": 1 - outside / a.size, "outside": outside, "fits": a.size},
            "0 outside", outside == 0, "orders >= 2: a_W, a_Wm, a_I")
        below = hi["ce_H"] < hi["ref_uniform_H"]
        add("ce_H_below_uniform", float(below.mean()), "share 1.0", bool(below.all()),
            f"{int((~below).sum())} of {len(hi)} models of order >= 2 are not below log2|H|")
        for name, sel, note in (("matched_better_than_withheld_order2plus", hi, ""),
                                ("matched_better_than_withheld_order1", g[g["order"] == 1],
                                 "a context-free piece model cannot remember words")):
            better = sel["ce_Im"] < sel["ce_Hm"]
            sub = sel["tokenizer"] != "char"
            value = {"token_weighted_subword": float(better[(sel["weighting"] == "token") & sub].mean()),
                     "token_weighted_char": float(better[(sel["weighting"] == "token") & ~sub].mean()),
                     "type_weighted_all": float(better[sel["weighting"] == "type"].mean()),
                     "all_models": float(better.mean())}
            add(name, value, "share 1.0", bool(better.all()),
                f"{int(better.sum())} of {len(sel)} models have ce_Im < ce_Hm; {note}".rstrip("; "))
    else:
        for name in ("exponents_inside_0_5", "ce_H_below_uniform", "matched_better_than_withheld_order2plus",
                     "matched_better_than_withheld_order1"):
            add(name, None, "", None, "grid.parquet absent")

    pc = read_json(RESULTS / "positive_control.json")
    if pc:
        drop = min(c["drop_bits"] for c in pc["cells"].values())
        add("positive_control_min_drop_bits", drop, "> 0.1", drop > 0.1, f"{len(pc['cells'])} cells")
    else:
        add("positive_control_min_drop_bits", None, "> 0.1", None, "positive_control.json absent")

    path = outdir / "bracketing.csv"
    if path.exists():
        b = pd.read_csv(path)
        miss = b[~b["bracketed"].astype(bool)]
        count = {f"{w}_{s}": int(((miss["weighting"] == w) & (miss["smoother"] == s)).sum())
                 for w, s in (("token", "kn"), ("type", "kn"), ("token", "wb"))}
        add("primary_settings_bracketed", {"missing_primary": count["token_kn"], "missing_type_weighted":
            count["type_kn"], "missing_witten_bell": count["token_wb"]}, "missing_primary 0", count["token_kn"] == 0,
            f"{len(b)} rows; order 0 rows are best-within-budget")
    else:
        add("primary_settings_bracketed", None, "missing_primary 0", None, "bracketing.csv absent")

    path = outdir / "bootstrap.csv"
    boot = pd.read_csv(path).dropna(subset=["point", "boot_mean", "q2.5", "q97.5"]) if path.exists() else None
    if boot is not None and len(boot):
        width = boot["q97.5"] - boot["q2.5"]
        ratio = ((boot["boot_mean"] - boot["point"]).abs() / width.where(width > 0)).fillna(0)
        add("bootstrap_centred", float(ratio.max()), "<= 0.25", bool(ratio.max() <= 0.25),
            f"max |boot_mean - point| / 95% width over {len(boot)} rows")
    else:
        add("bootstrap_centred", None, "<= 0.25", None, "no finite bootstrap rows")

    method = ROOT / "method_out.json" if outdir == RESULTS else outdir / "method_out.json"
    if method.exists() and VALIDATOR.exists():
        res = subprocess.run([sys.executable, str(VALIDATOR), "--format",
                              "exp_gen_sol_out", "--file", str(method)], capture_output=True, text=True, timeout=600)
        out = (res.stdout + res.stderr).strip()
        add("method_out_schema", "passed" if res.returncode == 0 and "PASSED" in out else "failed", "passed",
            res.returncode == 0 and "PASSED" in out, "" if "PASSED" in out else out[-300:])
    else:
        add("method_out_schema", None, "passed", None,
            "schema validator of the aii-json skill not found" if method.exists() else "method_out.json absent")
    if method.exists():
        mb = method.stat().st_size / 1e6
        add("method_out_size_MB", round(mb, 2), "< 100", mb < 100)
    else:
        add("method_out_size_MB", None, "< 100", None, "method_out.json absent")

    ref = read_json(RESULTS / "reference_cells.json")
    cells = sum("ce_bits" in c and "S" in c for t in ref["tokenizers"].values() for c in t["orders"].values()) if ref else 0
    add("reference_cells", cells, 6, cells == 6, "" if ref else "reference_cells.json absent")


# ---------------------------------------------------------------- independent recomputation (26)
def log2_normalise(lp: np.ndarray, a: float) -> np.ndarray:
    z = a * lp * np.log(2.0)
    top = z.max()
    return (z - top - np.log(np.exp(z - top).sum())) / np.log(2.0)


def fit_a(lp: np.ndarray, y: np.ndarray) -> float:
    """Exponent with the lowest cross-entropy (convex in a): bisection on the sign of its derivative."""
    f = y / y.sum()
    target = float(f @ lp)

    def slope(a):
        return float(np.exp2(log2_normalise(lp, a)) @ lp) - target

    for upper in (5.0, 10.0):
        if slope(0.0) >= 0:
            return 0.0
        if slope(upper) <= 0:
            a = upper
        else:
            lo, hi = 0.0, upper
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if slope(mid) > 0 else (mid, hi)
            a = 0.5 * (lo + hi)
        if upper - a > 1e-3:
            break
    return a


def recompute(c: str, order: int = 2, budget: int = 50000) -> tuple[float, float]:
    """(G_H, I) of replicate 0, token weighting, Kneser-Ney, target y; NaN if not bracketed."""
    df = load_sets(c, 0)
    ev = df[df["in_W"] | df["is_partner"]].reset_index(drop=True)
    y = ev["y"].to_numpy(float)
    row = {w: i for i, w in enumerate(ev["word"])}
    partner = ev["partner"].fillna("")
    idx = {}
    for half, suffix in ((0, "_dev"), (1, "")):
        in_half = ev["in_W"] & (ev["half"] == half)
        idx["W" + suffix] = np.flatnonzero(in_half & (y > 0))
        hm = np.flatnonzero(in_half & (partner != ""))
        im = np.array([row[partner[i]] for i in hm], dtype=int)
        keep = (y[hm] > 0) & (y[im] > 0)
        idx["Hm" + suffix], idx["Im" + suffix] = hm[keep], im[keep]
    test_dev = {"W": "W_dev", "Hm": "Hm_dev", "Im": "Im_dev"}  # "W" is the set H

    q = {}
    for tok in ("bpe", "unigram"):
        pat = re.compile(rf"{c}_r0_token_V(\d+)\.npz")
        vs = sorted(int(m.group(1)) for p in UNITS.iterdir() if (m := pat.fullmatch(p.name)))
        S, lp = [], []
        for v in vs:
            with np.load(UNITS / f"{c}_r0_token_V{v}.npz") as z:
                S.append(int(z[f"S_{tok}"][order - 1]))
                lp.append(z[f"lp_{tok}_kn"][order - 1].copy())
        dev_ce = {}

        def ce_dev(i):
            if i not in dev_ce:
                x, t = lp[i][idx["W_dev"]], y[idx["W_dev"]]
                dev_ce[i] = -float(t @ log2_normalise(x, fit_a(x, t))) / t.sum()
            return dev_ce[i]

        options = []
        for i in range(len(vs) - 1):
            if min(S[i], S[i + 1]) <= budget <= max(S[i], S[i + 1]):
                lam = 0.0 if S[i] == S[i + 1] else np.log(budget / S[i]) / np.log(S[i + 1] / S[i])
                options.append(((1 - lam) * ce_dev(i) + lam * ce_dev(i + 1), i, lam))
        if not options:
            return np.nan, np.nan
        _, i, lam = min(options)
        q[tok] = {}
        for s, dev in test_dev.items():
            ends = [log2_normalise(lp[j][idx[s]], fit_a(lp[j][idx[dev]], y[idx[dev]])) for j in (i, i + 1)]
            q[tok][s] = (1 - lam) * ends[0] + lam * ends[1]
    gap = {s: float(y[idx[s]] @ (q["unigram"][s] - q["bpe"][s])) / y[idx[s]].sum() for s in test_dev}
    return gap["W"], gap["Hm"] - gap["Im"]


def independent_check(outdir: Path) -> None:
    path = outdir / "contrasts.csv"
    if not path.exists():
        add("independent_recomputation", None, "<= 1e-6", None, "contrasts.csv absent")
        return
    con = pd.read_csv(path)
    con = con[con["variant"] == "primary"].set_index(["corpus", "contrast"])["r0"]
    diffs, values, mismatch = [], {}, []
    for c in CORPORA:
        try:
            own = recompute(c)
        except FileNotFoundError as e:
            add("independent_recomputation", None, "<= 1e-6", None, f"unit missing: {e}")
            return
        for name, v in zip(("G_H_order2_50k", "I_order2_50k"), own):
            ref = float(con.get((c, name), np.nan))
            values[f"{c}_{name}"] = {"recomputed": v, "contrasts_csv": ref}
            if np.isfinite(v) and np.isfinite(ref):
                diffs.append(abs(v - ref))
            elif np.isfinite(v) != np.isfinite(ref):
                mismatch.append(f"{c}:{name}")
    worst = max(diffs) if diffs else np.nan
    ok = False if mismatch or (diffs and worst > 1e-6) else (True if len(diffs) == 4 else None)
    add("independent_recomputation", {"max_abs_diff": worst, "compared": len(diffs), "values": values},
        "<= 1e-6", ok, "one side missing: " + ", ".join(mismatch) if mismatch else f"{len(diffs)} of 4 values compared")


# ---------------------------------------------------------------- metadata
def data_summary() -> dict:
    summ, sets = read_json(DATA / "data_summary.json"), read_json(DATA / "sets_summary.json")
    out = {}
    for c in CORPORA:
        for r in map(str, REPS):
            rep, s = summ[c]["replicates"][r], sets[c][r]
            out[f"{c}_r{r}"] = {
                **{f"{k}_docs": rep[k]["n_docs"] for k in SPLIT_WORDS},
                **{f"{k}_words": rep[k]["n_words"] for k in SPLIT_WORDS},
                "train_types": rep["train"]["n_types"], "train_types_reduced": s["n_types_reduced_train"],
                "n_W": s["n_W"], "n_H": s["H"], "match_share": s["match_share"]}
    return out


def deviations(units: list[dict]) -> list[str]:
    out = [
        "Ran in a Linux x86_64 container (2 CPUs, 16 GB, no GPU) instead of the macOS guest named in the plan.",
        "Order 3 with 200,000 stored n-grams is not bracketed on Gutenberg. The plan's fallback of adding vocabulary sizes could not fix it, so those G and I contrasts are not evaluable and the Holm family stays at 9.",
        "Two post hoc exploratory tables were added after the primary results had been seen.",
        "SentencePiece batch encoding was pinned to one thread after four grid units failed on thread creation. The resulting segmentations are identical to multi-threaded ones.",
        "The gradient unit test uses an absolute floor of 1e-8 where the true gradient is zero.",
        "The piece check for whether the words 'the', 'of' and 'and' are each a single end-of-word piece applies to token weighting only. It fails for type weighting.",
        "The planned smoke-run check that matched in-training types are predicted much better than withheld types was evaluated on all grid models. It fails at order 1 and for most type-weighted models.",
        "Morphology is labelled for withheld types only. Matched in-training types are labelled not_applicable.",
        "The share of probability per back-off level is reported as the mean over a word's positions of the per-position share.",
        "MorphyNet's eng.inflectional.v1.tsv has 4 columns (lemma, form, features, segmentation).",
    ]
    relaxed = sum(any(v.get("hard_vocab_limit_false") for v in u["meta"].get("hard_vocab_limit", {}).values())
                  for u in units)
    if relaxed:
        out.append(f"SentencePiece needed hard_vocab_limit=False in {relaxed} grid units.")
    # "expected pieces absent" notes are the frequent-word piece check, which has its own line above
    errors = sum(any("expected pieces absent" not in e for e in u["meta"].get("errors", [])) for u in units)
    if errors:
        out.append(f"SentencePiece training reported errors in {errors} grid units (see the unit metadata).")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    outdir = (ROOT / args.outdir).resolve()
    if not outdir.is_relative_to(ROOT):
        sys.exit(f"--outdir must be inside {ROOT}")
    outdir.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")
    logger.add(ROOT / "logs" / "checks.log", level="INFO")

    units = read_units()
    data_checks(units)
    unit_tests()
    unit_checks(units)
    result_checks(outdir)
    independent_check(outdir)
    memory_check()

    pd.DataFrame([{**c, "value": json.dumps(c["value"]), "limit": str(c["limit"])} for c in CHECKS]).to_csv(
        outdir / "checks.csv", index=False)
    first = units[0]["meta"] if units else {}
    extra = plain({
        "checks": CHECKS,
        "deviations": deviations(units),
        "settings": {**{k: first.get(k) for k in ("sp_options", "sentencepiece", "maxfun", "code_version")},
                     "V": sorted({u["meta"]["V"] for u in units if u["meta"]["V"] != "char"}),
                     "orders": {"subword": 5, "char": 7}, "weightings": ["token", "type"],
                     "replicates": len(REPS), "corpora": CORPORA},
        "reference_cells": read_json(RESULTS / "reference_cells.json"),
        "positive_control": read_json(RESULTS / "positive_control.json"),
        "data_summary": data_summary(),
        "hashes": read_json(DATA / "hashes.json"),
    })
    text = json.dumps(extra, separators=(",", ":"), allow_nan=False)
    assert len(text) < 300_000, f"extra_metadata.json too large: {len(text)}"
    (outdir / "extra_metadata.json").write_text(text)
    tally = pd.Series([c["result"] for c in CHECKS]).value_counts().to_dict()
    logger.info(f"{len(CHECKS)} checks: {tally}; extra_metadata.json {len(text) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
