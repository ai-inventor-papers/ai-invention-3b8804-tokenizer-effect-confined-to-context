"""Primary analysis: grid table, contrasts, bracketing report, document bootstrap, per-type table, export.

    .venv/bin/python analyse.py                      # full run -> results/ and method_out.json
    .venv/bin/python analyse.py --export             # only rebuild method_out.json from results/
    .venv/bin/python analyse.py --reps 0 --outdir scratch/results_test
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece
from loguru import logger
from scipy import sparse, stats
from scipy.special import logsumexp

import core
from core import FIT, TEST_SETS, Sets
from scoring import LN2, ce, entropy, fit_exponent, log2q, partial_spearman, spearman

W = core.W
CORPORA = ["wikitext", "gutenberg"]
FIXED = {"order2_20k": (2, 20000), "order2_50k": (2, 50000), "order3_200k": (3, 200000)}
BEST = {"best_20k": 20000, "best_50k": 50000, "best_200k": 200000}
SHORT = {20000: "20k", 50000: "50k", 200000: "200k"}
TOKS = ["bpe", "unigram"]
VARIANTS = {  # name -> (weighting, smoother, target)
    "primary": ("token", "kn", "y"),
    "witten_bell": ("token", "wb", "y"),
    "type_weighted": ("type", "kn", "y"),
    "y_devtest": ("token", "kn", "y_devtest"),
    "doc_count": ("token", "kn", "n_docs"),
}
PRIMARY_IDS = ([f"G_H_{s}" for s in FIXED] + [f"G_H_{s}" for s in BEST] + [f"I_{s}" for s in FIXED])
N_BOOT = 1000


# ---------------------------------------------------------------- shared helpers
@lru_cache(maxsize=None)
def matched(corpus, r, weighting, smoother, tok, setting, target):
    n, B = FIXED[setting]
    return core.matched_size(corpus, r, weighting, smoother, tok, n, B, target)


@lru_cache(maxsize=None)
def best(corpus, r, weighting, smoother, tok, setting, target):
    res = core.best_within_budget(corpus, r, weighting, smoother, tok, BEST[setting], target)
    if res is None:
        return None
    return {k: res[k] for k in ("V", "n", "S", "ce_H", "q", "lp", "V_available")}


@lru_cache(maxsize=None)
def length_reference(corpus, r, target) -> tuple[dict, dict]:
    """Uniform, length-only and floor references for H, Hm, Im; also log2 P_len of the test sets."""
    df = core.load_sets(corpus, r)
    sets = Sets.get(corpus, r, target)
    train = df["train_reduced"].to_numpy(np.float64)
    length = df["word"].str.len().to_numpy()
    seen = train > 0
    total = np.bincount(length[seen], weights=train[seen])
    count = np.bincount(length[seen], minlength=len(total))
    have = np.flatnonzero(count)
    mean = total[have] / count[have]
    nearest = np.abs(sets.length[:, None] - have[None, :]).argmin(axis=1)
    lp = np.log2(mean[nearest])
    ref = {}
    for s, (dev, _) in FIT.items():
        x, y = lp[sets.idx[s]], sets.y[s]
        a = fit_exponent(lp[sets.idx[dev]], sets.y[dev])
        ref[f"ref_uniform_{s}"] = float(np.log2(len(y)))
        ref[f"ref_len_a1_{s}"] = ce(x, y, 1.0)
        ref[f"ref_len_fit_{s}"] = ce(x, y, a)
        ref[f"ref_floor_{s}"] = entropy(y)
    return ref, {s: lp[sets.idx[s]] for s in TEST_SETS}


def correlations(score, sets) -> dict:
    """Spearman of a per-word score over H with the target count, on words with count >= 5."""
    y, length = sets.y["H"], sets.length[sets.idx["H"]]
    m = y >= 5
    out = {"spearman": spearman(score[m], y[m]),
           "partial_spearman": partial_spearman(score[m], y[m], length[m])}
    for k in (4, 5, 6):
        mk = m & (length == k)
        out[f"spearman_len{k}"] = spearman(score[mk], y[mk])
    return out


def uncond(lp, y) -> tuple[float, float]:
    """(M_H, unconditional surprisal -sum f log2 P)."""
    return float(np.exp2(logsumexp(lp * LN2) / LN2)), float(-np.dot(y / y.sum(), lp))


def covered(ce_h, ref) -> float:
    return (ref["ref_uniform_H"] - ce_h) / (ref["ref_uniform_H"] - ref["ref_floor_H"])


# ---------------------------------------------------------------- 1. grid
def grid_table(corpora, reps) -> pd.DataFrame:
    rows, missing = [], []
    for corpus in corpora:
        for r in reps:
            t0 = time.time()
            for weighting in ("token", "type"):
                levels = ["char"] + core.ALL_VS
                for V in levels:
                    if not core.unit_path(corpus, r, weighting, V).exists():
                        missing.append(core.unit_path(corpus, r, weighting, V).stem)
                        continue
                    for tok in (["char"] if V == "char" else TOKS):
                        for n in core.ORDERS[tok]:
                            for smoother in ("kn", "wb"):
                                rows.append(grid_row(corpus, r, weighting, V, tok, n, smoother))
            logger.info(f"grid {corpus} r{r}: {time.time() - t0:.1f}s")
    if missing:
        logger.warning(f"{len(missing)} units missing, e.g. {missing[:6]}")
    return pd.DataFrame(rows)


def grid_row(corpus, r, weighting, V, tok, n, smoother) -> dict:
    row = {"corpus": corpus, "replicate": r, "tokenizer": tok, "weighting": weighting,
           "V": 0 if V == "char" else V, "order": n, "smoother": smoother}
    for target, suf in (("y", ""), ("y_devtest", "_yd")):
        m = core.score_model(corpus, r, weighting, V, tok, n, smoother, target)
        sets = Sets.get(corpus, r, target)
        ref, _ = length_reference(corpus, r, target)
        lp_h, y_h = m["lp"]["H"], sets.y["H"]
        keys = ["a_W", "a_Wm", "a_I", "ce_Wdev", "ce_H", "ce_Hm", "ce_Im", "ce_H_a1", "ce_Hm_a1", "ce_Im_a1"]
        row.update({k + suf: m[k] for k in keys})
        row.update({k + suf: v for k, v in correlations(lp_h, sets).items()})
        M, u = uncond(lp_h, y_h)
        assert abs(u - (m["ce_H_a1"] - np.log2(M))) < 1e-8, "unconditional surprisal identity"
        row.update({f"M_H{suf}": M, f"uncond_surprisal_H{suf}": u,
                    f"fraction_covered_H{suf}": covered(m["ce_H"], ref)})
        row.update({k + suf: v for k, v in ref.items()})
        row["S"] = m["S"]
    return row


# ---------------------------------------------------------------- 2. contrasts
def primary_values(corpus, r, variant) -> dict:
    """The 9 primary quantities (and G_Hm, G_Im) of one replicate; NaN where a model is missing."""
    weighting, smoother, target = VARIANTS[variant]
    sets = Sets.get(corpus, r, target)
    out = {}
    for setting in FIXED:
        m = {t: matched(corpus, r, weighting, smoother, t, setting, target) for t in TOKS}
        g = {s: np.nan for s in TEST_SETS}
        if all(m.values()):
            g = {s: core.gap(m["bpe"]["q"][s], m["unigram"]["q"][s], sets.y[s]) for s in TEST_SETS}
        out.update({f"G_H_{setting}": g["H"], f"I_{setting}": g["Hm"] - g["Im"],
                    f"G_Hm_{setting}": g["Hm"], f"G_Im_{setting}": g["Im"]})
        for t in TOKS:
            out[f"CE_H_{t}_{setting}"] = m[t]["ce_H"] if m[t] else np.nan
    for setting in BEST:
        m = {t: best(corpus, r, weighting, smoother, t, setting, target) for t in TOKS}
        out[f"G_H_{setting}"] = (core.gap(m["bpe"]["q"]["H"], m["unigram"]["q"]["H"], sets.y["H"])
                                 if all(m.values()) else np.nan)
        for t in TOKS:
            out[f"CE_H_{t}_{setting}"] = m[t]["ce_H"] if m[t] else np.nan
    return out


def component_values(corpus, r, primary: dict, typed: dict) -> dict:
    weighting, smoother, target = VARIANTS["primary"]
    sets = Sets.get(corpus, r, target)
    ref, _ = length_reference(corpus, r, target)
    out = {k: v for k, v in primary.items() if k.startswith(("G_Hm_", "G_Im_", "CE_H_"))}
    for k, v in primary.items():
        if k.startswith(("CE_H_", "G_H_", "I_")):
            out[f"type_minus_token_{k}"] = typed[k] - v
    for setting in list(FIXED) + list(BEST):
        fixed = setting in FIXED
        get = matched if fixed else best
        m = {t: get(corpus, r, weighting, smoother, t, setting, target) for t in TOKS}
        corr = {}
        for t in TOKS:
            if not m[t]:
                continue
            out[f"fraction_covered_H_{t}_{setting}"] = covered(m[t]["ce_H"], ref)
            M, u = uncond(m[t]["lp"]["H"], sets.y["H"])
            out[f"M_H_{t}_{setting}"], out[f"uncond_surprisal_H_{t}_{setting}"] = M, u
            if fixed:
                corr[t] = correlations(m[t]["q"]["H"], sets)
        if len(corr) == 2:
            for k in ("spearman", "partial_spearman"):
                out[f"diff_{k}_{setting}"] = corr["unigram"][k] - corr["bpe"][k]
        if not fixed:
            c = best(corpus, r, weighting, smoother, "char", setting, target)
            if c:
                out[f"CE_H_char_{setting}"] = c["ce_H"]
                for t in TOKS:
                    out[f"CE_H_{t}_minus_char_{setting}"] = primary[f"CE_H_{t}_{setting}"] - c["ce_H"]
    return out


def summarise(values: list[float], reps: list[int]) -> dict:
    v = np.array(values, dtype=float)
    ok = v[np.isfinite(v)]
    n = len(ok)
    row = {f"r{i}": np.nan for i in range(5)}
    row.update({f"r{r}": x for r, x in zip(reps, v)})
    mean = float(ok.mean()) if n else np.nan
    sd = float(ok.std(ddof=1)) if n > 1 else np.nan
    row.update(mean=mean, sd=sd, n=n, df=max(n - 1, 0))
    for level in (95, 90):
        half = stats.t.ppf(0.5 + level / 200, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
        row[f"ci{level}_lo"], row[f"ci{level}_hi"] = mean - half, mean + half
    row["majority_sign_count"] = int(max((ok > 0).sum(), (ok < 0).sum())) if n else 0
    row["p_raw"] = float(stats.ttest_1samp(ok, 0.0).pvalue) if n > 1 else np.nan
    missing = [r for r in range(5) if not np.isfinite(row[f"r{r}"])]
    row["missing_reps"] = " ".join(map(str, missing))
    row["flag"] = f"only {n} of 5 replicates (unbracketed, missing or not requested)" if missing else ""
    return row


def holm(p: np.ndarray, family: int) -> np.ndarray:
    """Holm step-down over a family of the given size (missing p values stay NaN but count)."""
    out = np.full(len(p), np.nan)
    idx = [i for i in np.argsort(p) if np.isfinite(p[i])]
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (family - rank) * p[i])
        out[i] = min(running, 1.0)
    return out


def verdict(row) -> str:
    if row["n"] < 2:    # no value: the budget is not bracketed by any pair of V (never extrapolated)
        return "not evaluable"
    if row["ci90_lo"] >= -0.02 and row["ci90_hi"] <= 0.02:
        return "equivalent"
    if row["p_holm"] < 0.05:
        return "BPE better" if row["mean"] < 0 else "unigram tokenizer better"
    return "undecided"


def contrast_table(corpora, reps) -> pd.DataFrame:
    frames = []
    for corpus in corpora:
        t0 = time.time()
        per = {variant: {r: primary_values(corpus, r, variant) for r in reps} for variant in VARIANTS}
        for variant in VARIANTS:
            rows = [{"variant": variant, "confirmatory": variant == "primary", "corpus": corpus, "contrast": c,
                     **summarise([per[variant][r][c] for r in reps], reps)} for c in PRIMARY_IDS]
            df = pd.DataFrame(rows)
            df["p_holm"] = holm(df["p_raw"].to_numpy(), len(PRIMARY_IDS))
            df["verdict"] = df.apply(verdict, axis=1)
            frames.append(df)
        comp = {r: component_values(corpus, r, per["primary"][r], per["type_weighted"][r]) for r in reps}
        names = list(dict.fromkeys(k for r in reps for k in comp[r]))
        frames.append(pd.DataFrame([
            {"variant": "components", "confirmatory": False, "corpus": corpus, "contrast": c,
             **summarise([comp[r].get(c, np.nan) for r in reps], reps)} for c in names]))
        logger.info(f"contrasts {corpus}: {time.time() - t0:.1f}s")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- 3. bracketing
def bracketing_table(corpora, reps) -> pd.DataFrame:
    rows = []
    for corpus in corpora:
        for r in reps:
            for variant in ("primary", "witten_bell", "type_weighted"):
                weighting, smoother, target = VARIANTS[variant]
                vs = core.available_vs(corpus, r, weighting)
                for tok in TOKS:
                    for setting, (n, B) in FIXED.items():
                        m = matched(corpus, r, weighting, smoother, tok, setting, target)
                        rows.append({"corpus": corpus, "replicate": r, "weighting": weighting,
                                     "smoother": smoother, "tokenizer": tok, "order": n, "budget": B,
                                     "bracketed": m is not None,
                                     **{k: (m[k] if m else np.nan) for k in ("V_lo", "V_hi", "lam", "n_brackets")},
                                     "n_V_available": len(vs),
                                     "alternatives": json.dumps(m["alternatives"]) if m else ""})
                    for setting, B in BEST.items():
                        m = best(corpus, r, weighting, smoother, tok, setting, target)
                        rows.append({"corpus": corpus, "replicate": r, "weighting": weighting,
                                     "smoother": smoother, "tokenizer": tok, "order": 0, "budget": B,
                                     "bracketed": m is not None, "best_V": m["V"] if m else np.nan,
                                     "best_order": m["n"] if m else np.nan, "n_V_available": len(vs)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. bootstrap
def doc_matrix(corpus, r, words, splits) -> sparse.csr_matrix:
    """Words x documents count matrix over all documents (also empty ones) of the given splits."""
    ids = json.loads((core.DATA / "doc_ids.json").read_text())[corpus][str(r)]
    dc = pd.read_parquet(core.DATA / f"doc_counts_{corpus}_r{r}.parquet")
    docs = pd.MultiIndex.from_tuples([(s, d) for s in splits for d in ids[s]])
    dc = dc[dc["split"].isin(splits)]
    col = docs.get_indexer(pd.MultiIndex.from_arrays([dc["split"].astype(str), dc["doc_id"]]))
    assert (col >= 0).all(), "document missing from doc_ids.json"
    row = pd.Index(words).get_indexer(dc["word"])
    keep = row >= 0
    return sparse.csr_matrix((dc["count"].to_numpy(np.float64)[keep], (row[keep], col[keep])),
                             shape=(len(words), len(docs)))


def bootstrap_table(corpora, reps) -> pd.DataFrame:
    rows = []
    for corpus in corpora:
        for r in reps:
            t0 = time.time()
            for variant, splits in (("primary", ["train", "dev", "test"]), ("y_devtest", ["dev", "test"])):
                weighting, smoother, target = VARIANTS[variant]
                sets = Sets.get(corpus, r, target)
                X = doc_matrix(corpus, r, sets.words, splits)
                assert np.array_equal(np.asarray(X.sum(axis=1)).ravel(), sets.df_eval[target].to_numpy()), \
                    f"document counts do not add up to {target} ({corpus} r{r})"
                n_docs = X.shape[1]
                draws = np.random.default_rng(20000 + r).multinomial(n_docs, np.full(n_docs, 1 / n_docs),
                                                                     size=N_BOOT)
                Y = np.asarray(X @ draws.T.astype(np.float64))  # eval words x resamples
                ystar = {s: Y[sets.idx[s]] for s in TEST_SETS}
                del Y

                def boot(m, s):
                    delta = m["unigram"]["q"][s] - m["bpe"]["q"][s]
                    return (core.gap(m["bpe"]["q"][s], m["unigram"]["q"][s], sets.y[s]),
                            (delta @ ystar[s]) / ystar[s].sum(axis=0))

                results = {}
                for setting in FIXED:
                    m = {t: matched(corpus, r, weighting, smoother, t, setting, target) for t in TOKS}
                    if all(m.values()):
                        g = {s: boot(m, s) for s in TEST_SETS}
                        results[f"G_H_{setting}"] = g["H"]
                        results[f"I_{setting}"] = (g["Hm"][0] - g["Im"][0], g["Hm"][1] - g["Im"][1])
                for setting in BEST:
                    m = {t: best(corpus, r, weighting, smoother, t, setting, target) for t in TOKS}
                    if all(m.values()):
                        results[f"G_H_{setting}"] = boot(m, "H")
                for c in PRIMARY_IDS:
                    point, dist = results.get(c, (np.nan, None))
                    lo, mean, hi = ((*np.percentile(dist, [2.5]), dist.mean(), *np.percentile(dist, [97.5]))
                                    if dist is not None else (np.nan,) * 3)
                    rows.append({"variant": variant, "corpus": corpus, "replicate": r, "contrast": c,
                                 "point": point, "boot_mean": mean, "q2.5": lo, "q97.5": hi,
                                 "n_documents": n_docs, "n_resamples": N_BOOT})
            logger.info(f"bootstrap {corpus} r{r}: {time.time() - t0:.1f}s")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5. per type
def per_type_table(corpora, reps) -> pd.DataFrame:
    weighting, smoother, target = VARIANTS["primary"]
    frames = []
    for corpus in corpora:
        for r in reps:
            sets = Sets.get(corpus, r, target)
            ev = sets.df_eval
            df = pd.DataFrame({
                "corpus": corpus, "replicate": r,
                "set": np.where(ev["in_W"], "withheld", "matched_in_training"),
                "half": np.where(ev["half"] == 0, "development", "test"),
                "word": sets.words, "y": ev["y"].to_numpy(), "length": sets.length,
                "partner": ev["partner"].to_numpy()})
            path = core.DATA / f"morph_{corpus}_r{r}.parquet"
            if path.exists():
                morph = pd.read_parquet(path, columns=["word", "morph_group"]).drop_duplicates("word")
                # the morphology files list withheld words only
                df["morphology"] = df["word"].map(morph.set_index("word")["morph_group"]).fillna("not_applicable")
                df.loc[(df["set"] == "withheld") & (df["morphology"] == "not_applicable"), "morphology"] = "not_computed"
            else:
                logger.warning(f"{path.name} absent: morphology = not_computed (rerun later)")
                df["morphology"] = "not_computed"
            for tok in TOKS:
                for setting in FIXED:
                    lp = np.full(len(df), np.nan)
                    lq = np.full(len(df), np.nan)
                    m = matched(corpus, r, weighting, smoother, tok, setting, target)
                    if m:
                        n = FIXED[setting][0]
                        lo = core.unit_lp(corpus, r, weighting, m["V_lo"], tok, n, smoother)[1]
                        hi = core.unit_lp(corpus, r, weighting, m["V_hi"], tok, n, smoother)[1]
                        lp = (1 - m["lam"]) * lo + m["lam"] * hi
                        # test half: withheld words are conditioned within H, partners within Im
                        lq[sets.idx["H"]] = m["q"]["H"]
                        lq[sets.idx["Im"]] = m["q"]["Im"]
                    df[f"log2p_{tok}_{setting}"] = lp
                    df[f"log2q_{tok}_{setting}"] = lq
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- 6. export
def clean(o):
    """NaN -> None, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def export(outdir: Path) -> Path:
    per = pd.read_parquet(outdir / "per_type_primary.parquet")
    con = pd.read_csv(outdir / "contrasts.csv", keep_default_na=False, na_values=[""])
    pred = {f"predict_{t}_{s}": f"log2p_{t}_{s}" for s in FIXED for t in TOKS}
    datasets = []
    for corpus, g in per[per["half"] == "test"].groupby("corpus", sort=False):
        cols = {"input": g["word"].tolist(), "output": g["y"].astype(str).tolist(),
                "metadata_fold": g["replicate"].tolist(), "metadata_set": g["set"].tolist(),
                "metadata_morphology": g["morphology"].astype(str).tolist()}
        cols.update({k: [str(round(x, 4)) if np.isfinite(x) else "not_bracketed" for x in g[c].tolist()]
                     for k, c in pred.items()})
        datasets.append({"dataset": corpus, "examples": [dict(zip(cols, row)) for row in zip(*cols.values())]})
    frozen = W / "frozen_predictions_2026-12-23.json"
    meta = {
        "method_name": "BPE vs unigram-LM subword n-gram models on withheld word types",
        "sign_convention": "G = score(BPE) - score(unigram tokenizer), score = conditional cross-entropy in bits; "
                           "positive = unigram tokenizer predicts better",
        "frozen_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "sentencepiece_version": sentencepiece.__version__,
        "primary_contrasts": con[con["variant"] == "primary"].to_dict("records"),
    }
    extra = outdir / "extra_metadata.json"
    if extra.exists():
        meta.update(json.loads(extra.read_text()))
    path = W / "method_out.json" if outdir == W / "results" else outdir / "method_out.json"
    path.write_text(json.dumps({"metadata": clean(meta), "datasets": datasets},
                               separators=(",", ":"), allow_nan=False))
    n = sum(len(d["examples"]) for d in datasets)
    logger.info(f"wrote {path.relative_to(W)}: {n} examples, {path.stat().st_size / 1e6:.1f} MB")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", nargs="+", default=CORPORA, choices=CORPORA)
    ap.add_argument("--reps", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--export", action="store_true", help="only rebuild method_out.json from the outdir")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir = (outdir if outdir.is_absolute() else W / outdir).resolve()
    assert outdir.is_relative_to(W), f"--outdir must be inside {W}"
    outdir.mkdir(parents=True, exist_ok=True)
    (W / "logs").mkdir(exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")
    logger.add(W / "logs" / "analyse.log", level="INFO")
    if args.export:
        export(outdir)
        return
    t0 = time.time()
    steps = [("grid.parquet", grid_table), ("contrasts.csv", contrast_table),
             ("bracketing.csv", bracketing_table), ("bootstrap.csv", bootstrap_table),
             ("per_type_primary.parquet", per_type_table)]
    for name, fn in steps:
        t = time.time()
        df = fn(args.corpora, args.reps)
        if name.endswith(".csv"):
            df.to_csv(outdir / name, index=False)
        else:
            df.to_parquet(outdir / name, index=False)
        logger.info(f"wrote {name}: {len(df)} rows in {time.time() - t:.1f}s")
        if name == "bracketing.csv":
            bracket = df
    export(outdir)
    miss = bracket[~bracket["bracketed"]]
    if len(miss):
        cols = ["corpus", "replicate", "weighting", "smoother", "tokenizer", "order", "budget"]
        logger.warning(f"{len(miss)} unbracketed or unfilled settings (order 0 = best-within-budget):\n"
                       f"{miss[cols].to_string(index=False, max_rows=60)}")
    else:
        logger.info("all needed settings bracketed")
    if (bracket["n_V_available"] < len(core.ALL_VS)).any():
        logger.warning("INCOMPLETE GRID: some replicates have fewer than 13 values of V")
    logger.info(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
