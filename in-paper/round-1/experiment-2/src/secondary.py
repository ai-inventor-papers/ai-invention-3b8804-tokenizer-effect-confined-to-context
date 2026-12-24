"""Secondary analyses (outside the Holm family). Run after the grid; uses core.py.

    .venv/bin/python secondary.py [--corpora ...] [--reps ...] [--outdir results]

Per corpus and replicate, then mean and t 95% CI over replicates (corpora never pooled).
(b) MorphyNet groups and suffix boundaries, (b2) frequency bands, (c) pieces / counts / back-off levels,
(e) sensitivity: KN discounts re-tuned jointly with the exponent on the development-half withheld types,
plus the tokenizer overlap table. Parts (c)/(e) are cached per replicate in <outdir>/parts/.
G = CE(BPE) - CE(unigram tokenizer); delta(w) = log2 Q_uni(w) - log2 Q_bpe(w).
"""
import os

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece as spm
from loguru import logger
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import t as tdist

import core
import ngram
import scoring
import tokenizers as tk

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPM_DIR = ROOT / "scratch" / "spm"
TOKS = ("bpe", "unigram")
SETTINGS = {"order2_20k": (2, 20000), "order2_50k": (2, 50000), "order3_200k": (3, 200000)}
MAIN = "order2_50k"
MECH = ("order2_50k", "order3_200k")
BANDS = (("1", 1, 1), ("2-4", 2, 4), ("5-19", 5, 19), ("20-99", 20, 99), ("100+", 100, np.inf))
LN2 = np.log(2.0)
PART_VERSION = 1


def matched(c, r, tok, setting):
    n, B = SETTINGS[setting]
    return core.matched_size(c, r, "token", "kn", tok, n, B, target="y")


def pieces_of(unit, tok):
    """Per eval word: (piece ids, list of piece strings)."""
    ids = np.split(unit[f"seg_ids_{tok}"], np.cumsum(unit[f"seg_len_{tok}"])[:-1])
    pieces = [str(p) for p in unit[f"pieces_{tok}"]]
    return ids, pieces


def renorm(q):
    return q - logsumexp(q * LN2) / LN2


# ---------------------------------------------------------------- (b), (b2)
def part_morph(c, r, sets, ms, setting, rows_g, rows_b):
    H, y = sets.idx["H"], np.asarray(sets.y["H"], dtype=float)
    words = np.asarray(sets.words)[H]
    morph = pd.read_parquet(DATA / f"morph_{c}_r{r}.parquet").set_index("word").loc[list(words)]
    q_b, q_u = ms["bpe"]["q"]["H"], ms["unigram"]["q"]["H"]
    delta, f = q_u - q_b, y / y.sum()
    G = float(np.dot(f, delta))
    group, flag = morph.morph_group.to_numpy(), morph.sub_flag.to_numpy()
    masks = {g: group == g for g in ("base_in_training", "other_listed", "not_listed")}
    masks.update({f"base_in_training/{s}": flag == s for s in ("inflected", "derived")})
    total = 0.0
    for name, m in masks.items():
        contrib = float(np.dot(f[m], delta[m]))
        total += contrib if "/" not in name else 0.0
        within = float(np.dot(y[m] / y[m].sum(), renorm(q_u[m]) - renorm(q_b[m]))) if m.any() else np.nan
        rows_g.append(dict(corpus=c, replicate=r, setting=setting, group=name, n_types=int(m.sum()),
                           token_share=float(f[m].sum()), G_contribution=contrib, G_within_group=within))
    assert abs(total - G) < 1e-9, "morph group contributions do not sum to G"

    # suffix boundaries, V_nearest segmentations
    suffix = morph.suffix.to_numpy()
    sel = np.flatnonzero((group == "base_in_training") & (suffix != ""))
    hit = {}
    for tok in TOKS:
        ids, pieces = pieces_of(core.load_unit(c, r, "token", ms[tok]["V_nearest"]), tok)
        plen = np.array([len(p) for p in pieces])
        hit[tok] = np.array([(len(words[i]) - len(suffix[i])) in set(np.cumsum(plen[ids[H[i]]]).tolist())
                             for i in sel], dtype=bool)
    b, u = hit["bpe"], hit["unigram"]
    cases = {"all": np.ones(len(sel), bool), "both": b & u, "bpe_only": b & ~u,
             "unigram_only": ~b & u, "neither": ~b & ~u}
    for name, m in cases.items():
        i = sel[m]
        w = y[i] / y[i].sum() if len(i) else y[i]
        some = len(i) > 0
        rows_b.append(dict(
            corpus=c, replicate=r, setting=setting, case=name, n_types=int(m.sum()),
            share_of_types=float(m.mean()) if len(sel) else np.nan,
            boundary_rate_bpe=float(b[m].mean()) if some else np.nan,
            boundary_rate_unigram=float(u[m].mean()) if some else np.nan,
            mean_delta=float(delta[i].mean()) if some else np.nan,
            mean_abs_delta=float(np.abs(delta[i]).mean()) if some else np.nan,
            mean_delta_token_weighted=float(np.dot(w, delta[i])) if some else np.nan,
            mean_abs_delta_token_weighted=float(np.dot(w, np.abs(delta[i]))) if some else np.nan))


def part_bands(c, r, sets, ms, setting, rows_band, rows_top):
    contrib, ys, gap = {}, {}, {}
    for s in ("H", "Hm", "Im"):
        y = np.asarray(sets.y[s], dtype=float)
        contrib[s] = y / y.sum() * (ms["unigram"]["q"][s] - ms["bpe"]["q"][s])
        ys[s], gap[s] = y, float(contrib[s].sum())
    G, I = gap["H"], gap["Hm"] - gap["Im"]
    sum_g = sum_i = 0.0
    for name, lo, hi in BANDS:
        m = {s: (ys[s] >= lo) & (ys[s] <= hi) for s in ys}
        part = {s: float(contrib[s][m[s]].sum()) for s in ys}
        sum_g += part["H"]
        sum_i += part["Hm"] - part["Im"]
        rows_band.append(dict(corpus=c, replicate=r, setting=setting, band=name,
                              n_types_H=int(m["H"].sum()), token_share_H=float(ys["H"][m["H"]].sum() / ys["H"].sum()),
                              G_part=part["H"], I_part=part["Hm"] - part["Im"],
                              gap_Hm_part=part["Hm"], gap_Im_part=part["Im"]))
    assert abs(sum_g - G) < 1e-9 and abs(sum_i - I) < 1e-9, "band parts do not sum"
    top = np.argsort(-ys["H"], kind="stable")[:100]
    part = float(contrib["H"][top].sum())
    rows_top.append(dict(corpus=c, replicate=r, setting=setting, G=G, I=I, G_top100_part=part,
                         G_top100_share=part / G if G != 0 else np.nan,
                         token_share_top100=float(ys["H"][top].sum() / ys["H"].sum())))


# ---------------------------------------------------------------- (c), (e)
class Rebuild:
    """Tables of the (V, tokenizer) models of one replicate, rebuilt from the saved SentencePiece files."""

    def __init__(self, c, r):
        self.c, self.r = c, r
        df = pd.read_parquet(DATA / f"sets_{c}_r{r}.parquet", columns=["word", "train_reduced"])
        self.words = df.word.tolist()
        self.x = df.train_reduced.to_numpy(dtype=np.float64)
        self.cache = {}

    def tables(self, V, tok):
        if (V, tok) not in self.cache:
            unit = core.load_unit(self.c, self.r, "token", V)
            path = SPM_DIR / f"{core.UNITS.name}_{self.c}_r{self.r}_token_V{V}_{tok}.model"
            sp = spm.SentencePieceProcessor(model_file=str(path))
            pieces = [sp.id_to_piece(i) for i in range(1, sp.get_piece_size())]
            assert pieces == [str(p) for p in unit[f"pieces_{tok}"]], f"spm file differs from unit: {path.name}"
            t, wid, pos = ngram.flatten(tk.segment(sp, pieces, self.words))
            self.cache[(V, tok)] = ngram.Tables(t, wid, pos, self.x, len(self.words), len(pieces), nmax=5)
        return self.cache[(V, tok)]

    def model(self, V, tok, n):
        unit = core.load_unit(self.c, self.r, "token", V)
        m = ngram.Model(self.tables(V, tok), n, "kn")
        D = np.asarray(unit[f"D_{tok}"][n - 1, :n], dtype=np.float64)
        lp = m.logprob_words(D)[unit["eval_idx"]]
        err = float(np.max(np.abs(lp - unit[f"lp_{tok}_kn"][n - 1])))
        assert err < 1e-8, f"rebuilt model differs from stored lp by {err} ({self.c} r{self.r} V{V} {tok} n{n})"
        return m, D, unit["eval_idx"], lp


def mechanism(rb, sets, ms, setting):
    n, _ = SETTINGS[setting]
    rows = []
    for tok in TOKS:
        V = ms[tok]["V_nearest"]
        unit = core.load_unit(rb.c, rb.r, "token", V)
        m, D, eval_idx, _ = rb.model(V, tok, n)
        shares = m.mass_shares(D)[m.unit_of_position]
        assert np.allclose(shares.sum(axis=1), 1.0, atol=1e-8), "back-off shares do not sum to 1"
        T = m.tables
        npos = np.bincount(T.wid, minlength=T.n_words)
        word_share = np.stack([np.bincount(T.wid, weights=shares[:, k], minlength=T.n_words) / npos
                               for k in range(n + 1)], axis=1)[eval_idx]
        ids, _p = pieces_of(unit, tok)
        count = unit[f"piece_train_count_{tok}"]
        mean_count = np.array([count[i].mean() for i in ids])
        length = np.asarray(unit[f"seg_len_{tok}"], dtype=float)
        for s in ("H", "Im"):
            idx, y = sets.idx[s], np.asarray(sets.y[s], dtype=float)
            for weighting, w in (("token", y / y.sum()), ("type", np.full(len(y), 1.0 / len(y)))):
                row = dict(setting=setting, tokenizer=tok, set=s, weighting=weighting, V=int(V),
                           pieces_per_word=float(np.dot(w, length[idx])),
                           mean_piece_train_count=float(np.dot(w, mean_count[idx])))
                for k in range(n + 1):
                    row[f"word_mean_over_positions_share_backoff_level{k}"] = float(np.dot(w, word_share[idx, k]))
                rows.append(row)
    return rows


def retune(rb, sets, V, tok, n, a0, maxfun=150):
    """Jointly tune KN discounts and the exponent on W_dev; return (lp of eval words, a, info)."""
    m, D0, eval_idx, _ = rb.model(V, tok, n)
    T = m.tables
    dev_words = eval_idx[sets.idx["W_dev"]]
    y = np.asarray(sets.y["W_dev"], dtype=float)
    f = y / y.sum()
    slot = np.full(T.n_words, -1, dtype=np.int64)
    slot[dev_words] = np.arange(len(dev_words))
    at = slot[T.wid] >= 0
    pos_word = slot[T.wid[at]]
    keep, pos_unit = np.unique(m.unit_of_position[at], return_inverse=True)
    arrays = tuple(v[:, keep] for v in m._kn_arrays())
    best = dict(loss=np.inf, D=D0, a=a0)
    state = dict(n_eval=0, start=None)

    def fun(z):
        D, a = z[:-1].reshape(n, 3), float(z[-1])
        lpu = np.log2(m._kn_forward(D, arrays)[-1])
        lp = np.bincount(pos_word, weights=lpu[pos_unit], minlength=len(f))
        lq = scoring.log2q(lp, a)
        loss = float(-np.dot(f, lq))
        res = f - 2.0 ** lq
        w = np.bincount(pos_unit, weights=a * res[pos_word], minlength=len(keep))
        _, gD = m._loss_grad(D, arrays, w)
        state["n_eval"] += 1
        state["start"] = loss if state["start"] is None else state["start"]
        if loss < best["loss"]:
            best.update(loss=loss, D=D.copy(), a=a)
        return loss, np.append(gD.ravel(), -np.dot(res, lp))

    out = minimize(fun, np.append(D0.ravel(), a0), jac=True, method="L-BFGS-B",
                   bounds=list(ngram.BOUNDS) * n + [(0.0, 10.0)], options=dict(maxfun=maxfun))
    info = dict(ce_Wdev_start=state["start"], ce_Wdev_best=best["loss"], n_eval=state["n_eval"],
                converged=bool(out.success))
    return m.logprob_words(best["D"])[eval_idx], best["a"], info


def sensitivity(rb, sets, ms, setting):
    n, _ = SETTINGS[setting]
    q, ce_dev = {}, {}
    infos = []
    for tok in TOKS:
        m = ms[tok]
        ends = []
        for V in (m["V_lo"], m["V_hi"]):
            a0 = core.score_model(rb.c, rb.r, "token", V, tok, n, "kn", target="y")["a_W"]
            lp, a, info = retune(rb, sets, V, tok, n, a0)
            a_m = scoring.fit_exponent(lp[sets.idx["Hm_dev"]], sets.y["Hm_dev"])
            a_i = scoring.fit_exponent(lp[sets.idx["Im_dev"]], sets.y["Im_dev"])
            ends.append(({s: scoring.log2q(lp[sets.idx[s]], e) for s, e in (("H", a), ("Hm", a_m), ("Im", a_i))},
                         info["ce_Wdev_best"]))
            infos.append(dict(tokenizer=tok, V=int(V), a=a, **info))
        lam = m["lam"]
        q[tok] = {s: ends[0][0][s] + lam * (ends[1][0][s] - ends[0][0][s]) for s in ends[0][0]}
        ce_dev[tok] = ends[0][1] + lam * (ends[1][1] - ends[0][1])

    def stats(qq):
        gap = {s: scoring_gap(qq["bpe"][s], qq["unigram"][s], sets.y[s]) for s in ("H", "Hm", "Im")}
        return gap["H"], gap["Hm"] - gap["Im"]

    G0, I0 = stats({t: ms[t]["q"] for t in TOKS})
    G1, I1 = stats(q)
    row = dict(setting=setting, G_primary=G0, G_retuned=G1, I_primary=I0, I_retuned=I1)
    for tok in TOKS:
        y = np.asarray(sets.y["H"], dtype=float)
        row[f"ce_H_primary_{tok}"] = float(-np.dot(y / y.sum(), ms[tok]["q"]["H"]))
        row[f"ce_H_retuned_{tok}"] = float(-np.dot(y / y.sum(), q[tok]["H"]))
        row[f"ce_Wdev_primary_{tok}"] = float(ms[tok]["ce_Wdev"])
        row[f"ce_Wdev_retuned_{tok}"] = float(ce_dev[tok])
    return row, infos


def scoring_gap(q_bpe, q_uni, y):
    return float(core.gap(q_bpe, q_uni, y))


def part_models(c, r, sets, ms_all, parts_dir):
    """(c) and (e) for one replicate, cached; the key records the bracketing models used."""
    key = {"version": PART_VERSION,
           "units": {p.name: p.stat().st_mtime_ns for p in sorted(core.unit_path(c, r, "token", 1000).parent.glob(
               f"{c}_r{r}_token_V*.npz"))}}
    for st, ms in ms_all.items():
        key[st] = {t: [int(ms[t]["V_lo"]), int(ms[t]["V_hi"]), int(ms[t]["V_nearest"]), round(float(ms[t]["lam"]), 10)]
                   for t in TOKS}
    path = parts_dir / f"{c}_r{r}.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("key") == key:
            logger.info(f"{c} r{r}: parts (c)/(e) from cache")
            return old
    t0 = time.time()
    rb = Rebuild(c, r)
    out = dict(key=key, mechanism=[], sensitivity=[], retune=[])
    for st, ms in ms_all.items():
        if st in MECH:
            out["mechanism"] += [dict(corpus=c, replicate=r, **row) for row in mechanism(rb, sets, ms, st)]
        row, infos = sensitivity(rb, sets, ms, st)
        out["sensitivity"].append(dict(corpus=c, replicate=r, **row))
        out["retune"] += [dict(corpus=c, replicate=r, setting=st, **i) for i in infos]
    path.write_text(json.dumps(out))
    logger.info(f"{c} r{r}: parts (c)/(e) computed in {time.time() - t0:.0f}s")
    return out


def overlap(c, r, sets, ms):
    words = {}
    for tok in TOKS:
        ids, pieces = pieces_of(core.load_unit(c, r, "token", ms[tok]["V_nearest"]), tok)
        words[tok] = [tuple(pieces[j] for j in i) for i in ids]
    same = np.array([a == b for a, b in zip(words["bpe"], words["unigram"])])
    rows = []
    for s in ("H", "Im"):
        idx, y = sets.idx[s], np.asarray(sets.y[s], dtype=float)
        row = dict(corpus=c, replicate=r, setting=MAIN, set=s,
                   share_identical_types=float(same[idx].mean()),
                   share_identical_tokens=float(np.dot(y / y.sum(), same[idx])))
        for tok in TOKS:
            n_pieces = np.array([len(words[tok][i]) for i in idx], dtype=float)
            row[f"V_nearest_{tok}"] = int(ms[tok]["V_nearest"])
            row[f"pieces_per_word_types_{tok}"] = float(n_pieces.mean())
            row[f"pieces_per_word_tokens_{tok}"] = float(np.dot(y / y.sum(), n_pieces))
        rows.append(row)
    return rows


def summarise(rows, keys):
    """Long table: one line per (corpus, keys, metric) with per-replicate values, mean and t 95% CI."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    ids = ["corpus", *keys]
    long = df.melt(id_vars=ids + ["replicate"], var_name="metric", value_name="value")
    out = []
    for key, g in long.groupby(ids + ["metric"], sort=False):
        v = g.value.to_numpy(dtype=float)
        ok = v[np.isfinite(v)]
        n = len(ok)
        if n == 0:     # metric not defined for this key (e.g. back-off level above the order)
            continue
        mean = float(ok.mean()) if n else np.nan
        half = float(tdist.ppf(0.975, n - 1) * ok.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        row = dict(zip(ids + ["metric"], key))
        row.update({f"r{int(r)}": x for r, x in zip(g.replicate, v)})
        row.update(mean=mean, ci95_lo=mean - half, ci95_hi=mean + half, n_reps=n)
        out.append(row)
    res = pd.DataFrame(out)
    reps = sorted(col for col in res.columns if col[0] == "r" and col[1:].isdigit())
    return res[ids + ["metric", *reps, "mean", "ci95_lo", "ci95_hi", "n_reps"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpora", nargs="+", default=["wikitext", "gutenberg"])
    ap.add_argument("--reps", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    outdir = (ROOT / args.outdir).resolve()
    if not outdir.is_relative_to(ROOT):
        sys.exit(f"--outdir must be inside {ROOT}")
    (outdir / "parts").mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    logger.add(ROOT / "logs" / "secondary.log", level="INFO")

    rows = {k: [] for k in ("morph", "boundary", "bands", "top100", "mechanism", "sensitivity", "retune", "overlap")}
    missing, done = [], []
    for c in args.corpora:
        for r in args.reps:
            sets = core.Sets.get(c, r, target="y")
            ms_all = {}
            for st in SETTINGS:
                try:
                    ms = {t: matched(c, r, t, st) for t in TOKS}
                except FileNotFoundError as e:
                    ms, err = {}, str(e)
                    logger.warning(f"{c} r{r} {st}: missing unit ({err})")
                if ms and all(v is not None for v in ms.values()):
                    ms_all[st] = ms
                else:
                    missing.append(f"{c} r{r} {st}")
            if not ms_all:
                logger.warning(f"{c} r{r}: no setting bracketed yet, skipped")
                continue
            for st, ms in ms_all.items():
                part_morph(c, r, sets, ms, st, rows["morph"], rows["boundary"])
                part_bands(c, r, sets, ms, st, rows["bands"], rows["top100"])
            models = part_models(c, r, sets, ms_all, outdir / "parts")
            for k in ("mechanism", "sensitivity", "retune"):
                rows[k] += models[k]
            if MAIN in ms_all:
                rows["overlap"] += overlap(c, r, sets, ms_all[MAIN])
            done.append(f"{c} r{r}: {','.join(ms_all)}")

    tables = {
        "morph_groups": summarise(rows["morph"], ["setting", "group"]),
        "morph_boundaries": summarise(rows["boundary"], ["setting", "case"]),
        "bands": summarise(rows["bands"], ["setting", "band"]),
        "top100": summarise(rows["top100"], ["setting"]),
        "mechanism": summarise(rows["mechanism"], ["setting", "tokenizer", "set", "weighting"]),
        "sensitivity": summarise(rows["sensitivity"], ["setting"]),
        "retune_fits": pd.DataFrame(rows["retune"]),
        "tokenizer_overlap": summarise(rows["overlap"], ["setting", "set"]),
    }
    for name, df in tables.items():
        df.to_csv(outdir / f"secondary_{name}.csv", index=False)

    def digest(name, keys, where=None):
        df = tables[name]
        if df.empty:
            return []
        if where:
            df = df[df.metric.isin(where)]
        return json.loads(df[["corpus", *keys, "metric", "mean", "ci95_lo", "ci95_hi", "n_reps"]].to_json(orient="records"))

    summary = dict(
        sign_convention="G = CE(BPE) - CE(unigram tokenizer); positive = unigram tokenizer predicts better",
        status="secondary / exploratory, outside the Holm family", main_setting=MAIN,
        computed=done, not_bracketed=missing,
        morph_groups=[x for x in digest("morph_groups", ["setting", "group"]) if x["setting"] == MAIN],
        morph_boundaries=[x for x in digest("morph_boundaries", ["setting", "case"]) if x["setting"] == MAIN],
        bands=digest("bands", ["setting", "band"], ["G_part", "I_part"]),
        top100=digest("top100", ["setting"], ["G_top100_share"]),
        sensitivity=digest("sensitivity", ["setting"], ["G_primary", "G_retuned", "I_primary", "I_retuned"]),
        tokenizer_overlap=digest("tokenizer_overlap", ["setting", "set"]),
    )
    (outdir / "secondary.json").write_text(json.dumps(summary, indent=1))
    logger.info(f"wrote {outdir.relative_to(ROOT)}/secondary*; computed {len(done)} replicates, "
                f"{len(missing)} (replicate, setting) not bracketed")


if __name__ == "__main__":
    main()
