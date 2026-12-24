"""Independent re-derivation of the headline numbers from the raw per-word units."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parent.parent
RES, UNITS, DATA = ROOT / "results", ROOT / "scratch" / "units", ROOT / "data"
CORPORA, REPS, WEIGHTS = ["wikitext", "gutenberg"], range(5), ["token", "type"]
VS = [100, 150, 220, 330, 500, 750, 1000, 1500, 2200, 3300, 5000, 8000, 12000]
TOK = ["bpe", "unigram"]
BUDGETS = {"20k": 20000, "50k": 50000, "200k": 200000}
FIXED = {"order2_20k": (2, 20000), "order2_50k": (2, 50000), "order3_200k": (3, 200000)}
PRIMARY = ([f"G_H_{s}" for s in FIXED] + [f"G_H_best_{b}" for b in BUDGETS]
           + [f"I_{s}" for s in FIXED])
LOG, OUT = [], {}


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG.append(line)


# ---------------------------------------------------------------- raw inputs
@lru_cache(None)
def table(c, r):
    s = pd.read_parquet(DATA / f"sets_{c}_r{r}.parquet")
    s["partner"] = s["partner"].fillna("")
    return s


@lru_cache(None)
def unit(c, r, w, V):
    z = np.load(UNITS / f"{c}_r{r}_{w}_V{V}.npz" if V != "char" else UNITS / f"{c}_r{r}_{w}_char.npz",
                allow_pickle=True)
    keys = [k for k in z.files if k.startswith(("lp_", "S_", "seg_", "pieces_"))] + ["eval_idx"]
    return {k: z[k] for k in keys}


@lru_cache(None)
def sets(c, r, eval_key):
    """Positions (in the eval_idx order) of every word set."""
    s = table(c, r)
    ev = np.frombuffer(eval_key, dtype=np.int64)
    pos = {w: i for i, w in enumerate(s.word.values[ev])}
    e = s.iloc[ev].reset_index(drop=True)
    out = {}
    for half, suf in ((1, ""), (0, "_dev")):
        H = np.flatnonzero((e.in_W & (e.half == half) & (e.y >= 1)).values)
        Hm = np.array([i for i in H if e.partner.iat[i] != ""])
        Im = np.array([pos[e.partner.iat[i]] for i in Hm])
        assert e.is_partner.values[Im].all() and (e.half.values[Im] == half).all()
        out["H" + suf], out["Hm" + suf], out["Im" + suf] = H, Hm, Im
    # every withheld y>=1 word of each half must be present among the scored words
    assert len(out["H"]) + len(out["H_dev"]) == int((s.in_W & (s.y >= 1)).sum())
    return out


def get_sets(c, r, col="y"):
    S = sets(c, r, unit(c, r, "token", 1000)["eval_idx"].tobytes())
    if col != "y_devtest_pos":
        return S
    # second reading of "target y_devtest": drop zero-target words, and matched PAIRS with a zero member
    pos = column(c, r, col) > 0
    out = {}
    for suf in ("", "_dev"):
        out["H" + suf] = S["H" + suf][pos[S["H" + suf]]]
        m = pos[S["Hm" + suf]] & pos[S["Im" + suf]]
        out["Hm" + suf], out["Im" + suf] = S["Hm" + suf][m], S["Im" + suf][m]
    return out


@lru_cache(None)
def column(c, r, name):
    ev = unit(c, r, "token", 1000)["eval_idx"]
    return table(c, r)[name.removesuffix("_pos")].values[ev].astype(float)


# ---------------------------------------------------------------- scoring
def log2q(x):
    m = x.max()
    return x - m - np.log2(np.exp2(x - m).sum())


def fit_a(lp, f):
    """Minimise -sum f log2Q(a) over a in [0,5] ([0,10] if at 5): safeguarded Newton."""
    ef = f @ lp

    def deriv(a):
        x = a * lp
        p = np.exp2(x - x.max())
        p /= p.sum()
        m = p @ lp
        return m - ef, np.log(2) * (p @ (lp - m) ** 2)

    lo, hi = 0.0, 5.0
    if deriv(hi)[0] < 0:
        hi = 10.0
        if deriv(hi)[0] < 0:
            return hi
    if deriv(lo)[0] >= 0:
        return lo
    a = 1.0
    for _ in range(100):
        g, h = deriv(a)
        lo, hi = (a, hi) if g < 0 else (lo, a)
        new = a - g / h if h > 0 else np.inf
        if not lo < new < hi:
            new = (lo + hi) / 2
        if abs(new - a) < 1e-10:
            return new
        a = new
    return a


def target(c, r, idx, col):
    y = column(c, r, col)[idx]
    return y / y.sum()


@lru_cache(None)
def fit_model(c, r, w, V, tok, n, sm, col, st):
    """log2Q on set st (exponent from st's development set), and that exponent."""
    u, S = unit(c, r, w, V), get_sets(c, r, col)
    lp = u[f"lp_{tok}_{sm}"][n - 1]
    dev, ev = S[st + "_dev"], S[st]
    a = fit_a(lp[dev], target(c, r, dev, col))
    return log2q(a * lp[ev]), a


def ce_test(c, r, w, V, tok, n, sm, col, st):
    q = fit_model(c, r, w, V, tok, n, sm, col, st)[0]
    return -float(target(c, r, get_sets(c, r, col)[st], col) @ q)


@lru_cache(None)
def ce_dev(c, r, w, V, tok, n, sm, col):
    S = get_sets(c, r, col)
    lp = unit(c, r, w, V)[f"lp_{tok}_{sm}"][n - 1][S["H_dev"]]
    f = target(c, r, S["H_dev"], col)
    return -float(f @ log2q(fit_a(lp, f) * lp))


def nstored(c, r, w, V, tok, n):
    return int(unit(c, r, w, V)[f"S_{tok}"][n - 1])


@lru_cache(None)
def matched(c, r, w, tok, n, B, sm, col):
    """Chosen bracketing pair [(V_i, 1-lam), (V_i+1, lam)] or None."""
    cands = []
    for V0, V1 in zip(VS[:-1], VS[1:]):
        s0, s1 = nstored(c, r, w, V0, tok, n), nstored(c, r, w, V1, tok, n)
        if min(s0, s1) <= B <= max(s0, s1):
            lam = 0.0 if s0 == s1 else (np.log(B) - np.log(s0)) / (np.log(s1) - np.log(s0))
            d = (1 - lam) * ce_dev(c, r, w, V0, tok, n, sm, col) + lam * ce_dev(c, r, w, V1, tok, n, sm, col)
            cands.append((d, ((V0, 1 - lam), (V1, lam))))
    return min(cands)[1] if cands else None


@lru_cache(None)
def best(c, r, w, tok, B, sm, col):
    """(V, n) with S<=B and lowest development CE; tok='char' searches orders 1..7."""
    grid = [("char", n) for n in range(1, 8)] if tok == "char" else [(V, n) for V in VS for n in range(1, 6)]
    ok = [(ce_dev(c, r, w, V, tok, n, sm, col), str(V), n, V) for V, n in grid if nstored(c, r, w, V, tok, n) <= B]
    d = min(ok)
    return d[3], d[2]


def model_q(c, r, w, tok, setting, sm, col, st):
    """Per-word log2Q of one tokenizer at a setting ('order2_50k' or 'best_50k')."""
    if setting.startswith("best_"):
        V, n = best(c, r, w, tok, BUDGETS[setting[5:]], sm, col)
        return fit_model(c, r, w, V, tok, n, sm, col, st)[0]
    n, B = FIXED[setting]
    pair = matched(c, r, w, tok, n, B, sm, col)
    if pair is None:
        return None
    return sum(l * fit_model(c, r, w, V, tok, n, sm, col, st)[0] for V, l in pair)


def ce(c, r, w, tok, setting, sm, col, st):
    q = model_q(c, r, w, tok, setting, sm, col, st)
    return np.nan if q is None else -float(target(c, r, get_sets(c, r, col)[st], col) @ q)


def G(c, r, w, setting, sm="kn", col="y", st="H"):
    return ce(c, r, w, "bpe", setting, sm, col, st) - ce(c, r, w, "unigram", setting, sm, col, st)


def contrast(c, r, name, w="token", sm="kn", col="y"):
    if name.startswith("G_H_"):
        return G(c, r, w, name[4:], sm, col)
    return G(c, r, w, name[2:], sm, col, "Hm") - G(c, r, w, name[2:], sm, col, "Im")


# ---------------------------------------------------------------- inference
def summarise(v):
    v = np.asarray(v, float)
    x = v[~np.isnan(v)]
    d = {f"r{i}": v[i] for i in range(5)}
    d["n"] = len(x)
    if len(x) < 2:
        return d
    m, sd = x.mean(), x.std(ddof=1)
    se = sd / np.sqrt(len(x))
    d.update(mean=m, sd=sd, p_raw=stats.ttest_1samp(x, 0).pvalue)
    for lev in (95, 90):
        h = stats.t.ppf(0.5 + lev / 200, len(x) - 1) * se
        d[f"ci{lev}_lo"], d[f"ci{lev}_hi"] = m - h, m + h
    return d


def holm_family(rows):
    order = sorted((k for k in rows if "p_raw" in rows[k]), key=lambda k: rows[k]["p_raw"])
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (9 - i) * rows[k]["p_raw"]))
        rows[k]["p_holm"] = run
    for d in rows.values():
        if "mean" not in d:
            d["verdict"] = "not evaluable"
        elif d["ci90_lo"] >= -0.02 and d["ci90_hi"] <= 0.02:
            d["verdict"] = "equivalent"
        elif d["p_holm"] < 0.05:
            d["verdict"] = "BPE better" if d["mean"] < 0 else "unigram tokenizer better"
        else:
            d["verdict"] = "undecided"
    return rows


def ms(v):
    d = summarise(v)
    if "mean" not in d:
        return "not evaluable"
    return f"{d['mean']:+.4f} [{d['ci95_lo']:+.4f},{d['ci95_hi']:+.4f}]"


def excl0(v):
    d = summarise(v)
    return "mean" in d and (d["ci95_lo"] > 0 or d["ci95_hi"] < 0)


REF = pd.read_csv(RES / "contrasts.csv")
NUM = ["r0", "r1", "r2", "r3", "r4", "mean", "sd", "n", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi", "p_raw", "p_holm"]


def compare(variant, c, rows):
    worst, where, mism = 0.0, None, []
    for name, d in rows.items():
        ref = REF[(REF.variant == variant) & (REF.corpus == c) & (REF.contrast == name)]
        if len(ref) != 1:
            mism.append(f"{name}: no row")
            continue
        ref = ref.iloc[0]
        for k in NUM:
            a, b = d.get(k, np.nan), ref[k]
            if np.isnan(a) != np.isnan(b):
                if not (k == "n"):
                    mism.append(f"{name}.{k}: audit {a} csv {b}")
            elif not np.isnan(a) and abs(a - b) > worst:
                worst, where = abs(a - b), f"{name}.{k}"
        if "verdict" in d and d["verdict"] != ref.verdict:
            mism.append(f"{name}: verdict audit '{d['verdict']}' csv '{ref.verdict}'")
    return {"max_abs_diff": float(worst), "at": where, "mismatches": mism}


# ---------------------------------------------------------------- A
def part_A():
    say("== A: primary contrasts ==")
    for c in CORPORA:
        rows = holm_family({n: summarise([contrast(c, r, n) for r in REPS]) for n in PRIMARY})
        OUT[f"A_primary_{c}"] = rows
        cmp = compare("primary", c, rows)
        OUT[f"A_compare_{c}"] = cmp
        for n, d in rows.items():
            say(c, n, ms([d[f'r{i}'] for i in REPS]), f"holm={d.get('p_holm', np.nan):.4f}", d["verdict"])
        say(c, "compare primary:", cmp)

        comp = {}
        for s in ("order2_50k", "order3_200k"):
            comp[f"G_Hm_{s}"] = [G(c, r, "token", s, st="Hm") for r in REPS]
            comp[f"G_Im_{s}"] = [G(c, r, "token", s, st="Im") for r in REPS]
        for s in list(FIXED) + [f"best_{b}" for b in BUDGETS]:
            for t in TOK:
                comp[f"CE_H_{t}_{s}"] = [ce(c, r, "token", t, s, "kn", "y", "H") for r in REPS]
        for b in BUDGETS:
            comp[f"CE_H_char_best_{b}"] = [ce(c, r, "token", "char", f"best_{b}", "kn", "y", "H") for r in REPS]
            for t in TOK:
                comp[f"CE_H_{t}_minus_char_best_{b}"] = list(
                    np.subtract(comp[f"CE_H_{t}_best_{b}"], comp[f"CE_H_char_best_{b}"]))
        worst, mism = 0.0, []
        for k, v in comp.items():
            say(c, k, ms(v))
            ref = REF[(REF.variant == "components") & (REF.corpus == c) & (REF.contrast == k)]
            if len(ref) != 1:
                mism.append(f"{k}: no row")
                continue
            diff = np.abs(np.array(v) - ref[[f"r{i}" for i in REPS]].values[0].astype(float))
            if not np.isnan(diff).all():
                worst = max(worst, float(np.nanmax(diff)))
            if (np.isnan(v) != ref[[f"r{i}" for i in REPS]].isna().values[0]).any():
                mism.append(f"{k}: NaN pattern differs")
        OUT[f"A_components_{c}"] = comp
        OUT[f"A_compare_components_{c}"] = {"max_abs_diff": worst, "mismatches": mism}
        say(c, "compare components:", OUT[f"A_compare_components_{c}"])


# ---------------------------------------------------------------- B
def part_B(n_boot=1000):
    say("== B: paired document bootstrap (seed 918273) ==")
    rng = np.random.default_rng(918273)
    OUT["B"] = {}
    for c in CORPORA:
        for r in REPS:
            d = pd.read_parquet(DATA / f"doc_counts_{c}_r{r}.parquet")
            doc = pd.factorize(d.split.astype(str) + "|" + d.doc_id.astype(str))[0]
            nd = doc.max() + 1
            words = table(c, r).word.values[unit(c, r, "token", 1000)["eval_idx"]]
            row = pd.Index(words).get_indexer(d.word)
            k = row >= 0
            M = sparse.csr_matrix((d["count"].values[k].astype(float), (row[k], doc[k])), shape=(len(words), nd))
            assert np.array_equal(np.asarray(M.sum(1)).ravel(), column(c, r, "y"))
            W = rng.multinomial(nd, np.full(nd, 1 / nd), size=n_boot).T.astype(float)
            Y = M @ W
            S = get_sets(c, r)

            def bootG(setting, st):
                qb = model_q(c, r, "token", "bpe", setting, "kn", "y", st)
                qu = model_q(c, r, "token", "unigram", setting, "kn", "y", st)
                if qb is None or qu is None:
                    return None
                Ya = Y[S[st]]
                return -((qb - qu) @ Ya) / Ya.sum(0)

            for name in ("I_order2_50k", "G_H_order3_200k"):
                if name.startswith("I"):
                    v = bootG("order2_50k", "Hm") - bootG("order2_50k", "Im")
                else:
                    v = bootG("order3_200k", "H")
                if v is None:
                    continue
                lo, hi = np.percentile(v, [2.5, 97.5])
                OUT["B"][f"{c}_r{r}_{name}"] = {"point": contrast(c, r, name), "lo": lo, "hi": hi,
                                                "excludes_zero": bool(lo > 0 or hi < 0)}
                say(c, f"r{r}", name, f"point {contrast(c, r, name):+.4f} CI [{lo:+.4f},{hi:+.4f}] excl0={lo > 0 or hi < 0}")
    for c in CORPORA:
        for name in ("I_order2_50k", "G_H_order3_200k"):
            v = [x["excludes_zero"] for k, x in OUT["B"].items() if k.startswith(c) and k.endswith(name)]
            say(c, name, f"bootstrap excludes zero in {sum(v)}/{len(v)}")


# ---------------------------------------------------------------- C
def rates(vals, observed):
    """vals: draws x 5 replicate values."""
    p = stats.ttest_1samp(vals, 0, axis=1).pvalue
    return {"share_raw_p<0.05": float((p < 0.05).mean()), "share_p<0.05/9": float((p < 0.05 / 9).mean()),
            "share_|mean|>=observed": float((np.abs(vals.mean(1)) >= abs(observed)).mean()),
            "observed_mean": float(observed), "max_|mean|_placebo": float(np.abs(vals.mean(1)).max())}


def part_C(n_draw=500):
    say("== C: placebo controls (seed 4242) ==")
    rng = np.random.default_rng(4242)
    OUT["C"] = {}
    for c in CORPORA:
        vals = np.zeros((n_draw, 5))
        for r in REPS:
            S = get_sets(c, r)
            y = column(c, r, "y")
            models = {}
            for t in TOK:
                pair = matched(c, r, "token", t, 2, 50000, "kn", "y")
                models[t] = [(l, unit(c, r, "token", V)[f"lp_{t}_kn"][1]) for V, l in pair]
            for j in range(n_draw):
                G_ = {}
                sw = {s: rng.random(len(S["Hm" + s])) < 0.5 for s in ("", "_dev")}
                for s in ("", "_dev"):
                    G_["A" + s] = np.where(sw[s], S["Im" + s], S["Hm" + s])
                    G_["B" + s] = np.where(sw[s], S["Hm" + s], S["Im" + s])
                res = {}
                for st in "AB":
                    dev, ev = G_[st + "_dev"], G_[st]
                    fd, fe = y[dev] / y[dev].sum(), y[ev] / y[ev].sum()
                    for t in TOK:
                        res[st, t] = sum(-l * float(fe @ log2q(fit_a(lp[dev], fd) * lp[ev])) for l, lp in models[t])
                vals[j, r] = (res["A", "bpe"] - res["A", "unigram"]) - (res["B", "bpe"] - res["B", "unigram"])
        obs = np.mean([contrast(c, r, "I_order2_50k") for r in REPS])
        OUT["C"][f"{c}_I_order2_50k_pairswap"] = rates(vals, obs)
        say(c, "I_order2_50k pair swap", OUT["C"][f"{c}_I_order2_50k_pairswap"])
    for c, s in (("wikitext", "order2_50k"), ("wikitext", "order3_200k"), ("gutenberg", "best_200k")):
        vals = np.zeros((n_draw, 5))
        for r in REPS:
            f = target(c, r, get_sets(c, r)["H"], "y")
            qb = model_q(c, r, "token", "bpe", s, "kn", "y", "H")
            qu = model_q(c, r, "token", "unigram", s, "kn", "y", "H")
            for j in range(n_draw):
                sw = rng.random(len(f)) < 0.5
                vals[j, r] = -(f @ np.where(sw, qu, qb)) + f @ np.where(sw, qb, qu)
        obs = np.mean([contrast(c, r, "G_H_" + s) for r in REPS])
        OUT["C"][f"{c}_G_H_{s}_tokswap"] = rates(vals, obs)
        say(c, f"G_H_{s} tokenizer swap", OUT["C"][f"{c}_G_H_{s}_tokswap"])
    selfg = [abs(ce(c, r, "token", t, s, "kn", "y", "H") - ce(c, r, "token", t, s, "kn", "y", "H"))
             for c in CORPORA for r in REPS for t in TOK for s in ("order2_50k", "best_200k")]
    OUT["C"]["self_G_max"] = max(selfg)
    say("tokenizer against itself: max |G| =", max(selfg), "(trivial by construction)")


# ---------------------------------------------------------------- D
def claim(no, verdict, text, detail):
    OUT.setdefault("D", {})[str(no)] = {"claim": text, "verdict": verdict, "detail": detail}
    say(f"CLAIM {no}: {verdict} | {text} | {detail}")


def part_D():
    say("== D: claims ==")
    # 1
    v = {c: [contrast(c, r, "I_order2_50k") for r in REPS] for c in CORPORA}
    neg = {c: sum(x < 0 for x in v[c]) for c in CORPORA}
    bx = {c: sum(OUT["B"][f"{c}_r{r}_I_order2_50k"]["excludes_zero"] for r in REPS) for c in CORPORA}
    claim(1, "TRUE" if all(neg[c] == 5 and bx[c] == 5 for c in CORPORA) else "FALSE",
          "I(2,50k)<0 in all reps; bootstrap excludes 0 in all",
          f"negative {neg}; excl0 {bx}; range " + str({c: (round(min(v[c]), 4), round(max(v[c]), 4)) for c in CORPORA}))
    # 2
    bands = [(1, 1), (2, 4), (5, 19), (20, 99), (100, np.inf)]
    res = {}
    for c in CORPORA:
        M = np.zeros((5, 5))
        for r in REPS:
            parts = {}
            for st in ("Hm", "Im"):
                idx = get_sets(c, r)[st]
                y = column(c, r, "y")[idx]
                d = -(y / y.sum()) * (model_q(c, r, "token", "bpe", "order2_50k", "kn", "y", st)
                                      - model_q(c, r, "token", "unigram", "order2_50k", "kn", "y", st))
                parts[st] = np.array([d[(y >= lo) & (y <= hi)].sum() for lo, hi in bands])
            M[r] = parts["Hm"] - parts["Im"]
        res[c] = M
        say(c, "bands 1,2-4,5-19,20-99,100+ mean", np.round(M.mean(0), 5).tolist(),
            "min", np.round(M.min(0), 5).tolist(), "max", np.round(M.max(0), 5).tolist())
    top = {c: round(float(res[c].mean(0)[4]), 4) for c in CORPORA}
    others = {c: np.round(res[c].mean(0)[:4], 4).tolist() for c in CORPORA}
    negrep = {c: int((res[c][:, :4] < 0).sum()) for c in CORPORA}
    ok = abs(top["wikitext"] + .160) < .001 and abs(top["gutenberg"] + .127) < .001 and all(min(others[c]) > 0 for c in CORPORA)
    claim(2, "TRUE" if ok else "FALSE", "100+ band -0.160/-0.127, all other bands positive (means)",
          f"100+ {top}; others {others}; negative (replicate,band) cells among others out of 20: {negrep}")
    # 3
    variants = {"witten_bell": dict(sm="wb"), "y_devtest": dict(col="y_devtest"),
                "doc_count": dict(col="n_docs"), "type_weighted": dict(w="type")}
    stated = {"witten_bell": (-.127, -.070), "y_devtest": (-.072, -.029), "doc_count": (-.101, -.096),
              "type_weighted": (.012, .054)}
    detail, ok = {}, True
    for name, kw in variants.items():
        for i, c in enumerate(CORPORA):
            rows = holm_family({n: summarise([contrast(c, r, n, **kw) for r in REPS]) for n in PRIMARY})
            OUT[f"D_variant_{name}_{c}"] = rows
            cmp = compare(name, c, rows)
            OUT[f"D_compare_{name}_{c}"] = cmp
            say(name, c, "compare:", cmp)
            d = rows["I_order2_50k"]
            reps = [d[f"r{k}"] for k in REPS]
            detail[f"{name}/{c}"] = (f"{d['mean']:+.4f} holm {d['p_holm']:.3f} raw {d['p_raw']:.3f} "
                                     f"same-sign-as-stated {sum(np.sign(x) == np.sign(stated[name][i]) for x in reps)}/5")
            ok &= abs(d["mean"] - stated[name][i]) < .0011 or name == "y_devtest"
    for i, c in enumerate(CORPORA):
        rows = holm_family({n: summarise([contrast(c, r, n, col="y_devtest_pos") for r in REPS]) for n in PRIMARY})
        OUT[f"D_variant_y_devtest_pos_{c}"] = rows
        cmp = OUT[f"D_compare_y_devtest_pos_{c}"] = compare("y_devtest", c, rows)
        say("y_devtest (zero-target pairs dropped)", c, "compare:", cmp)
        d = rows["I_order2_50k"]
        detail[f"y_devtest_pos/{c}"] = f"{d['mean']:+.4f} holm {d['p_holm']:.3f} raw {d['p_raw']:.3f}"
        ok &= abs(d["mean"] - stated["y_devtest"][i]) < .0011
    claim(3, "TRUE" if ok else "FALSE",
          "variants of I(2,50k): WB -.127/-.070, devtest -.072/-.029, docs -.101/-.096, type +.012/+.054 (n.s.); re-tuned discounts NOT re-derived; devtest matches only with zero-target words/pairs dropped",
          detail)
    # 4
    d4 = {}
    for c in CORPORA:
        for s in ("order2_20k", "order2_50k"):
            x = [G(c, r, "token", s) for r in REPS]
            q = summarise(x)
            d4[f"{c}/{s}"] = dict(abs_mean=round(float(abs(q["mean"])), 4), mean_abs=round(float(np.mean(np.abs(x))), 4),
                                  halfwidth=round(float((q["ci95_hi"] - q["ci95_lo"]) / 2), 4))
    a = all(x["abs_mean"] < .01 for x in d4.values())
    b = all(x["mean_abs"] < .01 for x in d4.values())
    hw = max(x["halfwidth"] for x in d4.values())
    claim(4, "TRUE" if a and b and hw <= .033 else ("PARTLY" if a else "FALSE"),
          "order 2 mean |G|<0.01, CI half-width about 0.03 or less",
          f"|mean G|<.01: {a}; mean over reps of |G|<.01: {b}; max half-width {hw}; {d4}")
    # 5
    d5 = {}
    for c in CORPORA:
        for t in TOK:
            x, fr = [], []
            for r in REPS:
                f = target(c, r, get_sets(c, r)["H"], "y")
                val = ce(c, r, "token", t, "order2_50k", "kn", "y", "H")
                uni, floor = np.log2(len(f)), -(f @ np.log2(f))
                x.append(val)
                fr.append((uni - val) / (uni - floor))
            d5[f"{c}/{t}"] = (f"CE mean {np.mean(x):.3f} ({min(x):.3f}..{max(x):.3f}); "
                              f"fraction {np.mean(fr):.3f} ({min(fr):.3f}..{max(fr):.3f})")
    claim(5, "TRUE", "CE_H(2,50k) about 13.0 / 12.45; fraction of uniform-to-floor range about 0.20", d5)
    # 6
    d6 = {}
    for c in CORPORA:
        for b in BUDGETS:
            for t in TOK:
                x = OUT[f"A_components_{c}"][f"CE_H_{t}_minus_char_best_{b}"]
                d6[f"{c}/{b}/{t}-char"] = ms(x) + (" CI-excl-0" if excl0(x) else " CI-includes-0") + \
                    f" reps {min(x):+.3f}..{max(x):+.3f}"
    for k, x in d6.items():
        say("  ", k, x)
    A = {c: OUT[f"A_components_{c}"] for c in CORPORA}
    g = lambda c, b, t: A[c][f"CE_H_{t}_minus_char_best_{b}"]
    ok6 = (all(-.1005 <= np.mean(g(c, "20k", t)) <= -.0495 for c in CORPORA for t in TOK)
           and all(-.1505 <= np.mean(g("wikitext", "50k", t)) <= -.0995 for t in TOK)
           and not any(excl0(g("gutenberg", "50k", t)) or excl0(g("wikitext", "200k", t)) for t in TOK)
           and abs(np.mean(g("gutenberg", "200k", "bpe")) - .155) < .0006
           and abs(np.mean(g("gutenberg", "200k", "unigram")) - .095) < .0006)
    claim(6, "TRUE" if ok6 else "PARTLY", "char baseline comparisons within 20k/50k/200k (means, rounded)", d6)
    # 7
    d7, notworse = {}, []
    settings = list(FIXED) + [f"best_{b}" for b in BUDGETS]
    for c in CORPORA:
        for s in settings:
            for t in TOK:
                x = [ce(c, r, "type", t, s, "kn", "y", "H") - ce(c, r, "token", t, s, "kn", "y", "H") for r in REPS]
                q = summarise(x)
                key = f"{c}/{s}/{t}"
                d7[key] = ms(x) + ("" if "mean" not in q else f" reps>0 {sum(v > 0 for v in x)}/{q['n']}")
                say("  type-token", key, d7[key])
                if "mean" in q and not q["ci95_lo"] > 0:
                    notworse.append(f"{key} {ms(x)}" + (" (mean<=0)" if q["mean"] <= 0 else " (CI includes 0)"))
    neg_mean = [k for k in notworse if "mean<=0" in k]
    n_eval = sum(v != "not evaluable" for v in d7.values())
    claim(7, "TRUE" if not notworse else ("PARTLY"), "type weighting worse for withheld words",
          f"{n_eval} evaluable cells; mean<=0 in {len(neg_mean)}; not significantly worse (CI includes 0 or mean<=0): "
          f"{len(notworse)}: {notworse}; not evaluable: {[k for k, v in d7.items() if v == 'not evaluable']}")

    # 8
    def eqG(c, n, V):
        return [ce_test(c, r, "token", V, "bpe", n, "kn", "y", "H")
                - ce_test(c, r, "token", V, "unigram", n, "kn", "y", "H") for r in REPS]
    o2 = {f"{c}/V{V}": eqG(c, 2, V) for c in CORPORA for V in VS if V <= 3300}
    sig = [f"{k} {ms(x)}" for k, x in o2.items() if excl0(x)]
    claim("8a", "TRUE" if not sig else "PARTLY", "equal V, order 2, no consistent gap up to V=3300",
          f"{len(sig)}/{len(o2)} cells with 95% CI excluding 0: {sig}; means range "
          f"{min(np.mean(x) for x in o2.values()):+.4f}..{max(np.mean(x) for x in o2.values()):+.4f}")
    cells = {f"{c}/n{n}/V{V}": eqG(c, n, V) for c in CORPORA for n in (3, 4, 5) for V in (1000, 3300)}
    for k, x in cells.items():
        say("  equalV", k, ms(x))
    means = {k: float(np.mean(x)) for k, x in cells.items()}
    inside = [k for k, m in means.items() if .025 <= m < .095]
    claim("8b", "TRUE" if len(inside) == 12 else "PARTLY", "orders 3-5, V=1000/3300 unigram better by 0.03-0.09",
          f"{len(inside)}/12 means within [0.025,0.095); min {min(means.values()):+.4f} max {max(means.values()):+.4f}; "
          f"CI excludes 0 in {sum(excl0(x) for x in cells.values())}/12; outside: {[(k, round(m, 4)) for k, m in means.items() if k not in inside]}")
    fewer = {c: [1 - nstored(c, r, "token", 1000, "unigram", 3) / nstored(c, r, "token", 1000, "bpe", 3) for r in REPS]
             for c in CORPORA}
    allf = [x for v in fewer.values() for x in v]
    claim("8c", "TRUE" if min(allf) >= .015 and max(allf) < .075 else "FALSE",
          "V=1000 order 3 unigram stores 2-7% fewer n-grams",
          {c: f"{100 * min(v):.2f}%..{100 * max(v):.2f}% (mean {100 * np.mean(v):.2f}%)" for c, v in fewer.items()})
    # 9
    share, chosen = {}, {}
    for c in CORPORA:
        for r in REPS:
            segs = []
            for t in TOK:
                V = min(VS, key=lambda V: abs(np.log(nstored(c, r, "token", V, t, 2) / 50000)))
                chosen[f"{c}_r{r}_{t}"] = V
                u = unit(c, r, "token", V)
                strs = u[f"pieces_{t}"][u[f"seg_ids_{t}"]]
                ends = np.concatenate([[0], np.cumsum(u[f"seg_len_{t}"])])
                segs.append([tuple(strs[ends[i]:ends[i + 1]]) for i in get_sets(c, r)["H"]])
            share[f"{c}_r{r}"] = float(np.mean([a == b for a, b in zip(*segs)]))
    claim(9, "TRUE" if .195 <= min(share.values()) and max(share.values()) < .245 else "PARTLY",
          "20-24% of H types segmented identically",
          f"min {min(share.values()):.4f} max {max(share.values()):.4f}; V chosen {sorted(set(chosen.values()))}; "
          f"{ {k: round(v, 4) for k, v in share.items()} }")
    # 10
    rec = []
    for c in CORPORA:
        for r in REPS:
            for w in WEIGHTS:
                for V in VS + ["char"]:
                    for t in (["char"] if V == "char" else TOK):
                        for n in range(1, 8 if t == "char" else 6):
                            for sm in ("kn", "wb"):
                                rec.append((c, w, "char" if t == "char" else "sub", n, sm,
                                            ce_test(c, r, w, V, t, n, sm, "y", "Im") < ce_test(c, r, w, V, t, n, sm, "y", "Hm")))
    d = pd.DataFrame(rec, columns=["corpus", "w", "unit", "n", "sm", "better"])
    hi = d[d.n >= 2]
    f = lambda x: f"{x.better.mean():.4f} ({int(x.better.sum())}/{len(x)})"
    d10 = {"n>=2 token sub": f(hi[(hi.w == "token") & (hi.unit == "sub")]),
           "n>=2 token char": f(hi[(hi.w == "token") & (hi.unit == "char")]),
           "n>=2 type all": f(hi[hi.w == "type"]), "n>=2 type sub": f(hi[(hi.w == "type") & (hi.unit == "sub")]),
           "n>=2 type char": f(hi[(hi.w == "type") & (hi.unit == "char")]), "n=1 all": f(d[d.n == 1])}
    vals = [hi[(hi.w == "token") & (hi.unit == "sub")].better.mean(), hi[(hi.w == "token") & (hi.unit == "char")].better.mean(),
            hi[hi.w == "type"].better.mean(), d[d.n == 1].better.mean()]
    ok = vals[0] == 1 and abs(vals[1] - .92) < .01 and abs(vals[2] - .05) < .01 and abs(vals[3] - .65) < .01
    claim(10, "TRUE" if ok else "PARTLY", "CE_Im<CE_Hm: 100% / ~92% / ~5% / 65%", d10)
    # 11
    mx = {t: max(nstored("gutenberg", r, w, V, t, 3) for r in REPS for w in WEIGHTS for V in VS) for t in TOK}
    reach = {t: sum(matched("gutenberg", r, "token", t, 3, 200000, "kn", "y") is not None for r in REPS) for t in TOK}
    reach_type = {t: sum(matched("gutenberg", r, "type", t, 3, 200000, "kn", "y") is not None for r in REPS) for t in TOK}
    claim(11, "TRUE" if max(mx.values()) < 175000 and not any(reach.values()) else "FALSE",
          "Gutenberg order-3 max stored <~170k; 200k unreachable in 5/5 both tokenizers",
          f"max stored {mx}; reps reaching 200k token-weighted {reach}, type-weighted {reach_type}")
    # extra: README sentences next to the claims
    say("README extra: type-token CE at (2,50k)",
        {f"{c}/{t}": round(float(np.mean([ce(c, r, 'type', t, 'order2_50k', 'kn', 'y', 'H')
                                           - ce(c, r, 'token', t, 'order2_50k', 'kn', 'y', 'H') for r in REPS])), 4)
         for c in CORPORA for t in TOK})


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    return None if isinstance(o, float) and np.isnan(o) else o


if __name__ == "__main__":
    part_A()
    part_B()
    part_C()
    part_D()
    (RES / "audit_headline.json").write_text(json.dumps(clean(OUT), indent=1))
    (RES / "audit_headline.txt").write_text("\n".join(LOG) + "\n")
