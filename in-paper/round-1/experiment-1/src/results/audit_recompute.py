"""Independent recomputation of the study's numbers from raw files only.

Reads data/counts_*.parquet, results/units/*.npz and results/per_word/*.parquet.
Run from the workspace root: .venv/bin/python results/audit_recompute.py
"""
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RES = Path(__file__).resolve().parent
WS = RES.parent
CORPORA = ["wikitext", "gutenberg"]
REPS = range(5)
TOKS = ["bpe", "unigram"]
SM = {"kn": 0, "wb": 1}
SUF = {"kn": "", "wb": "_wb"}
CONTRASTS = [("matched", 2, 20000), ("matched", 2, 50000), ("matched", 3, 200000),
             ("best", None, 20000), ("best", None, 50000), ("best", None, 200000)]
BUDGETS = [20000, 50000, 200000]
SEED = 12345
NDRAW = 1000
OUT = {}
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LINES.append(s)


def cname(k):
    return f"matched(n={k[1]},B={k[2]})" if k[0] == "matched" else f"best(B={k[2]})"


def f4(x):
    return "nan" if x is None or not np.isfinite(x) else f"{x:+.4f}"


# ---------------------------------------------------------------- loading
U = defaultdict(dict)  # (corpus, rep, tok, variant) -> {V: unit}
for p in sorted((RES / "units").glob("*.npz")):
    parts = p.stem.split("_")
    corpus, rep, tok, V, variant = parts[0], int(parts[1][1:]), parts[2], int(parts[3][1:]), "_".join(parts[4:])
    if variant.startswith("interp"):
        continue
    with np.load(p, allow_pickle=False) as z:
        u = {k: z[k] for k in ["orders", "S", "comp_bytes", "ce_dev", "ce_test", "ce_seen", "ce_unseen",
                               "pear_seen", "pear_unseen"]}
        u["meta"] = json.loads(str(z["meta"]))
    u["V"] = V
    U[(corpus, rep, tok, variant)][V] = u

PW, COUNTS = {}, {}
say("=== 0. Input integrity")
for c in CORPORA:
    for r in REPS:
        d = pd.read_parquet(RES / "per_word" / f"{c}_r{r}.parquet")
        te = pd.read_parquet(WS / "data" / f"counts_{c}_r{r}_test.parquet").set_index("word")["count"]
        tr = pd.read_parquet(WS / "data" / f"counts_{c}_r{r}_train.parquet").set_index("word")["count"]
        same_words = len(d) == len(te) and d.word.is_unique and set(d.word) == set(te.index)
        cnt = te.reindex(d.word).to_numpy()
        ok_test = bool(same_words and np.array_equal(cnt, d.test_count.to_numpy()))
        ok_train = bool(np.array_equal(tr.reindex(d.word).fillna(0).to_numpy(), d.train_count.to_numpy()))
        say(f"{c} r{r}: word set equal={same_words} test_count equal={ok_test} train_count equal={ok_train} types={len(d)} tokens={int(cnt.sum())}")
        PW[(c, r)] = d
        COUNTS[(c, r)] = cnt.astype(float)


def pw_ce(c, r, col):
    lp = PW[(c, r)][col].to_numpy(float)
    n = COUNTS[(c, r)]
    return float(-(n * lp).sum() / n.sum())


# cross-check every per_word log2p column against npz ce_test
maxdis, ncmp = (0.0, None), 0
for c in CORPORA:
    for r in REPS:
        for col in PW[(c, r)].columns:
            if not col.startswith("log2p_") or "lookup" in col:
                continue
            parts = col.split("_")  # log2p tok n# [V#] [wb]
            tok, n = parts[1], int(parts[2][1:])
            s = 1 if col.endswith("_wb") else 0
            us = U[(c, r, tok, "main")]
            u = next(iter(us.values())) if tok == "char" else us[int(parts[3][1:])]
            d = abs(pw_ce(c, r, col) - u["ce_test"][s, list(u["orders"]).index(n)])
            ncmp += 1
            if d >= maxdis[0]:
                maxdis = (float(d), f"{c} r{r} {col}")
say(f"per_word vs npz ce_test, all log2p columns: {ncmp} compared, max |diff| = {maxdis[0]:.3e} bits ({maxdis[1]})")
OUT["perword_vs_npz_max"] = maxdis


# ---------------------------------------------------------------- core selectors
def oi(u, n):
    return list(u["orders"]).index(n)


def matched(c, r, tok, n, B, s, variant="main", only=None, key="ce_test"):
    """Interpolate in ln S at order n. Returns dict or None."""
    us = U[(c, r, tok, variant)]
    Vs = sorted(v for v in us if only is None or v in only)
    best = None
    for V1, V2 in zip(Vs, Vs[1:]):
        u1, u2 = us[V1], us[V2]
        i1, i2 = oi(u1, n), oi(u2, n)
        S1, S2 = float(u1["S"][i1]), float(u2["S"][i2])
        if (S1 - B) * (S2 - B) > 0:
            continue
        a = 0.0 if S1 == S2 else (math.log(B) - math.log(S1)) / (math.log(S2) - math.log(S1))
        mix = lambda k: (1 - a) * u1[k][s, i1] + a * u2[k][s, i2]
        cand = dict(dev=mix("ce_dev"), ce=mix(key), a=a, n=n, V1=V1, V2=V2,
                    bytes=(1 - a) * u1["comp_bytes"][i1] + a * u2["comp_bytes"][i2])
        if best is None or cand["dev"] < best["dev"]:
            best = cand
    return best


def best_within(c, r, tok, B, s, variant="main", only=None, field="S"):
    best = None
    for V, u in U[(c, r, tok, variant)].items():
        if only is not None and V not in only:
            continue
        for i, n in enumerate(u["orders"]):
            if n > 6 or not (u[field][i] <= B):
                continue
            cand = dict(dev=u["ce_dev"][s, i], ce=u["ce_test"][s, i], V=V, n=int(n), S=float(u["S"][i]), i=i)
            if best is None or cand["dev"] < best["dev"]:
                best = cand
    return best


def char_models(c, r, B, s):
    u = next(iter(U[(c, r, "char", "main")].values()))
    ok = [i for i in range(len(u["orders"])) if u["S"][i] <= B]
    i = max(ok, key=lambda j: u["orders"][j])
    largest = (int(u["orders"][i]), float(u["ce_test"][s, i]))
    cands = []
    for j in range(len(u["orders"]) - 1):
        S1, S2 = float(u["S"][j]), float(u["S"][j + 1])
        if (S1 - B) * (S2 - B) <= 0:
            a = 0.0 if S1 == S2 else (math.log(B) - math.log(S1)) / (math.log(S2) - math.log(S1))
            cands.append(((1 - a) * u["ce_dev"][s, j] + a * u["ce_dev"][s, j + 1],
                          (1 - a) * u["ce_test"][s, j] + a * u["ce_test"][s, j + 1]))
    interp = float(min(cands)[1]) if cands else None
    return largest, interp


def pw_lp(c, r, tok, sel, kind, sm):
    """per-word log2p for a selection (interpolated if matched); None if a column is missing."""
    d = PW[(c, r)]
    if kind == "best":
        col = f"log2p_{tok}_n{sel['n']}_V{sel['V']}{SUF[sm]}"
        return d[col].to_numpy(float) if col in d.columns else None
    cols = [f"log2p_{tok}_n{sel['n']}_V{sel[k]}{SUF[sm]}" for k in ("V1", "V2")]
    if any(x not in d.columns for x in cols):
        return None
    a = sel["a"]
    return (1 - a) * d[cols[0]].to_numpy(float) + a * d[cols[1]].to_numpy(float)


def select(c, r, tok, key, s):
    kind, n, B = key
    return matched(c, r, tok, n, B, s) if kind == "matched" else best_within(c, r, tok, B, s)


def tstats(g):
    g = np.asarray(g, float)
    m, se = g.mean(), g.std(ddof=1) / math.sqrt(len(g))
    ci = lambda q: (m - stats.t.ppf(q, len(g) - 1) * se, m + stats.t.ppf(q, len(g) - 1) * se)
    p = float(stats.ttest_1samp(g, 0).pvalue)
    return dict(mean=float(m), ci95=[float(x) for x in ci(0.975)], ci90=[float(x) for x in ci(0.95)], p=p)


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def verdict(st, ph):
    if st["ci90"][0] >= -0.02 and st["ci90"][1] <= 0.02:
        return "equivalent"
    if ph < 0.05:
        return "unigram better" if st["mean"] > 0 else "bpe better"
    return "undecided"


# ---------------------------------------------------------------- 1. primary contrasts
say("\n=== 1. Primary contrasts  G = CE(BPE) - CE(unigram), bits/word token, test")
PRIM = {}   # (sm, corpus, key) -> info
DIFF = {}   # (corpus, key, rep) -> per-word lp_bpe - lp_uni (KN, from per_word)
disag_ce, disag_gap, missing = (0.0, None), (0.0, None), []
for sm, s in SM.items():
    for c in CORPORA:
        rows = []
        for key in CONTRASTS:
            gaps, npz_gaps, cb, cu, sels, src = [], [], [], [], [], []
            for r in REPS:
                sel = {t: select(c, r, t, key, s) for t in TOKS}
                if any(sel[t] is None for t in TOKS):
                    continue
                ce, lps = {}, {}
                for t in TOKS:
                    lp = pw_lp(c, r, t, sel[t], key[0], sm)
                    if lp is None:
                        missing.append(f"{sm} {c} {cname(key)} r{r} {t}")
                        ce[t] = sel[t]["ce"]
                    else:
                        n = COUNTS[(c, r)]
                        ce[t] = float(-(n * lp).sum() / n.sum())
                        lps[t] = lp
                        d = abs(ce[t] - sel[t]["ce"])
                        if d >= disag_ce[0]:
                            disag_ce = (float(d), f"{sm} {c} {cname(key)} r{r} {t}")
                g = ce["bpe"] - ce["unigram"]
                gn = sel["bpe"]["ce"] - sel["unigram"]["ce"]
                if abs(g - gn) >= disag_gap[0]:
                    disag_gap = (float(abs(g - gn)), f"{sm} {c} {cname(key)} r{r}")
                if len(lps) == 2 and sm == "kn":
                    DIFF[(c, key, r)] = lps["bpe"] - lps["unigram"]
                gaps.append(float(g))
                npz_gaps.append(float(gn))
                cb.append(ce["bpe"])
                cu.append(ce["unigram"])
                src.append("per_word" if len(lps) == 2 else "npz")
                sels.append({t: ((sel[t]["V1"], sel[t]["V2"], round(float(sel[t]["a"]), 3)) if key[0] == "matched"
                                 else (sel[t]["n"], sel[t]["V"])) for t in TOKS})
            if len(gaps) < 5:
                rows.append(dict(key=key, incomplete=len(gaps)))
                continue
            st = tstats(gaps)
            B = key[2]
            ch = [char_models(c, r, B, s) for r in REPS]
            share = {}
            for name, vals in [("largest_order", [x[0][1] for x in ch]), ("interp", [x[1] for x in ch])]:
                if any(v is None for v in vals):
                    share[name] = None
                else:
                    share[name] = abs(st["mean"]) / (np.mean(vals) - min(np.mean(cb), np.mean(cu)))
            rows.append(dict(key=key, gaps=gaps, npz_gaps=npz_gaps, ce_bpe=cb, ce_uni=cu, sels=sels, src=src,
                             share={k: (None if v is None else float(v)) for k, v in share.items()}, **st))
        full = [x for x in rows if "gaps" in x]
        for x, ph in zip(full, holm([x["p"] for x in full])):
            x["holm_p"] = float(ph)
            x["verdict"] = verdict(x, ph)
        say(f"\n-- {sm.upper()} {c}  (Holm family = {len(full)} contrasts)")
        for x in rows:
            PRIM[(sm, c, x["key"])] = x
            if "gaps" not in x:
                say(f"{cname(x['key'])}: INCOMPLETE ({x['incomplete']}/5)")
                continue
            sh = x["share"]
            say(f"{cname(x['key']):24s} reps [{' '.join(f4(g) for g in x['gaps'])}] mean {f4(x['mean'])} "
                f"95%CI [{f4(x['ci95'][0])},{f4(x['ci95'][1])}] p {x['p']:.2e} Holm {x['holm_p']:.2e} -> {x['verdict']}; "
                f"share char-largest {sh['largest_order']:.4f} char-interp {sh['interp'] if sh['interp'] is None else round(sh['interp'], 4)}; "
                f"source {'per_word' if set(x['src']) == {'per_word'} else x['src']}")
            say(f"{'':24s} selections (per rep; matched: V1,V2,a  best: n,V) bpe {[s_['bpe'] for s_ in x['sels']]}")
            say(f"{'':24s}                                                 uni {[s_['unigram'] for s_ in x['sels']]}")
say(f"\nLargest per_word-vs-npz disagreement, contrast CE: {disag_ce[0]:.3e} ({disag_ce[1]}); contrast gap: {disag_gap[0]:.3e} ({disag_gap[1]})")
say(f"Primary selections lacking a per_word column (npz used): {missing if missing else 'none'}")
OUT["primary"] = [dict(smoother=k[0], corpus=k[1], contrast=cname(k[2]), **{a: b for a, b in v.items() if a != "key"})
                  for k, v in PRIM.items()]
OUT["disagreement"] = dict(ce=disag_ce, gap=disag_gap, missing=missing)

# ---------------------------------------------------------------- 2. per budget table
say("\n=== 2. CE per corpus and budget (mean over 5 replicates, KN for n-gram models)")
OUT["budget_table"] = []
for c in CORPORA:
    for B in BUDGETS:
        ch = [char_models(c, r, B, 0) for r in REPS]
        bb = {t: [best_within(c, r, t, B, 0) for r in REPS] for t in TOKS}
        lk = [pw_ce(c, r, f"log2p_lookup_B{B}") for r in REPS]
        m = {"char": float(np.mean([x[0][1] for x in ch])), "bpe": float(np.mean([x["ce"] for x in bb["bpe"]])),
             "unigram": float(np.mean([x["ce"] for x in bb["unigram"]])), "lookup": float(np.mean(lk))}
        ci = [x[1] for x in ch]
        cim = float(np.mean(ci)) if None not in ci else None
        beats = {t: int(sum(l < b["ce"] for l, b in zip(lk, bb[t]))) for t in TOKS}
        spread = lambda names: max(m[x] for x in names) - min(m[x] for x in names)
        say(f"{c} B={B}: char {m['char']:.4f} (orders {[x[0][0] for x in ch]}; interp {cim and round(cim, 4)}) | "
            f"bpe {m['bpe']:.4f} (n,V {[(x['n'], x['V']) for x in bb['bpe']]}) | "
            f"unigram {m['unigram']:.4f} (n,V {[(x['n'], x['V']) for x in bb['unigram']]}) | lookup {m['lookup']:.4f}")
        say(f"    lookup lower CE than bpe in {beats['bpe']}/5, than unigram in {beats['unigram']}/5 reps; "
            f"max-min(bpe,unigram,lookup) {spread(['bpe', 'unigram', 'lookup']):.4f}; max-min(char,bpe,unigram) {spread(['char', 'bpe', 'unigram']):.4f}")
        OUT["budget_table"].append(dict(corpus=c, B=B, **m, char_interp=cim, lookup_beats=beats, lookup_reps=lk,
                                        bpe_choice=[(x["n"], x["V"]) for x in bb["bpe"]],
                                        uni_choice=[(x["n"], x["V"]) for x in bb["unigram"]]))

# ---------------------------------------------------------------- 3. matched-size grid, equal V
say("\n=== 3. Matched-size gap over budget grid (KN), only budgets with all 5 replicates attainable")
grid = sorted(set(int(round(x)) for x in np.geomspace(5000, 500000, 40)) | set(BUDGETS))
OUT["grid"] = {}


def mgap(c, n, B, s=0, variant="main", only=None, reps=REPS):
    g = []
    for r in reps:
        a = matched(c, r, "bpe", n, B, s, variant, only)
        b = matched(c, r, "unigram", n, B, s, variant, only)
        if a is None or b is None:
            return None
        g.append(a["ce"] - b["ce"])
    return g


for c in CORPORA:
    for n in range(1, 7):
        pts = [(B, float(np.mean(g))) for B in grid if (g := mgap(c, n, B)) is not None]
        OUT["grid"][f"{c}_n{n}"] = pts
        if not pts:
            say(f"{c} n={n}: no attainable budget")
            continue
        Bm, gm = max(pts, key=lambda x: abs(x[1]))
        lo, hi = min(pts, key=lambda x: x[1]), max(pts, key=lambda x: x[1])
        say(f"{c} n={n}: {len(pts)} budgets [{pts[0][0]},{pts[-1][0]}]; max|mean G| {abs(gm):.4f} (G={f4(gm)}) at B={Bm}; "
            f"range [{f4(lo[1])} @{lo[0]}, {f4(hi[1])} @{hi[0]}]")
for c in CORPORA:
    pts = OUT["grid"][f"{c}_n2"]
    fine = [(B, float(np.mean(g))) for B in sorted(set(int(x) for x in np.geomspace(5000, 500000, 600)))
            if (g := mgap(c, 2, B)) is not None]
    for label, p in [("40-pt grid", pts), ("600-pt grid", fine)]:
        ch = [f"between {p[i][0]} ({f4(p[i][1])}) and {p[i + 1][0]} ({f4(p[i + 1][1])})"
              for i in range(len(p) - 1) if p[i][1] * p[i + 1][1] < 0]
        say(f"{c} order-2 sign changes, {label}: {ch if ch else 'none'}")
    say(f"{c} order-2 grid values: " + " ".join(f"{B}:{g:+.3f}" for B, g in pts))

say("\n-- Equal V (same V both tokenizers, no interpolation), KN")
OUT["equalV"] = []


def eqgap(c, n, V):
    return [U[(c, r, "bpe", "main")][V]["ce_test"][0, n - 1] - U[(c, r, "unigram", "main")][V]["ce_test"][0, n - 1]
            for r in REPS]


def common_V(c):
    return sorted(set.intersection(*[set(U[(c, r, t, "main")]) for r in REPS for t in TOKS]))


for c in CORPORA:
    for n, V in [(2, 1000)] + [(1, V) for V in (220, 330, 500, 750, 1000)] + [(n, 100) for n in (2, 3, 4)]:
        st = tstats(eqgap(c, n, V))
        say(f"{c} order {n} V={V}: mean {f4(st['mean'])} 95%CI [{f4(st['ci95'][0])},{f4(st['ci95'][1])}] reps [{' '.join(f4(x) for x in eqgap(c, n, V))}]")
        OUT["equalV"].append(dict(corpus=c, n=n, V=V, mean=st["mean"], ci95=st["ci95"]))
    rows = []
    for V in common_V(c):
        g = eqgap(c, 1, V)
        rows.append((V, float(np.mean(g)), sum(x < 0 for x in g)))
    say(f"{c} order-1 equal-V mean G (V: mean, #reps negative): " + "; ".join(f"{v}: {m:+.4f} ({k})" for v, m, k in rows))
    say(f"{c} order-1 V with negative mean G: {[v for v, m, _ in rows if m < 0]}")
    OUT["equalV"].append(dict(corpus=c, n=1, all_V=rows))

# ---------------------------------------------------------------- 4. dsep
say("\n=== 4. '$'-separate (dsep), replicate 0, best-within-budget gap (KN)")
OUT["dsep"] = []
for c in CORPORA:
    Vd = {t: set(U[(c, 0, t, "dsep")]) for t in TOKS}
    for B in BUDGETS:
        ds = {t: best_within(c, 0, t, B, 0, "dsep") for t in TOKS}
        mn = {t: best_within(c, 0, t, B, 0) for t in TOKS}
        mr = {t: best_within(c, 0, t, B, 0, only=Vd[t]) for t in TOKS}
        g = [float(x["bpe"]["ce"] - x["unigram"]["ce"]) for x in (ds, mn, mr)]
        say(f"{c} B={B}: dsep {f4(g[0])} (bpe {ds['bpe']['n'], ds['bpe']['V']}, uni {ds['unigram']['n'], ds['unigram']['V']}) | "
            f"main r0 {f4(g[1])} | main r0 restricted to dsep V set {f4(g[2])}")
        OUT["dsep"].append(dict(corpus=c, B=B, dsep=g[0], main=g[1], main_restricted=g[2]))
    fb = sorted({(t, V) for t in TOKS for V, u in U[(c, 0, t, "dsep")].items() if u["meta"].get("dsep_fallback") or u["meta"].get("V_actual") != V})
    say(f"{c} dsep units with fallback flag or V_actual != requested: {fb if fb else 'none'}")

# ---------------------------------------------------------------- 5. ts500k
say("\n=== 5. 500k training (ts500k) vs main: matched-size order-2 gap at B=20000 (KN, mean over reps)")
OUT["ts500k"] = []
for c in CORPORA:
    Vt = set.intersection(*[set(U[(c, r, t, "ts500k")]) for r in REPS for t in TOKS])
    for label, g in [("ts500k", mgap(c, 2, 20000, variant="ts500k")), ("main", mgap(c, 2, 20000)),
                     ("main restricted to ts500k V set", mgap(c, 2, 20000, only=Vt))]:
        if g is None:
            say(f"{c} {label}: unattainable in some replicate")
            continue
        st = tstats(g)
        say(f"{c} {label:32s} mean {f4(st['mean'])} 95%CI [{f4(st['ci95'][0])},{f4(st['ci95'][1])}] reps [{' '.join(f4(x) for x in g)}]")
        OUT["ts500k"].append(dict(corpus=c, what=label, gaps=[float(x) for x in g], **st))
    say(f"{c} ts500k V set {sorted(Vt)}")

# ---------------------------------------------------------------- 6. compressed budgets
say("\n=== 6. Compressed-size budgets")
OUT["bytes"] = []
for c in CORPORA:
    for n, B in [(2, 20000), (2, 50000), (3, 200000)]:
        ms = {(r, t): matched(c, r, t, n, B, 0) for r in REPS for t in TOKS}
        gone = [f"r{r} {t}" for (r, t), m in ms.items() if m is None]
        vals = [m["bytes"] for m in ms.values() if m is not None]
        if gone:
            say(f"{c} n={n} B={B}: unattainable for {gone}; geometric mean below uses only the {len(vals)} attainable values (not the defined bytes*)")
        bstar = float(np.exp(np.mean(np.log(vals))))
        row = dict(corpus=c, n=n, B=B, bytes_star=None if gone else bstar, unattainable=gone)
        msg = f"{c} n={n} B={B}: {'partial mean' if gone else 'bytes*'} = {bstar:.0f} (inputs {min(vals):.0f}..{max(vals):.0f})"
        if B < 200000:
            sel = {t: [best_within(c, r, t, bstar, 0, field="comp_bytes") for r in REPS] for t in TOKS}
            g = [float(a["ce"] - b["ce"]) for a, b in zip(sel["bpe"], sel["unigram"])]
            st = tstats(g)
            row.update(gaps=g, **st, bpe=[(x["n"], x["V"]) for x in sel["bpe"]], uni=[(x["n"], x["V"]) for x in sel["unigram"]])
            msg += (f"; best-within-bytes gap mean {f4(st['mean'])} 95%CI [{f4(st['ci95'][0])},{f4(st['ci95'][1])}] "
                    f"reps [{' '.join(f4(x) for x in g)}] bpe {row['bpe']} uni {row['uni']}")
        say(msg)
        OUT["bytes"].append(row)
allu = [u for (c, r, t, v), d in U.items() if v == "main" and t in TOKS for u in d.values()]
say("comp_bytes NaN among main bpe/unigram units, by order: " +
    str({n: sum(bool(np.isnan(u["comp_bytes"][n - 1])) for u in allu) for n in range(1, 7)}) + f" of {len(allu)} units")

# ---------------------------------------------------------------- 7. seen / unseen
say("\n=== 7. Seen vs unseen")
OUT["unseen"] = {}
for c in CORPORA:
    sh = []
    for r in REPS:
        n, un = COUNTS[(c, r)], PW[(c, r)].train_count.to_numpy() == 0
        sh.append(float(n[un].sum() / n.sum()))
    say(f"{c} share of test tokens unseen: {min(sh):.5f} .. {max(sh):.5f}")
    OUT["unseen"][c] = dict(share=sh)


def pear_report(label, items):
    """items: list of (value_unseen, value_seen, tag)."""
    mu = max(items, key=lambda x: -np.inf if np.isnan(x[0]) else x[0])
    lo = min(items, key=lambda x: np.inf if np.isnan(x[1]) else x[1])
    hi = max(items, key=lambda x: -np.inf if np.isnan(x[1]) else x[1])
    say(f"{label}: n={len(items)}; max pear_unseen {mu[0]:.4f} ({mu[2]}); pear_seen range {lo[1]:.4f} ({lo[2]}) .. {hi[1]:.4f} ({hi[2]}); "
        f"NaN unseen {sum(np.isnan(x[0]) for x in items)}, seen {sum(np.isnan(x[1]) for x in items)}")
    return dict(max_unseen=[float(mu[0]), mu[2]], seen_min=[float(lo[1]), lo[2]], seen_max=[float(hi[1]), hi[2]])


for scope, toks in [("bpe+unigram", TOKS), ("char", ["char"])]:
    for sm, s in SM.items():
        items = [(float(u["pear_unseen"][s, i]), float(u["pear_seen"][s, i]), f"{c} r{r} {t} V{V} n{int(u['orders'][i])}")
                 for (c, r, t, v), d in U.items() if v == "main" and t in toks
                 for V, u in d.items() for i in range(len(u["orders"]))]
        OUT["unseen"][f"pear_{scope}_{sm}"] = pear_report(f"all main {scope} {sm}", items)
        if scope == "bpe+unigram":
            hi = [x for x in items if x[0] > 0.2]
            say(f"    models with pear_unseen > 0.1: {sum(x[0] > 0.1 for x in items)}, > 0.2: {len(hi)}")
            for n_ in range(1, 7):
                sub = [x for x in items if x[2].endswith(f" n{n_}")]
                say(f"    order {n_}: max unseen {max(x[0] for x in sub):.4f}; seen {min(x[1] for x in sub):.4f}..{max(x[1] for x in sub):.4f}")
for sm, s in SM.items():
    items = []
    for c in CORPORA:
        for B in BUDGETS:
            for r in REPS:
                for t in TOKS:
                    b = best_within(c, r, t, B, s)
                    u = U[(c, r, t, "main")][b["V"]]
                    items.append((float(u["pear_unseen"][s, b["i"]]), float(u["pear_seen"][s, b["i"]]), f"{c} r{r} {t} V{b['V']} n{b['n']} B{B}"))
    OUT["unseen"][f"pear_best_{sm}"] = pear_report(f"best-within-budget models only, {sm}", items)

say("\n-- split of KN primary gap into seen + unseen contributions (mean over reps; from per_word)")
OUT["unseen"]["split"] = []
for c in CORPORA:
    for key in CONTRASTS:
        if not all((c, key, r) in DIFF for r in REPS):
            say(f"{c} {cname(key)}: per_word columns missing")
            continue
        se, un = [], []
        for r in REPS:
            n, mask, d = COUNTS[(c, r)], PW[(c, r)].train_count.to_numpy() == 0, DIFF[(c, key, r)]
            se.append(float(-(n[~mask] * d[~mask]).sum() / n.sum()))
            un.append(float(-(n[mask] * d[mask]).sum() / n.sum()))
        tot = np.mean(se) + np.mean(un)
        say(f"{c} {cname(key):24s} total {f4(tot)} = seen {f4(np.mean(se))} + unseen {f4(np.mean(un))}; unseen reps [{' '.join(f4(x) for x in un)}]")
        OUT["unseen"]["split"].append(dict(corpus=c, contrast=cname(key), seen=se, unseen=un))

# ---------------------------------------------------------------- 8. segmentation V=32000
say("\n=== 8. Segmentation at V=32000 (per replicate, then mean)")
OUT["seg"] = []
for c in CORPORA:
    for t in TOKS:
        one, lone, badcat = [], [], 0
        va = [U[(c, r, t, "main")][32000]["meta"]["V_actual"] for r in REPS]
        nocol = [r for r in REPS if f"seg_{t}_V32000" not in PW[(c, r)].columns]
        if nocol:
            say(f"{c} {t}: seg_{t}_V32000 MISSING in per_word for replicates {nocol}; not recomputable from the listed raw files. V_actual {va}")
            OUT["seg"].append(dict(corpus=c, tok=t, missing_reps=nocol))
            continue
        for r in REPS:
            d, n = PW[(c, r)], COUNTS[(c, r)]
            pieces = [x.split(" ") for x in d[f"seg_{t}_V32000"]]
            badcat += sum("".join(p) != w + "$" for p, w in zip(pieces, d.word))
            one.append(float(n[np.array([len(p) == 1 for p in pieces])].sum() / n.sum()))
            test = n > 0
            lone.append(float(np.mean(np.array([p[-1] == "$" for p in pieces])[test])))
        say(f"{c} {t}: one-piece token share {np.mean(one):.5f} (reps {np.round(one, 4).tolist()}); "
            f"lone-'$' last piece type share {np.mean(lone):.5f} (reps {np.round(lone, 4).tolist()}); "
            f"V_actual {va}; segmentations not concatenating to word+'$': {badcat}")
        OUT["seg"].append(dict(corpus=c, tok=t, one_piece=one, lone=lone, bad_concat=badcat))

# ---------------------------------------------------------------- 9. placebo
say("\n=== 9a. All 32 sign flips of the 5 replicate gaps: raw two-sided p<0.05 (pattern: + keep, - flip; r0..r4)")
OUT["signflip"] = []
signs = np.array(list(itertools.product([1, -1], repeat=5)))
for sm in SM:
    for c in CORPORA:
        for key in CONTRASTS:
            x = PRIM[(sm, c, key)]
            if "gaps" not in x:
                continue
            g = np.array(x["gaps"])
            hits = ["".join("+" if s_ > 0 else "-" for s_ in f) for f in signs if stats.ttest_1samp(g * f, 0).pvalue < 0.05]
            say(f"{sm} {c} {cname(key):24s} {len(hits)}/32 {hits}  observed gap signs {''.join('+' if v > 0 else '-' for v in g)}")
            OUT["signflip"].append(dict(smoother=sm, corpus=c, contrast=cname(key), n=len(hits), patterns=hits))

say(f"\n=== 9b. Per-word swap placebo, KN, {NDRAW} draws, seed {SEED} (independent per word type and replicate)")
rng = np.random.default_rng(SEED)
OUT["swap"] = []
for c in CORPORA:
    keys = [k for k in CONTRASTS if all((c, k, r) in DIFF for r in REPS)]
    say(f"{c}: {len(keys)}/6 contrasts have per_word columns")
    G = np.zeros((len(keys), 5, NDRAW))
    for r in REPS:
        n = COUNTS[(c, r)]
        M = np.stack([-(n * DIFF[(c, k, r)]) / n.sum() for k in keys])  # contrasts x words
        for a in range(0, NDRAW, 100):
            m = min(100, NDRAW - a)
            sg = 1.0 - 2.0 * rng.integers(0, 2, size=(M.shape[1], m), dtype=np.int8)
            G[:, r, a:a + m] = M @ sg
    counts = [defaultdict(int) for _ in keys]
    anyb = anybp = anybu = 0
    for d in range(NDRAW):
        sts = [tstats(G[i, :, d]) for i in range(len(keys))]
        vs = [verdict(st, ph) for st, ph in zip(sts, holm([st["p"] for st in sts]))]
        for i, v in enumerate(vs):
            counts[i][v] += 1
            counts[i]["rawp"] += sts[i]["p"] < 0.05
        anyb += any("better" in v for v in vs)
    for i, k in enumerate(keys):
        cn = counts[i]
        better = cn["unigram better"] + cn["bpe better"]
        sd = float(G[i].std())
        say(f"{c} {cname(k):24s} better {better / NDRAW:.3f} (unigram {cn['unigram better'] / NDRAW:.3f}, bpe {cn['bpe better'] / NDRAW:.3f}) "
            f"equivalent {cn['equivalent'] / NDRAW:.3f} undecided {cn['undecided'] / NDRAW:.3f}; raw p<.05 {cn['rawp'] / NDRAW:.3f}; "
            f"SD of placebo replicate gap {sd:.4f}; observed mean {f4(PRIM[('kn', c, k)]['mean'])}")
        OUT["swap"].append(dict(corpus=c, contrast=cname(k), better=better / NDRAW, equivalent=cn["equivalent"] / NDRAW,
                                undecided=cn["undecided"] / NDRAW, raw=cn["rawp"] / NDRAW, sd=sd))
    say(f"{c}: fraction of draws with any 'better' among the {len(keys)} = {anyb / NDRAW:.3f}")
    OUT[f"swap_fwer_{c}"] = anyb / NDRAW


def conv(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    raise TypeError(type(o))


(RES / "audit_recompute.json").write_text(json.dumps(OUT, default=conv, indent=1))
(RES / "audit_recompute_output.txt").write_text("\n".join(LINES) + "\n")
