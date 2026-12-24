"""Independent re-derivation of the headline numbers from raw files (no project module imported)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

W = Path(__file__).resolve().parent.parent
RES = W / "results"
CFG = json.loads((W / "configs/full.json").read_text())
CORPORA = ["wikitext", "gutenberg"]
CN = {"wikitext": "Wiki", "gutenberg": "Gut"}
REPS = range(5)
ENCS = ["optional", "separate", "fused"]
CELLS = [tuple(c) for c in CFG["cells"]]
BUDGETS = CFG["budgets"]
TK = ["bpe", "unigram"]
MID = {c: json.loads((RES / f"midpoint_{c}.json").read_text()) for c in CORPORA}


def verdict_line(claim, got, ok):
    print(f"CLAIM {claim}\n  recomputed: {got}\n  {'MATCH' if ok else 'MISMATCH'}")


# ---------------------------------------------------------------- raw data
def read_jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


R = {}  # (corpus,rep,enc,cond,order,sm) -> {V: row}
for p in sorted((RES / "rows").glob("*.jsonl")):
    for r in read_jsonl(p):
        R.setdefault((r["corpus"], r["rep"], r["encoding"], r["condition"], r["order"], r["smoother"]), {})[r["V"]] = r


def grid(c, cond):
    g = set(MID[c]["added_V"])
    if cond in ("bpe", "unigram"):
        g |= set(CFG["grid"])
    else:
        g |= set(CFG["fixed_sizes"]) | set(MID[c]["extra_fixed_V"])
    return sorted(g)


def bracket(c, rep, enc, cond, n, B, sm, field="ce_test"):
    pts = R.get((c, rep, enc, cond, n, sm), {})
    g = grid(c, cond)
    out = []
    for lo, hi in zip(g[:-1], g[1:]):
        if lo not in pts or hi not in pts:
            continue
        l, h = pts[lo], pts[hi]
        if (l["S"] - B) * (h["S"] - B) > 0:
            continue
        a = 0.0 if l["S"] == h["S"] else (math.log(B) - math.log(l["S"])) / (math.log(h["S"]) - math.log(l["S"]))
        out.append(dict(lo=lo, hi=hi, a=a, dev=(1 - a) * l["ce_dev"] + a * h["ce_dev"],
                        test=(1 - a) * l[field] + a * h[field]))
    return min(out, key=lambda d: d["dev"]) if out else None


DATA = {}
for c in CORPORA:
    for r in REPS:
        d = W / f"data/{c}/rep{r}"
        te = pd.read_parquet(d / "test_counts.parquet")
        tr = pd.read_parquet(d / "train_counts.parquet")
        pw = pd.read_parquet(RES / f"per_word/{c}_r{r}.parquet")
        assert (pw.word.values == te.word.values).all()
        assert (pw.test_count.values == te["count"].values).all()
        seen = te.word.isin(set(tr.word)).values
        assert (seen == pw.seen.values).all()
        DATA[c, r] = dict(pw=pw, words=te.word.values, cnt=te["count"].values.astype(float), seen=seen, tr=tr)

# KN brackets chosen from rows; word log2P from per_word
BR, LP, CE = {}, {}, {}
maxdiff = 0.0
CONDS = [(e, t) for e in ENCS for t in TK] + [("optional", "unigram_nolone"), ("optional", "unigram_longest")]
for c in CORPORA:
    for r in REPS:
        d = DATA[c, r]
        for enc, cond in CONDS:
            for n, B in CELLS:
                b = bracket(c, r, enc, cond, n, B, "KN")
                if b is None:
                    continue
                k = (c, r, enc, cond, n, B)
                BR[k] = b
                cols = [f"{enc}|{cond}|{V}|{n}" for V in (b["lo"], b["hi"])]
                if all(x in d["pw"] for x in cols):
                    lp = (1 - b["a"]) * d["pw"][cols[0]].values.astype(float) + b["a"] * d["pw"][cols[1]].values.astype(float)
                    LP[k] = lp
                    CE[k] = -(d["cnt"] @ lp) / d["cnt"].sum()
                    maxdiff = max(maxdiff, abs(CE[k] - b["test"]))
                else:
                    CE[k] = b["test"]
                    if cond != "unigram_longest":
                        print("NOTE per_word column missing", k, cols)
print(f"per_word test CE vs rows interpolated ce_test, max |diff| = {maxdiff:.2e}")
jb = json.loads((RES / "per_word/brackets.json").read_text())
bad = [x for x in jb if (k := (x["corpus"], x["rep"], x["encoding"], x["condition"], x["order"], x["B"])) not in BR
       or x["col_lo"].split("|")[2] != str(BR[k]["lo"]) or x["col_hi"].split("|")[2] != str(BR[k]["hi"])
       or abs(x["a"] - BR[k]["a"]) > 1e-9]
print(f"brackets.json entries differing from own choice: {len(bad)} of {len(jb)}")


# ---------------------------------------------------------------- interpolation error
def interp_errors():
    before, resid = {}, {}
    for c in CORPORA:
        mx, kept, refined = 0.0, [], []
        for k in MID[c]["checks"]:
            pts = R[c, 0, k["encoding"], k["condition"], k["order"], "KN"]
            l, h, m = pts[k["V_lo"]], pts[k["V_hi"]], pts[k["V_mid"]]
            a = 0 if l["S"] == h["S"] else math.log(m["S"] / l["S"]) / math.log(h["S"] / l["S"])
            d = abs(m["ce_dev"] - ((1 - a) * l["ce_dev"] + a * h["ce_dev"]))
            mx = max(mx, d)
            if d <= 0.01:
                kept.append(d)
                continue
            # refined cell: midpoint of the bracket on the final grid, direct unit in scratch/residual
            b = bracket(c, 0, k["encoding"], k["condition"], k["order"], k["B"], "KN")
            if b is None:
                continue
            Vm = round(math.sqrt(b["lo"] * b["hi"]))
            tk = "bpe" if k["condition"] == "bpe" else "unigram"
            f = W / f"scratch/residual/full/rows/{c}_r0_{k['encoding']}_{tk}_V{Vm}.jsonl"
            m = next(x for x in read_jsonl(f) if x["condition"] == k["condition"] and x["order"] == k["order"]
                     and x["smoother"] == "KN")
            l, h = pts[b["lo"]], pts[b["hi"]]
            a = 0 if l["S"] == h["S"] else math.log(m["S"] / l["S"]) / math.log(h["S"] / l["S"])
            refined.append(abs(m["ce_dev"] - ((1 - a) * l["ce_dev"] + a * h["ce_dev"])))
        before[c], resid[c] = mx, max(kept + refined)
    return before, resid


BEFORE, ERR = interp_errors()


# ---------------------------------------------------------------- stats
def summ(x):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    t95, t90 = (stats.t.ppf(q, n - 1) if n > 1 else float("nan") for q in (0.975, 0.95))
    p = 2 * stats.t.sf(abs(m / se), n - 1) if n > 1 else float("nan")
    return dict(n=n, m=m, lo=m - t95 * se, hi=m + t95 * se, lo90=m - t90 * se, hi90=m + t90 * se, p=p)


def fmt(s):
    return f"{s['m']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def verdict(s, err):
    if s["n"] < 3:
        return "incomplete"
    if err is not None and abs(s["m"]) < err:
        return "undecided"
    if s["lo90"] > -0.02 and s["hi90"] < 0.02:
        return "equivalent"
    if s["lo"] > 0:
        return "unigram better"
    if s["hi"] < 0:
        return "BPE better"
    return "undecided"


def contrasts(sm):
    """per-replicate G and dG: (corpus, contrast, cell) -> {rep: value}"""
    out = defaultdict(dict)
    for c in CORPORA:
        for r in REPS:
            for cell in CELLS:
                def ce(enc, cond):
                    if sm == "KN":
                        return CE.get((c, r, enc, cond) + cell)
                    b = bracket(c, r, enc, cond, cell[0], cell[1], sm)
                    return None if b is None else b["test"]
                for e in ENCS:
                    x, y = ce(e, "bpe"), ce(e, "unigram")
                    if x is not None and y is not None:
                        out[c, "G_" + e, cell][r] = x - y
                x, y = ce("optional", "bpe"), ce("optional", "unigram_nolone")
                if x is not None and y is not None:
                    out[c, "G_nolone", cell][r] = x - y
                for e in ("separate", "fused", "nolone"):
                    a, b = out.get((c, "G_" + e, cell), {}), out.get((c, "G_optional", cell), {})
                    for rr in [r]:
                        if rr in a and rr in b:
                            out[c, "dG_" + e, cell][rr] = a[rr] - b[rr]
    return out


def arr(d):
    return [d[r] for r in sorted(d)]


CON = {sm: contrasts(sm) for sm in ("KN", "WB")}
S = {sm: {k: summ(arr(v)) for k, v in CON[sm].items()} for sm in CON}
VER = {sm: {k: verdict(s, ERR[k[0]]) for k, s in S[sm].items() if k[1].startswith("G_")} for sm in S}
ccsv = pd.read_csv(RES / "contrasts.csv")


def cs(cell):
    return f"({cell[0]},{cell[1] // 1000}k)"


print("\n=== 1. G by cell ===")
mism, nchk = [], 0
for c in CORPORA:
    for e in ENCS:
        for cell in CELLS:
            k = (c, "G_" + e, cell)
            q = ccsv[(ccsv.corpus == c) & (ccsv.order == cell[0]) & (ccsv.B == cell[1]) & (ccsv.smoother == "KN")
                     & (ccsv.contrast == "G_" + e)]
            if k not in S["KN"]:
                print(f"  {CN[c]:4} {e:8} {cs(cell):9} unattainable")
                if len(q) and q.n_reps.iloc[0] > 0:
                    mism.append(k)
                continue
            s = S["KN"][k]
            v = VER["KN"][k]
            print(f"  {CN[c]:4} {e:8} {cs(cell):9} n={s['n']} {fmt(s)} {v}")
            nchk += 1
            q = q.iloc[0]
            theirs = str(q.verdict).replace("Unigram", "unigram")
            if (abs(q["mean"] - s["m"]) > 1e-4 or abs(q.lo95 - s["lo"]) > 1e-4 or abs(q.hi95 - s["hi"]) > 1e-4
                    or theirs != v or q.n_reps != s["n"]):
                mism.append((k, q["mean"], q.lo95, q.hi95, q.verdict))
verdict_line("1: G, CI, verdicts equal contrasts.csv (KN)", f"{nchk} rows compared, differences: {mism}", not mism)


def enc_changes(SS):
    out = []
    for e in ("separate", "fused", "nolone"):
        for cell in CELLS:
            ss = [SS.get((c, "dG_" + e, cell)) for c in CORPORA]
            if all(s and s["n"] >= 3 and abs(s["m"]) > 0.1 and (s["lo"] > 0 or s["hi"] < 0) for s in ss):
                out.append((e, cell))
    return out


def holm(ps):
    idx = np.argsort(ps)
    surv = 0
    for i, j in enumerate(idx):
        if ps[j] * (len(ps) - i) < 0.05:
            surv += 1
        else:
            break
    return surv, set(idx[:surv])


print("\n=== 2. encoding changes ===")
for c in CORPORA:
    for e in ("separate", "fused", "nolone"):
        for cell in CELLS:
            if (c, "dG_" + e, cell) in S["KN"]:
                print(f"  {CN[c]:4} dG_{e:8} {cs(cell):9} {fmt(S['KN'][c, 'dG_' + e, cell])}")
claimed = {("fused", (1, 20000)), ("separate", (2, 20000)), ("nolone", (1, 20000)), ("nolone", (2, 50000))}
got = enc_changes(S["KN"])
verdict_line("2a: encoding changes = fused(1,20k), separate(2,20k), nolone(1,20k),(2,50k)",
             [(e, cs(x)) for e, x in got], set(got) == claimed)
for sm in ("KN", "WB"):
    rev = []
    for c in CORPORA:
        for cell in CELLS:
            vs = {e: VER[sm].get((c, "G_" + e, cell)) for e in ENCS}
            if "BPE better" in vs.values() and "unigram better" in vs.values():
                rev.append((c, cs(cell), vs))
    verdict_line(f"2b: no verdict reversal across 3 encodings ({sm})", rev or "none", not rev)

print("\n=== 3. Holm ===")
for c, exp in zip(CORPORA, [(7, 10), (4, 8)]):
    keys = [(c, "dG_" + e, x) for e in ("separate", "fused") for x in CELLS
            if (c, "dG_" + e, x) in S["KN"] and S["KN"][c, "dG_" + e, x]["n"] >= 3]
    n, sel = holm([S["KN"][k]["p"] for k in keys])
    for i, k in enumerate(keys):
        print(f"  {CN[c]} {k[1]:12} {cs(k[2])} p={S['KN'][k]['p']:.3g} {'survives' if i in sel else ''}")
    verdict_line(f"3: Holm {c} {exp[0]} of {exp[1]}", f"{n} of {len(keys)}", (n, len(keys)) == exp)

print("\n=== 4. KN vs WB verdicts ===")
diff = []
for k in VER["KN"]:
    if k[1] != "G_nolone" and VER["KN"][k] != VER["WB"].get(k):
        diff.append((k[0], k[1][2:], k[2]))
        print(f"  {CN[k[0]]} {k[1][2:]} {cs(k[2])}: KN {fmt(S['KN'][k])} {VER['KN'][k]} | WB {fmt(S['WB'][k])} {VER['WB'].get(k)}")
verdict_line("4: exactly Gut (3,200k) separate and Wiki (3,150k) fused", [(a, b, cs(x)) for a, b, x in diff],
             set(diff) == {("gutenberg", "separate", (3, 200000)), ("wikitext", "fused", (3, 150000))})


# ---------------------------------------------------------------- 5 best within budget
def best(c, r, enc, t, B, orders):
    cands = []
    g = set(grid(c, t))
    for n in orders:
        for V, row in R.get((c, r, enc, t, n, "KN"), {}).items():
            if V in g and row["S"] <= B:
                cands.append((row["ce_dev"], V, n, row["ce_test"], row["S"]))
    return min(cands) if cands else None


BEST = {(c, r, e, t, B, o): best(c, r, e, t, B, o) for c in CORPORA for r in REPS for e in ENCS for t in TK
        for B in BUDGETS for o in [(1, 2, 3), (2, 3)]}


def bg(c, e, B, o):
    return summ([BEST[c, r, e, "bpe", B, o][3] - BEST[c, r, e, "unigram", B, o][3] for r in REPS])


print("\n=== 5. best within budget ===")
for o in [(1, 2, 3), (2, 3)]:
    for e in ENCS:
        for c in CORPORA:
            print(f"  orders {o} {e:8} {CN[c]:4} " + "  ".join(f"{B // 1000}k {fmt(bg(c, e, B, o))}" for B in BUDGETS))
for c, exp in zip(CORPORA, [[-0.772, -1.023, -0.003, 0.024], [-0.707, -0.669, 0.001, -0.010]]):
    g = [bg(c, "optional", B, (1, 2, 3))["m"] for B in BUDGETS]
    verdict_line(f"5a: G optional best-within {c} {exp}", [f"{x:+.4f}" for x in g],
                 all(abs(x - y) < 6e-4 for x, y in zip(g, exp)))
g = [bg(c, "separate", 50000, (1, 2, 3))["m"] for c in CORPORA]
verdict_line("5b: separate at 50k +0.468/+0.321", [f"{x:+.4f}" for x in g], abs(g[0] - .468) < 6e-4 and abs(g[1] - .321) < 6e-4)
s = [bg(c, "optional", 50000, (2, 3)) for c in CORPORA]
verdict_line("5c: orders 2-3 optional 50k +0.097/+0.134, CIs include 0", [fmt(x) for x in s],
             abs(s[0]["m"] - .097) < 6e-4 and abs(s[1]["m"] - .134) < 6e-4 and all(x["lo"] <= 0 <= x["hi"] for x in s))
ords = {(c, B): [BEST[c, r, "optional", "bpe", B, (1, 2, 3)][2] for r in REPS] for c in CORPORA for B in (20000, 50000)}
oe = {(c, e, B): [BEST[c, r, e, "bpe", B, (1, 2, 3)][2] for r in REPS] for c in CORPORA for e in ENCS[1:] for B in (20000, 50000)}
verdict_line("5d: BPE chosen order 1 at 20k and 50k in all reps (optional)", ords, all(v == [1] * 5 for v in ords.values()))
print("  other encodings, BPE chosen orders:", {k: v for k, v in oe.items() if v != [1] * 5} or "all 1")


# ---------------------------------------------------------------- 6 character model and word list
def char_ce(c, r, enc, B):
    pts = [R[c, r, enc, "char", n, "KN"] for n in range(1, 9)]
    pts = [next(iter(p.values())) for p in pts]
    out = []
    for l, h in zip(pts[:-1], pts[1:]):
        if (l["S"] - B) * (h["S"] - B) <= 0:
            a = 0 if l["S"] == h["S"] else math.log(B / l["S"]) / math.log(h["S"] / l["S"])
            out.append(((1 - a) * l["ce_dev"] + a * h["ce_dev"], (1 - a) * l["ce_test"] + a * h["ce_test"]))
    return min(out)[1] if out else None


class CharWB:
    """Witten-Bell character trigram over a-z plus '$'; one start symbol '^'."""

    def __init__(self, words, counts):
        self.t = [defaultdict(lambda: defaultdict(float)) for _ in range(3)]
        for w, k in zip(words, counts):
            s = "^" + w + "$"
            for i in range(1, len(s)):
                for n in range(3):
                    if i - n >= 0:
                        self.t[n][s[i - n:i]][s[i]] += k
        self.tot = [{h: (sum(d.values()), len(d)) for h, d in t.items()} for t in self.t]
        self.memo = {}

    def p(self, h, x):
        key = (h, x)
        if key not in self.memo:
            pr = 1 / 27
            for n in range(3):
                if len(h) < n:
                    break
                hh = h[len(h) - n:]
                if hh in self.tot[n]:
                    tot, types = self.tot[n][hh]
                    pr = (self.t[n][hh].get(x, 0) + types * pr) / (tot + types)
            self.memo[key] = pr
        return self.memo[key]

    def logword(self, w):
        s = "^" + w + "$"
        return sum(math.log2(self.p(s[max(0, i - 2):i], s[i])) for i in range(1, len(s)))


LIST, KS = {}, {}
for c in CORPORA:
    for r in REPS:
        d = DATA[c, r]
        tr = d["tr"].sort_values(["count", "word"], ascending=[False, True])
        words, counts = tr.word.tolist(), tr["count"].to_numpy().astype(float)
        N = counts.sum()
        m = CharWB(words, counts)
        lt = {w: m.logword(w) for w in set(words) | set(d["words"])}
        q_train = np.array([2.0 ** lt[w] for w in words])
        S3 = next(iter(R[c, r, "char27", "char", 3, "KN"].values()))["S"]
        for B in BUDGETS:
            K = max(0, min(B - S3, len(words)))
            top = {w: k / (N + K) for w, k in zip(words[:K], counts[:K])}
            rest = 1 - sum(top.values())
            denom = 1 - q_train[:K].sum() - 0.0
            lp = np.array([math.log2(top[w]) if w in top else math.log2(rest) + lt[w] - math.log2(denom) for w in d["words"]])
            LIST[c, r, B] = -(d["cnt"] @ lp) / d["cnt"].sum()
            KS[c, r, B] = K

print("\n=== 6. baselines ===")
claims = {20000: (12.46, 11.18, 13.24, 11.89, 16.25, 13.65, 12.77, 11.24), 50000: (12.07, 10.89, 13.10, 11.56, 14.86, 12.48, 11.74, 10.66),
          150000: (11.53, 10.53, 11.53, 10.53, 13.16, 11.22, 11.47, 10.56), 200000: (11.45, 10.49, 11.42, 10.50, 12.71, 10.96, 11.47, 10.56)}
CH = {(c, r, e, B): char_ce(c, r, e, B) for c in CORPORA for r in REPS for e in ("char27", "char52") for B in BUDGETS}
for B, exp in claims.items():
    vals = []
    for f in (lambda c, r: BEST[c, r, "optional", "bpe", B, (1, 2, 3)][3], lambda c, r: BEST[c, r, "optional", "unigram", B, (1, 2, 3)][3],
              lambda c, r: CH[c, r, "char27", B], lambda c, r: LIST[c, r, B]):
        vals += [float(np.mean([f(c, r) for r in REPS])) for c in CORPORA]
    off = [f"{n}:{v:.4f} vs {e}" for n, v, e in zip(["bpeW", "bpeG", "uniW", "uniG", "charW", "charG", "listW", "listG"], vals, exp)
           if abs(v - e) > 0.00501]
    verdict_line(f"6a: test CE at {B // 1000}k (W/G: BPE, Unigram, char a-z, list) {exp}",
                 " ".join(f"{v:.4f}" for v in vals) + (f"  off: {off}" if off else ""), not off)
    print("  K per rep:", {CN[c]: [int(KS[c, r, B]) for r in REPS] for c in CORPORA},
          " char52:", " ".join(f"{np.mean([CH[c, r, 'char52', B] for r in REPS]):.4f}" for c in CORPORA))
for e in ENCS:
    fail = [(c, r, B // 1000, t, ch) for c in CORPORA for r in REPS for B in BUDGETS for t in TK for ch in ("char27", "char52")
            if not BEST[c, r, e, t, B, (1, 2, 3)][3] < CH[c, r, ch, B]]
    verdict_line(f"6b: both tokenizers ({e}) beat char27 and char52 in every rep and budget", fail or "no failures", not fail)
for B in BUDGETS:
    for c in CORPORA:
        w = {t: sum(LIST[c, r, B] < BEST[c, r, "optional", t, B, (1, 2, 3)][3] for r in REPS) for t in TK}
        d = {t: summ([LIST[c, r, B] - BEST[c, r, "optional", t, B, (1, 2, 3)][3] for r in REPS]) for t in TK}
        print(f"  {CN[c]} {B // 1000}k list beats (reps of 5) {w}; list-minus-tok " + ", ".join(f"{t} {fmt(d[t])}" for t in TK))
        if B == 50000:
            verdict_line(f"6c: list beats both at 50k in every rep ({c})", w, all(v == 5 for v in w.values()))

# ---------------------------------------------------------------- 7, 8
print("\n=== 7. lone-'$' split (1,20k) optional ===")
groups = {"only unigram": (False, True), "only BPE": (True, False), "neither": (False, False), "both": (True, True)}
split = defaultdict(list)
for c in CORPORA:
    for r in REPS:
        d = DATA[c, r]
        fl = []
        for t in TK:
            k = (c, r, "optional", t, 1, 20000)
            b = BR[k]
            V = b["hi"] if b["a"] >= 0.5 else b["lo"]
            fl.append(np.load(W / f"scratch/units/{c}_r{r}_optional_{t}_V{V}.npz")[f"{t}__lone"])
        contrib = d["cnt"] * (LP[c, r, "optional", "unigram", 1, 20000] - LP[c, r, "optional", "bpe", 1, 20000])
        for name, (fb, fu) in groups.items():
            m = (fl[0] == fb) & (fl[1] == fu)
            split[c, name, "contrib"].append(contrib[m].sum() / d["cnt"].sum())
            split[c, name, "share"].append(d["cnt"][m].sum() / d["cnt"].sum())
for name in groups:
    print(f"  {name:13} " + "  ".join(f"{CN[c]} contribution {fmt(summ(split[c, name, 'contrib']))} token share {np.mean(split[c, name, 'share']):.4f}" for c in CORPORA))
for name, exp in [("only unigram", (-0.29, -0.30)), ("neither", (-0.50, -0.42))]:
    v = [np.mean(split[c, name, "contrib"]) for c in CORPORA]
    verdict_line(f"7: contribution to G, '{name}' {exp} (W/G)", [f"{x:+.4f}" for x in v], all(abs(x - y) < 0.00501 for x, y in zip(v, exp)))

print("\n=== 8. never-seen words, (2,20k) ===")
for e, exp in [("optional", (-0.255, -0.177)), ("separate", (0.125, 0.354))]:
    ss = []
    for c in CORPORA:
        x = []
        for r in REPS:
            d = DATA[c, r]
            u = ~d["seen"]
            x.append(d["cnt"][u] @ (LP[c, r, e, "unigram", 2, 20000] - LP[c, r, e, "bpe", 2, 20000])[u] / d["cnt"][u].sum())
        ss.append(summ(x))
    verdict_line(f"8: unseen G {e} {exp}", [fmt(s) for s in ss], all(abs(s["m"] - y) < 6e-4 for s, y in zip(ss, exp)))

# ---------------------------------------------------------------- 9
print("\n=== 9. correlations (2,50k) optional ===")
rng = np.random.default_rng(12345)
cor, shuf = defaultdict(list), []
for c in CORPORA:
    for r in REPS:
        d = DATA[c, r]
        for t in TK:
            lp = LP[c, r, "optional", t, 2, 50000]
            for g, gm in [("seen", d["seen"]), ("unseen", ~d["seen"])]:
                m = gm & (d["cnt"] >= 5)
                x, y = lp[m], np.log2(d["cnt"][m])
                for name, f in [("pearson", stats.pearsonr), ("spearman", stats.spearmanr)]:
                    cor[c, t, g, name].append(f(x, y)[0])
                    shuf.append((g, f(x, rng.permutation(y))[0]))
                cor[c, t, g, "n"].append(int(m.sum()))
for k, v in cor.items():
    print(f"  {CN[k[0]]} {k[1]:7} {k[2]:6} {k[3]:8} mean {np.mean(v):.4f}  reps {np.min(v):.4f}..{np.max(v):.4f}")
for g, lo, hi in [("seen", 0.47, 0.62), ("unseen", 0.00, 0.03)]:
    v = [np.mean(x) for k, x in cor.items() if k[2] == g and k[3] != "n"]
    verdict_line(f"9: {g} correlations {lo} to {hi}", f"min {min(v):.4f} max {max(v):.4f}",
                 min(v) >= lo - 0.005 and max(v) <= hi + 0.005 and (g == "unseen" or (abs(min(v) - lo) < .005 and abs(max(v) - hi) < .005)))
for g in ("seen", "unseen"):
    v = [x for gg, x in shuf if gg == g]
    print(f"  placebo (shuffled test counts) {g}: mean {np.mean(v):+.4f}, max |r| {np.max(np.abs(v)):.4f}")

# ---------------------------------------------------------------- 10
print("\n=== 10. frozen predictions ===")
print("  SHA-256", hashlib.sha256((RES / "predictions_frozen.md").read_bytes()).hexdigest())
W_, G_ = CORPORA
for sm in ("KN", "WB"):
    s = S[sm]

    def m(c, k, cell):
        return s[c, k, cell]["m"]

    def note(c, keys, cell):
        out = []
        for k in keys:
            x = s[c, k, cell]
            if x["lo"] <= 0 <= x["hi"]:
                out.append(f"{CN[c]} {k} CI includes 0 {fmt(x)}")
            if abs(x["m"]) < ERR[c]:
                out.append(f"{CN[c]} |{k}|={abs(x['m']):.4f} < interp err")
        return out

    cl = defaultdict(list)

    def add(P, text, ok, notes):
        cl[P].append((text, bool(ok), notes))

    a, b, c3, d3, e3 = CELLS
    for c, k, cell, op in [(W_, "G_optional", b, "<0"), (G_, "G_optional", b, "<=0"), (W_, "G_optional", c3, ">0"),
                           (G_, "G_optional", c3, ">0"), (W_, "G_optional", e3, "<0")]:
        x = m(c, k, cell)
        add("P1", f"{CN[c]} G{cs(cell)}{op}", x < 0 if op == "<0" else x <= 0 if op == "<=0" else x > 0, note(c, [k], cell))
    for c in CORPORA:
        add("P2", f"{CN[c]} dGsep(2,20k)>=.15", m(c, "dG_separate", b) >= .15, note(c, ["dG_separate"], b))
        add("P2", f"{CN[c]} Gsep(2,20k)>0", m(c, "G_separate", b) > 0, note(c, ["G_separate"], b))
    for c, cell in [(W_, d3), (G_, d3), (W_, e3)]:
        add("P2", f"{CN[c]} dGsep{cs(cell)}<0", m(c, "dG_separate", cell) < 0, note(c, ["dG_separate"], cell))
    add("P3", "Wiki Gfused(1,20k)<0", m(W_, "G_fused", a) < 0, note(W_, ["G_fused"], a))
    add("P3", "Wiki dGfused(1,20k)>=.15", m(W_, "dG_fused", a) >= .15, note(W_, ["dG_fused"], a))
    for c in CORPORA:
        add("P3", f"{CN[c]} dGfused(2,20k)>0", m(c, "dG_fused", b) > 0, note(c, ["dG_fused"], b))
        for cell in (a, b):
            add("P4", f"{CN[c]} dGnolone{cs(cell)}>0", m(c, "dG_nolone", cell) > 0, note(c, ["dG_nolone"], cell))
            add("P4", f"{CN[c]} |Gnl-Gf|<|Go-Gf| {cs(cell)}",
                abs(m(c, "G_nolone", cell) - m(c, "G_fused", cell)) < abs(m(c, "G_optional", cell) - m(c, "G_fused", cell)), [])
    for c in CORPORA:
        def ce(cond):
            vals = []
            for r in REPS:
                if sm == "KN":
                    vals.append(CE[c, r, "optional", cond, 2, 50000])
                else:
                    vals.append(bracket(c, r, "optional", cond, 2, 50000, sm)["test"])
            return np.array(vals)
        u, bp, nl, lg = ce("unigram"), ce("bpe"), ce("unigram_nolone"), ce("unigram_longest")
        for text, diffv, ok in [("longest<unigram", u - lg, (u - lg).mean() > 0), ("longest<bpe", bp - lg, (bp - lg).mean() > 0),
                                ("ban>=half", (u - nl) - 0.5 * (u - lg), (u - lg).mean() > 0 and (u - nl).mean() >= 0.5 * (u - lg).mean())]:
            x = summ(diffv)
            nt = ([f"CI includes 0 {fmt(x)}"] if x["lo"] <= 0 <= x["hi"] else []) + \
                 ([f"margin {x['m']:+.4f} < interp err"] if abs(x["m"]) < ERR[c] else [])
            add("P5", f"{CN[c]} {text} ({fmt(x)})", ok, nt)
    counts = {P: f"{sum(o for _, o, _ in v)}/{len(v)}" for P, v in sorted(cl.items())}
    verdict_line(f"10 {sm}: P1 5/5 P2 7/7 P3 2/4 P4 0/8 P5 4/6", counts,
                 counts == {"P1": "5/5", "P2": "7/7", "P3": "2/4", "P4": "0/8", "P5": "4/6"})
    for P, v in sorted(cl.items()):
        for text, ok, nt in v:
            if (ok and nt) or (not ok and P in ("P3", "P5")):
                print(f"    {sm} {P} {'PASS' if ok else 'FAIL'} {text}: {nt}")

# ---------------------------------------------------------------- 11
print("\n=== 11. midpoints and monotonicity ===")
for c, eb, ea in [("wikitext", 0.056, 0.0402), ("gutenberg", 0.034, 0.0286)]:
    verdict_line(f"11a: {c} midpoint error before adding sizes {eb}", f"{BEFORE[c]:.4f}", abs(BEFORE[c] - eb) < 5e-4)
    verdict_line(f"1/11: {c} residual interpolation error {ea} (scratch/residual rows)", f"{ERR[c]:.4f}", abs(ERR[c] - ea) < 5e-5)
pairs, drops = 0, []
for (c, r, enc, cond, n, sm), pts in R.items():
    if sm != "KN" or cond == "char":
        continue
    g = grid(c, cond)
    for lo, hi in zip(g[:-1], g[1:]):
        if lo in pts and hi in pts:
            pairs += 1
            if pts[hi]["S"] <= pts[lo]["S"]:
                drops.append((n, (pts[lo]["S"] - pts[hi]["S"]) / pts[lo]["S"], cond))
mx = max(x[1] for x in drops)
verdict_line("11b: S not increasing in 32 of 5472 neighbouring pairs, order 3 only, largest drop 0.64%",
             f"{len(drops)} of {pairs}, orders {sorted({x[0] for x in drops})}, largest drop {100 * mx:.4f}%, "
             f"flat pairs {sum(x[1] == 0 for x in drops)}",
             (len(drops), pairs) == (32, 5472) and {x[0] for x in drops} == {3} and abs(100 * mx - 0.64) < 0.005)

# variant: neighbouring sizes among ALL sizes present in rows (incl. midpoint units not added to the grid)
p2, d2 = 0, []
for (c, r, enc, cond, n, sm), pts in R.items():
    if sm != "KN" or cond == "char":
        continue
    vs = sorted(pts)
    for lo, hi in zip(vs[:-1], vs[1:]):
        p2 += 1
        if pts[hi]["S"] <= pts[lo]["S"]:
            d2.append((n, (pts[lo]["S"] - pts[hi]["S"]) / pts[lo]["S"]))
print(f"  variant (all V in rows): {len(d2)} of {p2}, orders {sorted({x[0] for x in d2})}, largest drop {100 * max(x[1] for x in d2):.4f}%")

# comparison only: correlations.csv (aggregated) for claim 9
q = pd.read_csv(RES / "correlations.csv")
q = q[(q.order == 2) & (q.B == 50000) & (q.smoother == "KN") & (q.encoding == "optional") & q.condition.isin(TK)]
q = q[q.rep.astype(str).str.fullmatch(r"\d+")]
g = q.groupby(["corpus", "condition"])[["pearson_seen", "spearman_seen", "pearson_unseen", "spearman_unseen"]].mean()
print("\n=== 9 (compare with correlations.csv, rep rows averaged) ===")
print(g.to_string(float_format=lambda x: f"{x:.4f}"))

# ---------------------------------------------------------------- 12 placebo
print("\n=== 12. placebo (swap BPE/Unigram log2P per word, 200 repeats) ===")
NREP = 200
rng = np.random.default_rng(2026)
keys = [(e, cell) for e in ENCS + ["nolone"] for cell in CELLS]
PG = {}
for c in CORPORA:
    for r in REPS:
        d = DATA[c, r]
        ks, rows = [], []
        for e, cell in keys:
            a = (c, r, "optional" if e == "nolone" else e, "bpe") + cell
            b = (c, r, "optional" if e == "nolone" else e, "unigram_nolone" if e == "nolone" else "unigram") + cell
            if a in LP and b in LP:
                ks.append((e, cell))
                rows.append(d["cnt"] * (LP[b] - LP[a]) / d["cnt"].sum())
        sign = 1.0 - 2.0 * (rng.random((len(d["cnt"]), NREP)) < 0.5)
        vals = np.array(rows) @ sign
        for k, v in zip(ks, vals):
            PG.setdefault((c,) + k, {})[r] = v
better = better_noerr = total = changes = tested = 0
hs = {c: [] for c in CORPORA}
for i in range(NREP):
    ss = {}
    for (c, e, cell), v in PG.items():
        g = [v[r][i] for r in sorted(v)]
        if e != "nolone":
            s = summ(g)
            if s["n"] >= 3:
                total += 1
                better += verdict(s, ERR[c]).endswith("better")
                better_noerr += verdict(s, None).endswith("better")
        if e != "optional":
            o = PG[c, "optional", cell]
            ss[c, "dG_" + e, cell] = summ([v[r][i] - o[r][i] for r in sorted(v) if r in o])
    changes += len(enc_changes(ss))
    tested += sum(all((c, "dG_" + e, x) in ss and ss[c, "dG_" + e, x]["n"] >= 3 for c in CORPORA)
                  for e in ("separate", "fused", "nolone") for x in CELLS)
    for c in CORPORA:
        hs[c].append(holm([s["p"] for k, s in ss.items() if k[0] == c and k[1] != "dG_nolone" and s["n"] >= 3])[0])
print(f"  share of placebo G verdicts 'better': {better / total:.4f} with interp rule, {better_noerr / total:.4f} without ({total} verdicts)")
print(f"  share of placebo encoding changes that count: {changes / tested:.4f} ({changes} of {tested})")
print("  mean Holm survivors: " + ", ".join(f"{c} {np.mean(v):.4f} (share of repeats with >=1: {np.mean(np.array(v) > 0):.4f})" for c, v in hs.items()))
