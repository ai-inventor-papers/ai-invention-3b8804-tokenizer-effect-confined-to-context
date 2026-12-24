"""Independent audit of the published numbers, from raw result rows, word counts and saved vocabularies.

Does not import src/ and does not use any aggregated table as input to a recomputation.
Run: python results/rederive.py > results/rederive_output.txt
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
from scipy import stats
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CORPORA = ["wikitext", "gutenberg"]
REPS = range(5)
PRIMARY = [(2, 20000), (2, 50000), (3, 200000)]
EXPL = (3, 150000)
T95, T90 = stats.t.ppf(0.975, 4), stats.t.ppf(0.95, 4)
rng = np.random.default_rng(12345)


def P(*a):
    print(*a, flush=True)


N_OK = [0, 0]


def claim(name, published, recomputed, ok):
    N_OK[0 if ok else 1] += 1
    P(f"{name} | {published} | {recomputed} | {'OK' if ok else 'MISMATCH'}")


def num(name, published, value, dec):
    claim(name, f"{published:.{dec}f}", f"{value:.{dec + 2}f}", abs(value - published) <= 0.5 * 10 ** -dec + 1e-9)


# ---------------------------------------------------------------- raw rows
grid, marg = {}, {}   # key (corpus, rep, smoothing, cond, n, V_req) / (corpus, rep, cond, n, V_req)
n_rows = 0
max_ce_err = max_ceall_err = 0.0
for corpus in CORPORA:
    for r in REPS:
        for p in "ABCD":
            for line in open(RES / "raw" / f"{p}_{corpus}_r{r}.jsonl"):
                row = json.loads(line)
                n_rows += 1
                words = np.array(row["doc_words"], float)
                if row["type"] == "grid":
                    row["loss"] = np.array(row.pop("doc_loss"), float)
                    row["words"] = words
                    max_ce_err = max(max_ce_err, abs(row["loss"].sum() / words.sum() - row["CE"]))
                    k = (corpus, r, row["smoothing"], row["condition"], row["n"], row["V_req"])
                    assert k not in grid
                    grid[k] = row
                else:
                    row["loss"] = np.array(row.pop("doc_loss_all"), float)
                    row["words"] = words
                    max_ceall_err = max(max_ceall_err, abs(row["loss"].sum() / words.sum() - row["CE_all"]))
                    k = (corpus, r, row["condition"], row["n"], row["V_req"])
                    assert k not in marg
                    marg[k] = row
P(f"raw rows: {n_rows}; grid {len(grid)}, marginal {len(marg)}")
claim("CE = sum(doc_loss)/sum(doc_words), all grid rows (max err)", "0", f"{max_ce_err:.2e}", max_ce_err < 1e-6)
claim("CE_all = sum(doc_loss_all)/sum(doc_words) (max err)", "0", f"{max_ceall_err:.2e}", max_ceall_err < 1e-6)

counts = {}
for corpus in CORPORA:
    for r in REPS:
        t = pq.read_table(ROOT / "data" / "doc_counts" / f"{corpus}_r{r}.parquet").to_pydict()
        counts[corpus, r] = t


# ---------------------------------------------------------------- 1. own modified Kneser-Ney
def recompute_cell(corpus, r, cond, n, V):
    tok = cond.split("_")[0]
    sp = spm.SentencePieceProcessor(model_file=str(RES / "vocabs" / f"{corpus}_r{r}" / f"{tok}_V{V}.model"))
    row = grid[corpus, r, "kn", cond, n, V]
    t = counts[corpus, r]
    train, test = Counter(), defaultdict(Counter)
    for s, d, w, c in zip(t["split"], t["doc_id"], t["word"], t["count"]):
        if s == "train":
            train[w] += c
        elif s == "test":
            test[d][w] += c
    seg = {}

    def segment(w):
        if w not in seg:
            ids = sp.encode(w + "$")
            assert min(ids) >= 1 and "".join(sp.id_to_piece(i) for i in ids) == w + "$"
            seg[w] = tuple(i - 1 for i in ids)
        return seg[w]

    BOS = -1
    raw = [None] + [defaultdict(int) for _ in range(n)]
    for w, c in train.items():
        h = (BOS,) + segment(w)
        for i in range(len(h) - 1):
            end = i + 2
            for k in range(1, min(n, i + 2) + 1):
                raw[k][h[end - k:end]] += c
    S = sum(len(raw[k]) for k in range(1, n + 1))
    adj = [None] * (n + 1)
    adj[n] = raw[n]
    for k in range(1, n):
        cont = defaultdict(int)
        for g in raw[k + 1]:
            cont[g[1:]] += 1
        adj[k] = {g: (raw[k][g] if (k > 1 and g[0] == BOS) else cont[g]) for g in raw[k]}
    ctx = [None]
    for k in range(1, n + 1):
        d = defaultdict(lambda: [0, 0, 0, 0])
        for g, c in adj[k].items():
            e = d[g[:-1]]
            e[0] += c
            if c > 0:
                e[min(c, 3)] += 1
        ctx.append(dict(d))
    D = row["discounts"]
    assert len(D) == n
    V_act = sp.get_piece_size() - 1

    def prob(g):
        p = 1.0 / V_act
        for k in range(1, len(g) + 1):
            sub = g[-k:]
            e = ctx[k].get(sub[:-1])
            if e is None:
                continue
            c = adj[k].get(sub, 0)
            d1, d2, d3 = D[k - 1]
            disc = 0 if c == 0 else (d1, d2, d3)[min(c, 3) - 1]
            p = (max(c - disc, 0) + (d1 * e[1] + d2 * e[2] + d3 * e[3]) * p) / e[0]
        return p

    lw = {}

    def logp(w):
        if w not in lw:
            h = (BOS,) + segment(w)
            lw[w] = sum(-math.log2(prob(h[max(0, i + 2 - n):i + 2])) for i in range(len(h) - 1))
        return lw[w]

    loss = np.array([sum(c * logp(w) for w, c in test[d].items()) for d in row["doc_ids"]])
    words = np.array([sum(test[d].values()) for d in row["doc_ids"]], float)
    return loss.sum() / words.sum(), S, float(np.max(np.abs(loss - row["loss"]))), bool(np.array_equal(words, row["words"])), row


P("\n=== 1. From-scratch modified Kneser-Ney recomputation ===")
for corpus, r, V in [("wikitext", 0, 700), ("gutenberg", 2, 1200)]:
    for cond in ["bpe_native", "unigram_native"]:
        for n in (2, 3):
            ce, S, dl, wok, row = recompute_cell(corpus, r, cond, n, V)
            claim(f"own KN {corpus} r{r} {cond} V={V} n={n}: CE", f"{row['CE']:.8f}",
                  f"{ce:.8f} (max per-doc loss diff {dl:.1e}, doc words equal {wok})", abs(ce - row["CE"]) < 1e-5 and wok)
            claim(f"own KN {corpus} r{r} {cond} V={V} n={n}: S", row["S"], S, S == row["S"])


# ---------------------------------------------------------------- matched size
def points(corpus, r, cond, n, sm):
    Vs = sorted(k[5] for k in grid if k[:5] == (corpus, r, sm, cond, n))
    return [grid[corpus, r, sm, cond, n, V] for V in Vs]


def bracket(corpus, r, cond, n, B, sm="kn"):
    pts = points(corpus, r, cond, n, sm)
    hits = []
    for a, b in zip(pts, pts[1:]):
        if (a["S"] - B) * (b["S"] - B) <= 0 and a["S"] != b["S"]:
            hits.append((a, b, (math.log(B) - math.log(a["S"])) / (math.log(b["S"]) - math.log(a["S"]))))
    return hits[0] if hits else None


def qty(row, q, corpus, r):
    if q == "CE":
        return row["loss"].sum() / row["words"].sum()
    if q == "CE_all":
        m = marg[corpus, r, row["condition"], row["n"], row["V_req"]]
        return m["loss"].sum() / m["words"].sum()
    if q == "mass":
        return -math.log2(row["C"])
    if q == "CE_canon":
        return row["loss"].sum() / row["words"].sum() + math.log2(row["C"])
    if q == "slope":
        raise KeyError
    return row[q]


def matched(corpus, cond, n, B, q="CE", sm="kn", method="linear"):
    """5 replicate values, or None when any replicate lacks a bracket."""
    out = []
    for r in REPS:
        br = bracket(corpus, r, cond, n, B, sm)
        if br is None:
            return None
        a, b, w = br
        if method == "linear":
            out.append((1 - w) * qty(a, q, corpus, r) + w * qty(b, q, corpus, r))
        else:
            pts = sorted(points(corpus, r, cond, n, sm), key=lambda x: x["S"])
            xs, ys = [], []
            for x in pts:
                if not xs or math.log(x["S"]) > xs[-1]:
                    xs.append(math.log(x["S"]))
                    ys.append(qty(x, q, corpus, r))
            out.append(float(PchipInterpolator(xs, ys)(math.log(B))))
    return np.array(out)


def contrasts(corpus, n, B, sm="kn", method="linear"):
    g = lambda c, q="CE": matched(corpus, c, n, B, q, sm, method)
    bn, un = g("bpe_native"), g("unigram_native")
    bv, uv = g("bpe_viterbi"), g("unigram_viterbi")
    bl, ul = g("bpe_longest"), g("unigram_longest")
    if any(x is None for x in (bn, un, bv, uv, bl, ul)):
        return None
    out = dict(bpe=bn, uni=un, gap=bn - un, vocab=bv - uv, seg=(bn - un) - (bv - uv),
               vocab_longest=bl - ul, seg_longest=(bn - un) - (bl - ul))
    if sm == "kn":
        gall = g("bpe_native", "CE_all") - g("unigram_native", "CE_all")
        out.update(gall=gall, gmgall=(bn - un) - gall,
                   gain_bpe=bn - g("bpe_native", "CE_all"), gain_uni=un - g("unigram_native", "CE_all"),
                   mass=g("unigram_native", "mass") - g("bpe_native", "mass"),
                   gcanon=g("bpe_native", "CE_canon") - g("unigram_native", "CE_canon"))
    return out


def summ(v):
    m, se = v.mean(), v.std(ddof=1) / math.sqrt(len(v))
    p = 2 * stats.t.sf(abs(m / se), 4) if se > 0 else (0.0 if m else 1.0)
    return dict(m=m, lo=m - T95 * se, hi=m + T95 * se, lo90=m - T90 * se, hi90=m + T90 * se, p=p)


def equiv(s):
    return s["lo90"] > -0.02 and s["hi90"] < 0.02


def verdict(s, padj=None):
    if equiv(s):
        return "equivalent"
    direction = (padj < 0.05) if padj is not None else (s["lo"] > 0 or s["hi"] < 0)
    if direction:
        return "pos" if s["m"] > 0 else "neg"
    return "undecided"


def holm(pvals, m=9):
    order = sorted(pvals, key=pvals.get)
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        adj[k] = run
    return adj


res = {c: {b: contrasts(c, *b) for b in PRIMARY + [EXPL]} for c in CORPORA}
S_, V_ = {}, {}
for c in CORPORA:
    for b in PRIMARY + [EXPL]:
        if res[c][b] is not None:
            for k, v in res[c][b].items():
                S_[c, b, k] = summ(v)
    fam = {(b, k): S_[c, b, k]["p"] for b in PRIMARY if res[c][b] is not None for k in ("vocab", "seg", "gmgall")}
    adj = holm(fam)
    for (cc, b, k), s in list(S_.items()):
        if cc == c:
            V_[c, b, k] = verdict(s, adj.get((b, k)))

P("\n=== All recomputed matched-size contrasts (mean [95% CI] verdict) ===")
for (c, b, k), s in S_.items():
    if k not in ("bpe", "uni"):
        P(f"  {c} {b} {k}: {s['m']:+.4f} [{s['lo']:+.4f},{s['hi']:+.4f}] 90%[{s['lo90']:+.4f},{s['hi90']:+.4f}] "
          f"{V_[c, b, k]} reps={np.round(res[c][b][k], 4).tolist()}")

P("\n=== 2. Claims: claim | published | recomputed | OK/MISMATCH ===")
NAME = {"wikitext": "WikiText", "gutenberg": "Gutenberg"}
table = {
    ("wikitext", (2, 20000)): (15.378, 15.442, -.065, -.140, .011, "undecided", .036, "undecided", -.101, "neg", -.031),
    ("wikitext", (2, 50000)): (13.630, 13.467, .163, .136, .190, "pos", .357, "pos", -.194, "neg", .190),
    ("wikitext", (3, 200000)): (11.752, 11.786, -.034, -.039, -.029, "neg", -.014, "neg", -.020, "neg", -.032),
    ("gutenberg", (2, 20000)): (12.798, 12.820, -.023, -.086, .040, "undecided", .080, "undecided", -.103, "neg", -.004),
    ("gutenberg", (2, 50000)): (11.376, 11.200, .175, .156, .194, "pos", .265, "pos", -.090, "neg", .186),
}
for (c, b), t in table.items():
    tag = f"table {NAME[c]} {b}"
    for nm, pub, key in [("BPE CE", t[0], "bpe"), ("Uni CE", t[1], "uni"), ("gap", t[2], "gap"),
                         ("vocab term", t[6], "vocab"), ("seg term", t[8], "seg"), ("gap all-seg", t[10], "gall")]:
        num(f"{tag} {nm}", pub, S_[c, b, key]["m"], 3)
    num(f"{tag} gap CI lo", t[3], S_[c, b, "gap"]["lo"], 3)
    num(f"{tag} gap CI hi", t[4], S_[c, b, "gap"]["hi"], 3)
    for key, pub in [("gap", t[5]), ("vocab", t[7]), ("seg", t[9])]:
        claim(f"{tag} {key} verdict", pub, V_[c, b, key], V_[c, b, key] == pub)
claim("Gutenberg (3,200000) not reached", "not reached", "not reached" if res["gutenberg"][(3, 200000)] is None else "reached",
      res["gutenberg"][(3, 200000)] is None)
s9000 = [grid["gutenberg", r, "kn", c, 3, 9000]["S"] for r in REPS for c in
         ("bpe_native", "unigram_native", "bpe_viterbi", "unigram_viterbi", "bpe_longest", "unigram_longest")]
claim("Gutenberg order-3 S at V=9000", "176,000-189,000", f"{min(s9000)}-{max(s9000)}",
      round(min(s9000), -3) == 176000 and round(max(s9000), -3) == 189000)
nr = [(r, c) for r in REPS for c in ("bpe_native", "unigram_native", "bpe_viterbi", "unigram_viterbi", "bpe_longest",
                                     "unigram_longest") if bracket("gutenberg", r, c, 3, 200000) is None]
claim("primary_not_reached combinations", 30, len(nr), len(nr) == 30)
claim("Gutenberg primary tests available", "6 of 9", 3 * sum(res["gutenberg"][b] is not None for b in PRIMARY),
      sum(res["gutenberg"][b] is not None for b in PRIMARY) == 2)
g50 = [S_[c, (2, 50000), "gap"]["m"] for c in CORPORA]
claim("intro: unigram better by about 0.16-0.18 at (2,50k)", "0.16-0.18", np.round(g50, 4).tolist(),
      .155 <= min(g50) and max(g50) <= .185)
num("intro: BPE better by 0.03 at (3,200k) WikiText", -0.03, S_["wikitext", (3, 200000), "gap"]["m"], 2)
u20 = [V_[c, (2, 20000), "gap"] for c in CORPORA]
claim("intro: undecided at (2,20k) both corpora", "undecided x2", u20, u20 == ["undecided"] * 2)
opp = {f"{c} {b}": (round(S_[c, b, "vocab"]["m"], 3), round(S_[c, b, "seg"]["m"], 3)) for c in CORPORA for b in PRIMARY[:2]}
claim("intro: at order 2 vocab and seg terms have opposite signs", "opposite", opp, all(a * b < 0 for a, b in opp.values()))

# word length, bits per char, share
for c, pl, pb in [("wikitext", 5.875, .028), ("gutenberg", 5.267, .033)]:
    lens = []
    for r in REPS:
        t = counts[c, r]
        num_ = sum(k * (len(w) + 1) for s, w, k in zip(t["split"], t["word"], t["count"]) if s == "test")
        den = sum(k for s, k in zip(t["split"], t["count"]) if s == "test")
        lens.append(num_ / den)
    num(f"{NAME[c]} mean test word length incl. end symbol", pl, float(np.mean(lens)), 3)
    num(f"{NAME[c]} bits/char gap (2,50k)", pb, float(np.mean(res[c][(2, 50000)]["gap"] / np.array(lens))), 3)
    s = S_[c, (2, 50000), "gap"]["m"]
    share = (100 * s / S_[c, (2, 50000), "bpe"]["m"], 100 * s / S_[c, (2, 50000), "uni"]["m"])
    claim(f"{NAME[c]} gap share of CE (2,50k)", "about 1.2-1.6 %", np.round(share, 3).tolist(),
          1.15 <= share[0] and share[1] <= 1.65)

# bits per doubling
allsl = {}
for c in CORPORA:
    for b in PRIMARY:
        if res[c][b] is None:
            continue
        for cond in ("bpe_native", "unigram_native"):
            sl = []
            for r in REPS:
                a, bb, _ = bracket(c, r, cond, *b)
                sl.append((qty(a, "CE", c, r) - qty(bb, "CE", c, r)) / math.log2(bb["S"] / a["S"]))
            allsl[c, b, cond] = float(np.mean(sl))
            P(f"  bits gained per doubling {c} {b} {cond}: {np.mean(sl):.3f} (reps {np.round(sl, 2).tolist()})")
x = [v for (c, b, _), v in allsl.items() if b == (2, 50000)]
claim("bits per doubling of S at (2,50k)", "1.0-1.6", f"{min(x):.3f}-{max(x):.3f}", .95 <= min(x) <= 1.05 and 1.55 <= max(x) <= 1.65)
P(f"  (note: across all reached primary budgets the range is {min(allsl.values()):.3f}-{max(allsl.values()):.3f})")

# Witten-Bell
wbd = []
for (c, b) in table:
    w = contrasts(c, *b, sm="wb")
    wm, km = w["gap"].mean(), S_[c, b, "gap"]["m"]
    wbd.append(wm - km)
    P(f"  WB vs KN {c} {b}: gap {wm:+.4f} vs {km:+.4f}; vocab {w['vocab'].mean():+.4f} vs {S_[c, b, 'vocab']['m']:+.4f}; "
      f"seg {w['seg'].mean():+.4f} vs {S_[c, b, 'seg']['m']:+.4f}; WB gap verdict {verdict(summ(w['gap']))}")
    claim(f"WB same sign for primary mean gap {c} {b}", "same sign", f"{wm:+.4f} vs {km:+.4f}", wm * km > 0)
claim("WB 'nearly the same size' (max |WB-KN| over primary mean gaps)", "small", f"{max(map(abs, wbd)):.4f}", max(map(abs, wbd)) < .02)

# exploratory
for c, pub, pv in [("gutenberg", -.013, "equivalent"), ("wikitext", -.060, "neg")]:
    num(f"exploratory (3,150k) {NAME[c]} gap", pub, S_[c, EXPL, "gap"]["m"], 3)
    claim(f"exploratory (3,150k) {NAME[c]} verdict", pv, V_[c, EXPL, "gap"], V_[c, EXPL, "gap"] == pv)


# equal V
def eqv(c, n, V, a, b, table_="grid"):
    out = []
    for r in REPS:
        if table_ == "grid":
            x, y = grid[c, r, "kn", a, n, V], grid[c, r, "kn", b, n, V]
        else:
            x, y = marg[c, r, a, n, V], marg[c, r, b, n, V]
        out.append(x["loss"].sum() / x["words"].sum() - y["loss"].sum() / y["words"].sum())
    return np.array(out)


VS = {c: sorted({k[5] for k in grid if k[0] == c and k[3] == "bpe_native"}) for c in CORPORA}
claim("vocabulary sizes", "150..6000 (8), +9000 Gutenberg", VS,
      VS["wikitext"] == [150, 250, 400, 700, 1200, 2000, 3500, 6000] and VS["gutenberg"] == VS["wikitext"] + [9000])
for c, pub in [("wikitext", {"neg": 11, "pos": 1, "undecided": 3, "equivalent": 1}), ("gutenberg", {"neg": 15, "equivalent": 3})]:
    cells = {(n, V): verdict(summ(eqv(c, n, V, "bpe_native", "unigram_native"))) for n in (2, 3) for V in VS[c]}
    cnt = dict(Counter(cells.values()))
    claim(f"equal-V gap verdicts orders 2-3 {NAME[c]} (neg=BPE better)", pub, cnt, cnt == pub)
    P(f"    cells: {cells}")
    c1 = Counter(verdict(summ(eqv(c, 1, V, "bpe_native", "unigram_native"))) for V in VS[c])
    claim(f"order 1 unigram better in most cells {NAME[c]}", "most", dict(c1), c1["pos"] > len(VS[c]) / 2)
    pubv = -.14 if c == "wikitext" else -.15
    s = summ(eqv(c, 2, 1200, "bpe_viterbi", "unigram_viterbi"))
    num(f"equal-V vocab term order 2 V=1200 {NAME[c]}", pubv, s["m"], 2)
    for n in (2, 3):
        P(f"    equal-V vocab term (Viterbi) {c} n={n}: " + str({V: round(float(eqv(c, n, V, 'bpe_viterbi', 'unigram_viterbi').mean()), 3) for V in VS[c]}))
    fewer = {V: float(np.mean([1 - grid[c, r, "kn", "unigram_native", 2, V]["S"] / grid[c, r, "kn", "bpe_native", 2, V]["S"]
                               for r in REPS])) for V in VS[c]}
    pubf = 16 if c == "gutenberg" else 10
    mx = 100 * max(fewer.values())
    claim(f"unigram stores up to X% fewer order-2 n-grams (mean over reps) {NAME[c]}", pubf, f"{mx:.2f}", abs(mx - pubf) <= .5)
    P(f"    fewer %, by V: { {V: round(100 * v, 2) for V, v in fewer.items()} }")

# BPE native vs Viterbi S
for n in (2, 3):
    tot = less = 0
    for c in CORPORA:
        for r in REPS:
            for V in VS[c]:
                tot += 1
                less += grid[c, r, "kn", "bpe_native", n, V]["S"] < grid[c, r, "kn", "bpe_viterbi", n, V]["S"]
    claim(f"BPE native has fewer distinct n-grams than BPE Viterbi, order {n}", "yes", f"{less}/{tot}", less == tot)


def segshare(r):
    s = r["seg_stats"]
    return s["share_diff_from_native"]


sh = [segshare(v) for k, v in grid.items() if k[3] == "unigram_viterbi"]
claim("unigram Viterbi differs from native on 0.1-4% of test tokens", "0.1-4 %", f"{100 * min(sh):.3f}-{100 * max(sh):.3f} %",
      round(100 * min(sh), 1) == 0.1 and round(100 * max(sh)) == 4)
# independent check of the share on one cell
for tok, V in [("unigram", 700), ("bpe", 700)]:
    bsh = [segshare(v) for k, v in grid.items() if k[3] == f"{tok}_viterbi" and k[5] == V]
    P(f"  {tok}_viterbi share differing from native at V={V}: {100 * min(bsh):.3f}-{100 * max(bsh):.3f} %")

# all segmentations
gm, chm, gm_eq, chm_eq = [], [], [], []
for c, b in table:
    gm += [*(S_[c, b, k]["m"] for k in ("gain_bpe", "gain_uni"))]
    chm.append(abs(S_[c, b, "gmgall"]["m"]))
for c in CORPORA:
    for n in (1, 2, 3):
        for V in VS[c]:
            for t in ("bpe_native", "unigram_native"):
                gm_eq.append(np.mean([grid[c, r, "kn", t, n, V]["CE"] - marg[c, r, t, n, V]["CE_all"] for r in REPS]))
            chm_eq.append(abs(eqv(c, n, V, "bpe_native", "unigram_native").mean() - eqv(c, n, V, "bpe_native", "unigram_native", "m").mean()))
claim("all-seg lowers CE by 0.002-0.036 (matched primary cells)", "0.002-0.036", f"{min(gm):.4f}-{max(gm):.4f}",
      abs(min(gm) - .002) <= .0005 and abs(max(gm) - .036) <= .0005)
P(f"  (equal-V all cells orders 1-3: gain {min(gm_eq):.4f}-{max(gm_eq):.4f}; |gap change| {min(chm_eq):.4f}-{max(chm_eq):.4f})")
claim("all-seg changes gap by at most 0.034 (matched primary)", "0.034", f"{max(chm):.4f}", abs(max(chm) - .034) <= .0005)
claim("outcomes md: gap change 0.002 to 0.034", "0.002-0.034", f"{min(chm):.4f}-{max(chm):.4f}",
      abs(min(chm) - .002) <= .0005 and abs(max(chm) - .034) <= .0005)
for c, b, pub in [("wikitext", (2, 20000), .037), ("wikitext", (2, 50000), .029), ("gutenberg", (2, 20000), .023),
                  ("gutenberg", (2, 50000), .013), ("wikitext", (3, 200000), .003)]:
    num(f"canonical-mass difference {NAME[c]} {b}", pub, S_[c, b, "mass"]["m"], 3)
    claim(f"mass difference positive {NAME[c]} {b}", ">0", np.round(res[c][b]["mass"], 4).tolist(), S_[c, b, "mass"]["m"] > 0)
num("canonical CE gap WikiText (2,50k)", .192, S_["wikitext", (2, 50000), "gcanon"]["m"], 3)

# character baseline
for c, pubs in [("wikitext", {4: (80526, 14.17), 5: (257553, 12.33)}), ("gutenberg", {4: (52445, 12.23), 5: (159221, 10.99)})]:
    for n, (ps, pce) in pubs.items():
        rows = [[v for k, v in grid.items() if k[:5] == (c, r, "kn", "char", n)][0] for r in REPS]
        ms = np.mean([x["S"] for x in rows])
        claim(f"char baseline S {NAME[c]} order {n} (mean over reps)", ps, f"{ms:.1f} (r0 {rows[0]['S']})", abs(ms - ps) <= .5)
        num(f"char baseline CE {NAME[c]} order {n}", pce, float(np.mean([x["CE"] for x in rows])), 2)
for c, b in table:
    B = b[1]
    ch = []
    for r in REPS:
        pts = sorted((v["S"], v["CE"]) for k, v in grid.items() if k[:4] == (c, r, "kn", "char"))
        # best (lowest) CE of the character model interpolated at the same budget, linear in ln S
        ch.append(np.interp(math.log(B), [math.log(s) for s, _ in pts], [e for _, e in pts]))
    adv = float(np.mean(ch) - max(S_[c, b, "bpe"]["m"], S_[c, b, "uni"]["m"]))
    claim(f"subword beats char at matched size by much more than the gap {NAME[c]} {b}", "advantage >> |gap|",
          f"advantage {adv:.3f} vs |gap| {abs(S_[c, b, 'gap']['m']):.3f}", adv > 3 * abs(S_[c, b, "gap"]["m"]))

# predictions
for c, rv, rl in [("wikitext", 2.19, 2.47), ("gutenberg", 1.51, 1.53)]:
    d = res[c][(2, 50000)]
    num(f"P1 ratio Viterbi {NAME[c]}", rv, d["vocab"].mean() / d["gap"].mean(), 2)
    num(f"P1 ratio longest {NAME[c]}", rl, d["vocab_longest"].mean() / d["gap"].mean(), 2)
    shares = d["vocab"] / d["gap"]
    claim(f"P1 per-replicate Viterbi share >=0.70 {NAME[c]}", "5 of 5", f"{(shares >= .7).sum()} of 5 {np.round(shares, 2).tolist()}", (shares >= .7).sum() == 5)
    holds = d["vocab"].mean() / d["gap"].mean() >= .7 and d["vocab_longest"].mean() / d["gap"].mean() >= .7 and (shares >= .7).sum() >= 4 and abs(d["gap"].mean()) > .02
    claim(f"P1 outcome {NAME[c]}", "holds", "holds" if holds else "fails", holds)
for c, pub in [("wikitext", True), ("gutenberg", False)]:
    bs = [b for b in PRIMARY if res[c][b] is not None]
    pos = all(S_[c, b, "mass"]["m"] > 0 for b in bs)
    rng2 = all(.02 <= S_[c, b, "mass"]["m"] <= .04 for b in bs if b[0] == 2)
    lead = all(S_[c, b, "gcanon"]["m"] > S_[c, b, "gap"]["m"] for b in bs if S_[c, b, "gap"]["m"] > 0)
    claim(f"P2 outcome {NAME[c]}", "holds" if pub else "fails", f"positive={pos} order2 in range={rng2} canonical widens={lead}", (pos and rng2 and lead) == pub)
for c in CORPORA:
    bs = [b for b in PRIMARY if res[c][b] is not None]
    k = sum(equiv(S_[c, b, "gall"]) for b in bs)
    claim(f"rival: all-seg gap 90% CI inside margin, matched cells {NAME[c]}", f"0 of {3 if c == 'wikitext' else 2}", f"{k} of {len(bs)}", k == 0 and len(bs) == (3 if c == "wikitext" else 2))
    k = sum(equiv(summ(eqv(c, n, V, "bpe_native", "unigram_native", "m"))) for n in (2, 3) for V in VS[c])
    pub = 2 if c == "wikitext" else 3
    claim(f"rival: equal-V all-seg cells inside margin {NAME[c]}", f"{pub} of {2 * len(VS[c])}", f"{k} of {2 * len(VS[c])}", k == pub)
larger = {f"{c} {b}": abs(S_[c, b, "seg"]["m"]) > abs(S_[c, b, "vocab"]["m"]) for c, b in table if b != (2, 50000)}
claim("seg term larger than vocab term at other primary budgets", "all", larger, all(larger.values()))

# checks
chk = []
for f in sorted(RES.glob("checks_*.json")):
    chk += json.load(open(f))
meta = json.load(open(ROOT / "method_out.json"))["metadata"]["checks"]
for nm, lst in [("checks_*.json", chk), ("method_out.json metadata", meta)]:
    bad = sorted({x["name"] for x in lst if x.get("pass") is False})
    claim(f"all checks pass except primary_not_reached ({nm}, {len(lst)} entries)", ["primary_not_reached"], bad, bad == ["primary_not_reached"])
kn = [v for k, v in grid.items() if k[2] == "kn"]
ob = sum(bool(v["on_bound"]) for v in kn)
claim("KN fits with a discount on a bound", "812 of 1600", f"{ob} of {len(kn)}", ob == 812 and len(kn) == 1600)
for x in chk:
    if any(s in x["name"] for s in ("sens", "sampl", "kn_minus_wb", "pair", "canonical_mass", "gradient")) or "sampler" in str(x.get("value")) or "canonical mass" in str(x.get("value")):
        P(f"    check entry (for prose numbers: 1.6 s.e., 3.01, 0.0004, 0.0006, pair test): {x['name']} = {str(x.get('value'))[:200]} limit {x.get('limit')}")

# PCHIP
dm, dr = {}, {}
for c, b in table:
    alt = contrasts(c, *b, method="pchip")
    for k in ("gap", "vocab", "seg", "gmgall", "gall", "vocab_longest", "seg_longest"):
        dm[c, b, k] = abs(alt[k].mean() - res[c][b][k].mean())
        dr[c, b, k] = float(np.max(np.abs(alt[k] - res[c][b][k])))
    for k in ("gap", "vocab", "seg"):
        if verdict(summ(alt[k])) != verdict(S_[c, b, k]):
            P(f"    PCHIP changes 95%-CI verdict {c} {b} {k}: {verdict(S_[c, b, k])} -> {verdict(summ(alt[k]))}")
prim = max(v for k, v in dm.items() if k[2] in ("vocab", "seg", "gmgall"))
claim("PCHIP max change in primary contrasts (5-rep means)", "0.014", f"{prim:.4f}", abs(prim - .014) <= .0005)
P(f"  (PCHIP max over gap/vocab/seg/gmgall/gall/longest-match terms, means {max(dm.values()):.4f} at {max(dm, key=dm.get)}; per replicate max {max(dr.values()):.4f} at {max(dr, key=dr.get)})")
claim("PCHIP change within limit 0.02", "<=0.02", f"{max(dm.values()):.4f}", max(dm.values()) <= .02)
pt = json.load(open(RES / "pair_test.json"))
pf = {v: (x["a_failures"], x["b_disagreements"]) for v, x in pt["sizes"].items()}
claim("pair test failures/disagreements at V=400 and 2000", "0, 0", pf, all(v == (0, 0) for v in pf.values()) and set(pf) == {"400", "2000"})
num("exact vs sampled canonical mass, max standard errors", 1.6, max(x["abs_diff_over_se"] for x in pt["exact_vs_sampled"].values()), 1)
ps = json.load(open(RES / "raw" / "pall_sensitivity.json"))
P(f"    pall_sensitivity.json: {ps}")
if "max_abs_change_G" in json.dumps(ps):
    def find(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "max_abs_change_G":
                    yield v
                yield from find(v)
        elif isinstance(o, list):
            for v in o:
                yield from find(v)
    num("marginal-score discount sensitivity (limit 0.005)", 0.0004, max(find(ps)), 4)
kw = max(grid[k[0], k[1], "kn", k[3], k[4], k[5]]["CE_dev"] - v["CE_dev"] for k, v in grid.items() if k[2] == "wb")
num("max dev CE(KN) - CE(WB)", 0.0006, kw, 4)
for c in CORPORA:
    for sp_ in ("train", "dev", "test"):
        tot = [sum(n_ for s, n_ in zip(counts[c, r]["split"], counts[c, r]["count"]) if s == sp_) for r in REPS]
        pub = {"train": 5.0e6, "dev": 0.5e6, "test": 1.0e6}[sp_]
        claim(f"{c} {sp_} words per replicate", f"about {pub:.0f}", tot, all(abs(t / pub - 1) < .02 for t in tot))
P(f"claims OK={N_OK[0]} MISMATCH={N_OK[1]}")

# ---------------------------------------------------------------- 3. placebo and bootstrap
P("\n=== 3. Placebo (random per-document BPE/unigram swap, 2000 permutations) ===")


def rep_ce(x, W):
    return np.array([xr.sum() / wr.sum() for xr, wr in zip(x, W)])


def minus(a, b):
    return [x - y for x, y in zip(a, b)]


def docs(c, cond, b, q="CE"):
    """Per replicate: interpolated per-document losses and words."""
    L, W = [], []
    for r in REPS:
        a, bb, w = bracket(c, r, cond, *b)
        ga, gb = a, bb
        if q == "CE_all":
            ga, gb = marg[c, r, cond, b[0], a["V_req"]], marg[c, r, cond, b[0], bb["V_req"]]
        assert ga["doc_ids"] == a["doc_ids"] == gb["doc_ids"]
        L.append((1 - w) * ga["loss"] + w * gb["loss"])
        W.append(a["words"])
    return L, W   # lists: the number of test documents differs by replicate


NP = 2000
for c in CORPORA:
    bs = [b for b in PRIMARY if res[c][b] is not None]
    D = {}
    for b in bs:
        bn, W = docs(c, "bpe_native", b)
        un, _ = docs(c, "unigram_native", b)
        bv, _ = docs(c, "bpe_viterbi", b)
        uv, _ = docs(c, "unigram_viterbi", b)
        ba, _ = docs(c, "bpe_native", b, "CE_all")
        ua, _ = docs(c, "unigram_native", b, "CE_all")
        gp, vc = minus(bn, un), minus(bv, uv)
        D[b] = dict(W=W, gap=gp, vocab=vc, seg=minus(gp, vc), gmgall=minus(gp, minus(ba, ua)), gall=minus(ba, ua))
        assert np.allclose(rep_ce(gp, W), res[c][b]["gap"])
    ndocs = [len(w) for w in D[bs[0]]["W"]]
    P(f"  {c}: test documents per replicate {ndocs}")
    # one swap per document per permutation, shared by all budgets and by the native and Viterbi pairs
    flips = [rng.choice([-1.0, 1.0], size=(NP, m)) for m in ndocs]
    vals = {(b, k): np.stack([flips[r] @ D[b][k][r] / D[b]["W"][r].sum() for r in REPS], axis=1)
            for b in bs for k in ("gap", "vocab", "seg")}
    hits, eqs = Counter(), Counter()
    any_holm = 0
    for it in range(NP):
        ss = {key: summ(v[it]) for key, v in vals.items()}
        adj = holm({key: s["p"] for key, s in ss.items() if key[1] != "gap"})
        fired = False
        for (b, k), s in ss.items():
            v = verdict(s, adj.get((b, k)))
            hits[b, k] += v in ("pos", "neg")
            eqs[b, k] += v == "equivalent"
            fired |= k != "gap" and v in ("pos", "neg")
        any_holm += fired
    for b in bs:
        for k in ("gap", "vocab", "seg"):
            raw_t = np.mean([(lambda s: s["lo"] > 0 or s["hi"] < 0)(summ(x)) for x in vals[b, k]])
            P(f"  {c} {b} {k}: direction declared {100 * hits[b, k] / NP:.2f}%  equivalent {100 * eqs[b, k] / NP:.1f}%  "
              f"(95% CI excludes 0, ignoring the equivalence rule: {100 * raw_t:.2f}%)")
    P(f"  {c}: Holm family (vocab+seg, size 9) declares any direction in {100 * any_holm / NP:.2f}% of permutations")
    P(f"  -- paired document bootstrap (10000 resamples of test docs within replicate, mean over 5 replicates), {c}")
    idx = [rng.integers(0, m, size=(10000, m)) for m in ndocs]
    for b in bs:
        d = D[b]
        den = [d["W"][r][idx[r]].sum(1) for r in REPS]
        for k in ("gap", "vocab", "seg", "gmgall", "gall"):
            for tag in ("true", "placebo draw 1"):
                if tag != "true" and k not in ("gap", "vocab", "seg"):
                    continue
                x = d[k] if tag == "true" else [xr * flips[r][0] for r, xr in enumerate(d[k])]
                boot = np.mean([x[r][idx[r]].sum(1) / den[r] for r in REPS], axis=0)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                pt = rep_ce(x, d["W"]).mean()
                extra = ""
                if tag == "true":
                    s = S_[c, b, k]
                    if (lo > 0 or hi < 0) and not (s["lo"] > 0 or s["hi"] < 0):
                        extra = "  <-- bootstrap excludes 0, replicate t interval does not"
                elif lo > 0 or hi < 0:
                    extra = "  <-- placebo bootstrap excludes 0"
                P(f"    {b} {k} {tag}: {pt:+.4f} boot95 [{lo:+.4f},{hi:+.4f}]{extra}")

# ---------------------------------------------------------------- 4. evidence against headlines
P("\n=== 4. Secondary analyses vs headline ===")
for c, b in list(table) + [("wikitext", EXPL), ("gutenberg", EXPL)]:
    d = res[c][b]
    for base, alt in [("vocab", "vocab_longest"), ("seg", "seg_longest")]:
        v1, v2 = verdict(S_[c, b, base]), verdict(summ(d[alt]))
        s = summ(d[alt])
        P(f"  {c} {b} {base}: Viterbi {S_[c, b, base]['m']:+.4f} ({V_[c, b, base]}; 95%-rule {v1}) vs longest {s['m']:+.4f} "
          f"[{s['lo']:+.4f},{s['hi']:+.4f}] ({v2}){'  <-- DIFFERS' if v2 != V_[c, b, base] else ''}")
    signs = {k: f"{int((d[k] > 0).sum())}+/{int((d[k] < 0).sum())}-" for k in ("gap", "vocab", "seg", "gall")}
    P(f"    replicate signs {signs}; gap all-seg {S_[c, b, 'gall']['m']:+.4f} ({V_[c, b, 'gall']}); canonical gap {S_[c, b, 'gcanon']['m']:+.4f}; "
      f"G-Gall {S_[c, b, 'gmgall']['m']:+.4f} ({V_[c, b, 'gmgall']}); gap verdict {V_[c, b, 'gap']}")
for c in CORPORA:
    for n in (1, 2, 3):
        P(f"  equal-V gap {c} n={n}: " + str({V: (round(float(eqv(c, n, V, 'bpe_native', 'unigram_native').mean()), 3),
                                               verdict(summ(eqv(c, n, V, 'bpe_native', 'unigram_native')))) for V in VS[c]}))
