"""Contrasts, tables, per-word files and full_method_out.json (plan sections 9, 10).

Usage: analyze.py --config configs/full.json [--finalize-checks]
--finalize-checks re-reads <out_dir>/audit.json and updates checks.json and full_method_out.json only.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse
import hashlib
import itertools
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece as spm
from scipy import stats

from interp import interpolate

ROOT = Path(__file__).resolve().parent
START_EPOCH = 1798074232
SMOOTHERS = ('KN', 'WB')
CORPUS_IDX = {'wikitext': 0, 'gutenberg': 1}
DATASET_NAMES = {'wikitext': 'Salesforce/wikitext (wikitext-103-raw-v1, reserved articles)',
                 'gutenberg': 'sedthh/gutenberg_english (reserved and new books)'}
EXTRA_KEYS = ('ce_seen', 'ce_unseen', 'ce_unseen_type', 'pearson_seen', 'spearman_seen',
              'pearson_unseen', 'spearman_unseen', 'lone_share_token', 'lone_share_type',
              'single_piece_share_token', 'pieces_per_word_token')
N_BOOT = 1000


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(jsonable(obj), indent=1, allow_nan=False))
    os.replace(tmp, path)


def method_out_path(out_dir: Path) -> Path:
    return (ROOT if out_dir == ROOT / 'results' else out_dir) / 'full_method_out.json'


# ---------------------------------------------------------------- loading
class Run:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = ROOT / cfg['out_dir']
        self.rows_dir = ROOT / cfg['rows_dir']
        self.units_dir = ROOT / cfg['units_dir']
        self.data_dir = ROOT / cfg['data_dir']
        # snapshot, so that all tables see the same set even while units are being rebuilt (npz writes are atomic)
        self.have_npz = {p.stem for p in self.units_dir.glob('*.npz')}
        self.corpora = cfg['corpora']
        self.cells = [(int(o), int(b)) for o, b in cfg['cells']]
        self.encodings = cfg['encodings']
        self.tokenizers = cfg['tokenizers']
        self.mid = {c: read_json(self.out / f'midpoint_{c}.json') for c in self.corpora}
        rows = []
        for path in sorted(self.rows_dir.glob('*.jsonl')):
            uid = path.stem
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    r['uid'] = uid
                    r['mtime'] = path.stat().st_mtime
                    rows.append(r)
        self.rows = [r for r in rows if r['corpus'] in self.corpora and r['rep'] in cfg['reps'][r['corpus']]]
        if not self.rows:
            raise SystemExit(f'no rows found in {self.rows_dir}')
        self.idx = {(r['corpus'], r['rep'], r['encoding'], r['condition'], r['V'], r['order'], r['smoother']): r
                    for r in self.rows}
        self.reps = {c: sorted({r['rep'] for r in self.rows if r['corpus'] == c}) for c in self.corpora}
        self.conds = [(e, t) for e in self.encodings for t in self.tokenizers]
        if 'optional' in self.encodings and 'unigram' in self.tokenizers:
            self.conds += [('optional', 'unigram_nolone'), ('optional', 'unigram_longest')]
        self.complete = {c: [r for r in self.reps[c] if not self.missing(c, r)] for c in self.corpora}

    def grid(self, corpus, condition):
        mid = self.mid[corpus] or {}
        if condition in ('unigram_nolone', 'unigram_longest'):
            g = self.cfg['fixed_sizes'] + mid.get('added_V', []) + mid.get('extra_fixed_V', [])
        else:
            g = self.cfg['grid'] + mid.get('added_V', [])
        return sorted(set(g))

    def missing(self, corpus, rep):
        miss = []
        for enc, cond in self.conds:
            for V in self.grid(corpus, cond):
                for n, s in itertools.product((1, 2, 3), SMOOTHERS):
                    if (corpus, rep, enc, cond, V, n, s) not in self.idx:
                        miss.append((enc, cond, V, n, s))
        have_char = {(r['encoding'], r['order'], r['smoother']) for r in self.rows
                     if r['corpus'] == corpus and r['rep'] == rep and r['condition'] == 'char'}
        for enc, n, s in itertools.product(('char27', 'char52'), range(1, self.cfg['char_orders'] + 1), SMOOTHERS):
            if (enc, n, s) not in have_char:
                miss.append((enc, 'char', None, n, s))
        return miss

    def cell(self, corpus, rep, enc, cond, order, B, smoother):
        """Interpolated record at one fixed cell, or None if unattainable / not run."""
        grid = self.grid(corpus, cond)
        rows = {V: self.idx.get((corpus, rep, enc, cond, V, order, smoother)) for V in grid}
        rows = {V: r for V, r in rows.items() if r is not None}
        res = interpolate({V: (r['S'], r['ce_dev'], r['ce_test']) for V, r in rows.items()}, B, grid)
        if res is None:
            return None
        lo, hi, a = rows[res['V_lo']], rows[res['V_hi']], res['a']
        for k in EXTRA_KEYS:
            x, y = lo.get(k), hi.get(k)
            res[k] = None if x is None or y is None else (1 - a) * x + a * y
        res['uid_lo'], res['uid_hi'] = lo['uid'], hi['uid']
        x, y = lo.get('flags', {}).get('ban_none_share'), hi.get('flags', {}).get('ban_none_share')
        res['ban_none_share'] = None if x is None or y is None else (1 - a) * x + a * y
        return res

    def npz(self, uid):
        return np.load(self.units_dir / f'{uid}.npz')

    def counts(self, corpus, rep, split):
        return pd.read_parquet(self.data_dir / corpus / f'rep{rep}' / f'{split}_counts.parquet')


# ---------------------------------------------------------------- statistics
def summarise(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    out = dict(n_reps=n, mean=float(v.mean()) if n else np.nan, sd=np.nan, lo95=np.nan, hi95=np.nan,
               lo90=np.nan, hi90=np.nan, p=np.nan, n_majority_sign=int(max((v > 0).sum(), (v < 0).sum())) if n else 0)
    if n >= 2:
        sd = float(v.std(ddof=1))
        se = sd / math.sqrt(n)
        out['sd'] = sd
        for lev in (95, 90):
            h = float(stats.t.ppf(0.5 + lev / 200, n - 1)) * se
            out[f'lo{lev}'], out[f'hi{lev}'] = out['mean'] - h, out['mean'] + h
        if sd > 0:
            out['p'] = float(2 * stats.t.sf(abs(out['mean'] / se), n - 1))
        else:
            out['p'] = 0.0 if out['mean'] != 0 else 1.0
    return out


def g_verdict(s):
    if s['n_reps'] < 3:
        return 'incomplete'
    if s['lo90'] > -0.02 and s['hi90'] < 0.02:
        return 'equivalent'
    if s['lo95'] > 0:
        return 'unigram better'
    if s['hi95'] < 0:
        return 'BPE better'
    return 'undecided'


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


# name -> list of (sign, encoding, condition) terms of a linear contrast of cross-entropies
def linear_contrasts(encodings):
    b = lambda e: (1, e, 'bpe')
    u = lambda e, s=-1: (s, e, 'unigram')
    o_b, o_u = (-1, 'optional', 'bpe'), (1, 'optional', 'unigram')
    nl = (-1, 'optional', 'unigram_nolone')
    lg = (1, 'optional', 'unigram_longest')
    c = {f'G_{e}': [b(e), u(e)] for e in encodings}
    c['G_nolone'] = [b('optional'), nl]
    c['G_longest'] = [b('optional'), (-1, 'optional', 'unigram_longest')]
    for e in encodings:
        if e == 'optional':
            continue
        c[f'dG_{e}'] = [b(e), u(e), o_b, o_u]
        c[f'dG_{e}_bpe_part'] = [b(e), o_b]
        c[f'dG_{e}_unigram_part'] = [(1, e, 'unigram'), (-1, 'optional', 'unigram')]
    c['dG_nolone'] = [nl, o_u]
    c['dG_nolone_unigram_part'] = [(1, 'optional', 'unigram_nolone'), (-1, 'optional', 'unigram')]
    c['longest_minus_unigram'] = [lg, (-1, 'optional', 'unigram')]
    c['longest_minus_bpe'] = [lg, (-1, 'optional', 'bpe')]
    c['unigram_minus_nolone'] = [o_u, nl]
    c['unigram_minus_longest'] = [o_u, (-1, 'optional', 'unigram_longest')]
    c['P5_ban_minus_half_longest'] = [(0.5, 'optional', 'unigram'), nl, (0.5, 'optional', 'unigram_longest')]
    return c


P4_NAME = 'P4_absdiff'
P4_TERMS = ('G_nolone', 'G_fused', 'G_optional')


class Boot:
    """Paired document bootstrap: the same multinomial draws for all conditions of a replicate."""

    def __init__(self, run):
        self.run = run
        self.draws, self.loss, self.cache = {}, {}, {}

    def setup(self, corpus, rep):
        if (corpus, rep) not in self.draws:
            docs = pd.read_parquet(self.run.data_dir / corpus / f'rep{rep}' / 'test_docs.parquet')
            words = docs.groupby('doc_id', sort=True)['count'].sum().to_numpy(dtype=np.float64)
            rng = np.random.default_rng([0, CORPUS_IDX[corpus], rep])
            M = rng.multinomial(len(words), np.full(len(words), 1 / len(words)), size=N_BOOT).astype(np.float64)
            self.draws[(corpus, rep)] = (M, M @ words)
        return self.draws[(corpus, rep)]

    def doc_loss(self, uid, cond, smoother, order):
        key = (uid, cond, smoother)
        if key not in self.loss:
            with self.run.npz(uid) as z:
                self.loss[key] = z[f'{cond}__doc_{smoother.lower()}']
        return self.loss[key][order - 1]

    def ce(self, corpus, rep, rec, cond, order, smoother):
        """Bootstrap vector, or None if a bracketing unit has no per-unit arrays."""
        if not {rec['uid_lo'], rec['uid_hi']} <= self.run.have_npz:
            return None
        M, total = self.setup(corpus, rep)
        loss = ((1 - rec['a']) * self.doc_loss(rec['uid_lo'], cond, smoother, order)
                + rec['a'] * self.doc_loss(rec['uid_hi'], cond, smoother, order))
        return (M @ loss) / total


# ---------------------------------------------------------------- main tables
def cell_records(run):
    recs, rows = {}, []
    for corpus in run.corpora:
        for rep in run.reps[corpus]:
            for (order, B), s, (enc, cond) in itertools.product(run.cells, SMOOTHERS, run.conds):
                r = run.cell(corpus, rep, enc, cond, order, B, s)
                recs[(corpus, rep, order, B, s, enc, cond)] = r
                row = dict(corpus=corpus, rep=rep, order=order, B=B, smoother=s, encoding=enc, condition=cond,
                           attainable=r is not None, complete_rep=rep in run.complete[corpus])
                if r is not None:
                    row.update({k: r[k] for k in ('V_lo', 'V_hi', 'a', 'S_lo', 'S_hi', 'ce_dev', 'ce_test', 'ban_none_share', *EXTRA_KEYS)})
                    row['n_other_pairs'] = len(r['others'])
                rows.append(row)
    return recs, pd.DataFrame(rows)


def contrasts_table(run, recs):
    boot = Boot(run)
    lin = linear_contrasts(run.encodings)
    out, boots = [], {}
    for corpus, (order, B), s in itertools.product(run.corpora, run.cells, SMOOTHERS):
        per = {}  # name -> {rep: (value, bootstrap vector)}
        for rep in run.reps[corpus]:
            ce = {}
            for enc, cond in run.conds:
                r = recs[(corpus, rep, order, B, s, enc, cond)]
                if r is not None:
                    ce[(enc, cond)] = (r['ce_test'], boot.ce(corpus, rep, r, cond, order, s))
            for name, terms in lin.items():
                if all((e, c) in ce for _, e, c in terms):
                    have = all(ce[(e, c)][1] is not None for _, e, c in terms)
                    per.setdefault(name, {})[rep] = (sum(k * ce[(e, c)][0] for k, e, c in terms),
                                                     sum(k * ce[(e, c)][1] for k, e, c in terms) if have else None)
            if all(rep in per.get(n, {}) for n in P4_TERMS):
                p4 = lambda i: (abs(per['G_nolone'][rep][i] - per['G_fused'][rep][i])
                                - abs(per['G_optional'][rep][i] - per['G_fused'][rep][i]))
                have = all(per[n][rep][1] is not None for n in P4_TERMS)
                per.setdefault(P4_NAME, {})[rep] = (p4(0), p4(1) if have else None)
        for name in [*lin, P4_NAME]:
            d = per.get(name, {})
            vals = [d[r][0] for r in sorted(d)]
            row = dict(corpus=corpus, order=order, B=B, smoother=s, contrast=name, **summarise(vals))
            row['reps_used'] = ' '.join(str(r) for r in sorted(d))
            row['per_rep'] = json.dumps({str(r): float(d[r][0]) for r in sorted(d)})
            row['boot_lo'] = row['boot_hi'] = np.nan
            row['boot_n_reps'] = sum(v[1] is not None for v in d.values())
            if d and row['boot_n_reps'] == len(d):
                b = np.mean([d[r][1] for r in sorted(d)], axis=0)
                row['boot_lo'], row['boot_hi'] = (float(x) for x in np.percentile(b, [2.5, 97.5]))
                boots[(corpus, order, B, s, name)] = b
            out.append(row)
    df = pd.DataFrame(out)
    add_verdicts(run, df)
    return df, boots


def add_verdicts(run, df):
    df['p_holm'], df['verdict'], df['corpus_verdict'] = np.nan, '', ''
    df['survives_holm'] = pd.Series([None] * len(df), dtype=object)
    fam = df.contrast.isin(['dG_separate', 'dG_fused']) & (df.n_reps >= 2)
    for _, g in df[fam].groupby(['corpus', 'smoother']):
        df.loc[g.index, 'p_holm'] = holm(g.p.to_numpy())
        df.loc[g.index, 'survives_holm'] = [bool(p < 0.05) for p in df.loc[g.index, 'p_holm']]
    for i, r in df.iterrows():
        if r.contrast.startswith('G_'):
            df.at[i, 'verdict'] = g_verdict(r)
    both = {'wikitext', 'gutenberg'} <= set(run.corpora)
    for _, g in df[df.contrast.isin([c for c in ('dG_separate', 'dG_fused', 'dG_nolone')])].groupby(
            ['order', 'B', 'smoother', 'contrast']):
        ok = g.n_reps >= 3
        changes = ok & (g['mean'].abs() > 0.1) & ((g.lo95 > 0) | (g.hi95 < 0))
        matches = ok & (g.lo90 > -0.1) & (g.hi90 < 0.1)
        for i in g.index:
            df.at[i, 'corpus_verdict'] = ('changes the gap' if changes[i] else
                                          'matches optional' if matches[i] else 'undecided')
        joint = ('changes the gap' if both and len(g) == 2 and changes.all() else
                 'matches optional' if both and len(g) == 2 and matches.all() else 'undecided')
        if joint == 'changes the gap' and len(set(np.sign(g['mean']))) > 1:
            joint = 'changes the gap (opposite signs across corpora)'
        df.loc[g.index, 'verdict'] = joint


def interpolation_error(run):
    """Interpolation error (bits per word) per corpus: residual after the midpoint round, else first round."""
    resid = read_json(run.out / 'residual_interpolation.json') or {}
    out = {}
    for c in run.corpora:
        v = resid.get(c, {}).get('max_abs_d_dev_overall')
        out[c] = v if v is not None else (read_json(run.out / f'midpoint_{c}.json') or {}).get('max_abs_d_dev')
    return out


def apply_interp_rule(df, errors):
    """A gap smaller than an interpolation error above 0.01 bits is reported as undecided."""
    df['interp_err'] = pd.to_numeric(df.corpus.map(errors))
    df['verdict_before_interp_rule'] = pd.Series([None] * len(df), index=df.index, dtype=object)
    hit = (df.contrast.str.startswith('G_') & (df.interp_err > 0.01) & (df['mean'].abs() < df.interp_err)
           & df.verdict.isin(['unigram better', 'BPE better', 'equivalent']))
    df.loc[hit, 'verdict_before_interp_rule'] = df.loc[hit, 'verdict']
    df.loc[hit, 'verdict'] = 'undecided'


def reversals(con, encodings):
    out = []
    g = con[con.contrast.isin([f'G_{e}' for e in encodings])]
    for (corpus, order, B, s), grp in g.groupby(['corpus', 'order', 'B', 'smoother']):
        better = dict(zip(grp.contrast.str[2:], grp.verdict))
        for x, y in itertools.combinations(sorted(better), 2):
            if {better[x], better[y]} == {'unigram better', 'BPE better'}:
                out.append(dict(corpus=corpus, order=int(order), B=int(B), smoother=s,
                                encodings=[x, y], verdicts=[better[x], better[y]]))
    return out


def smoother_disagreements(con):
    out = []
    for col in ('verdict', 'corpus_verdict'):
        wide = con[con[col] != ''].pivot_table(index=['corpus', 'order', 'B', 'contrast'], columns='smoother',
                                                values=col, aggfunc='first')
        if {'KN', 'WB'} <= set(wide.columns):
            for key, r in wide[wide.KN != wide.WB].iterrows():
                out.append(dict(corpus=key[0], order=int(key[1]), B=int(key[2]), contrast=key[3], kind=col,
                                KN=r.KN, WB=r.WB))
    return out


def with_means(df, keys, cols):
    """Append rows rep='mean' (mean over replicates, t interval of the first column of `cols`)."""
    means = []
    for key, g in df.groupby(keys, sort=False, dropna=False):
        s = summarise(g[cols[0]].dropna())
        row = dict(zip(keys, key), rep='mean', n_reps=s['n_reps'], lo95=s['lo95'], hi95=s['hi95'])
        row.update({c: pd.to_numeric(g[c]).mean() for c in cols})
        means.append(row)
    return pd.concat([df, pd.DataFrame(means)], ignore_index=True)


def best_within(run):
    rows = []
    for corpus in run.corpora:
        for rep in run.complete[corpus]:
            for B, s, (label, orders) in itertools.product(run.cfg['budgets'], SMOOTHERS,
                                                           (('123', (1, 2, 3)), ('23', (2, 3)))):
                best = {}
                for enc, cond in run.conds:
                    cand = [run.idx[(corpus, rep, enc, cond, V, n, s)] for V in run.grid(corpus, cond) for n in orders]
                    cand = [r for r in cand if r['S'] <= B]
                    if cand:
                        best[(enc, cond)] = min(cand, key=lambda r: (r['ce_dev'], r['S']))
                for (enc, cond), r in best.items():
                    bpe = best.get((enc, 'bpe'))
                    G = bpe['ce_test'] - r['ce_test'] if bpe is not None and cond != 'bpe' else np.nan
                    rows.append(dict(corpus=corpus, rep=rep, B=B, orders=label, smoother=s, encoding=enc,
                                     condition=cond, V=r['V'], order=r['order'], S=r['S'], ce_dev=r['ce_dev'],
                                     ce_test=r['ce_test'], G=G))
    if not rows:
        return pd.DataFrame()
    return with_means(pd.DataFrame(rows), ['corpus', 'B', 'orders', 'smoother', 'encoding', 'condition'],
                      ['G', 'ce_test', 'ce_dev'])


def equal_vocab(run):
    rows = []
    for corpus in run.corpora:
        for enc, cond in run.conds:
            if cond == 'bpe' or not run.complete[corpus]:
                continue
            for V, n, s in itertools.product(run.grid(corpus, cond), (1, 2, 3), SMOOTHERS):
                if V not in run.grid(corpus, 'bpe'):
                    continue
                vals = [run.idx[(corpus, r, enc, 'bpe', V, n, s)]['ce_test']
                        - run.idx[(corpus, r, enc, cond, V, n, s)]['ce_test'] for r in run.complete[corpus]]
                rows.append(dict(corpus=corpus, encoding=enc, condition=cond, V=V, order=n, smoother=s,
                                 **summarise(vals)))
    return pd.DataFrame(rows)


def unseen_table(run, recs):
    rows = []
    for (corpus, rep, order, B, s, enc, cond), r in recs.items():
        bpe = recs.get((corpus, rep, order, B, s, enc, 'bpe'))
        if r is None or bpe is None or r['ce_unseen'] is None:
            continue
        rows.append(dict(corpus=corpus, rep=rep, order=order, B=B, smoother=s, encoding=enc, condition=cond,
                         ce_unseen=r['ce_unseen'], ce_unseen_type=r['ce_unseen_type'],
                         G_unseen=bpe['ce_unseen'] - r['ce_unseen'] if cond != 'bpe' else np.nan,
                         G_unseen_type=bpe['ce_unseen_type'] - r['ce_unseen_type'] if cond != 'bpe' else np.nan))
    if not rows:
        return pd.DataFrame()
    return with_means(pd.DataFrame(rows), ['corpus', 'order', 'B', 'smoother', 'encoding', 'condition'],
                      ['G_unseen', 'G_unseen_type', 'ce_unseen', 'ce_unseen_type'])


def correlations_table(run, recs):
    cols = ['ce_test', 'pearson_seen', 'spearman_seen', 'pearson_unseen', 'spearman_unseen']
    rows = [dict(corpus=k[0], rep=k[1], order=k[2], B=k[3], smoother=k[4], encoding=k[5], condition=k[6],
                 **{c: r[c] for c in cols}) for k, r in recs.items() if r is not None]
    keys = ['corpus', 'order', 'B', 'smoother', 'encoding', 'condition']
    df = with_means(pd.DataFrame(rows), keys, cols)
    means = df[df.rep == 'mean']
    idx = {tuple(r[k] for k in keys): r for _, r in means.iterrows()}
    differ = []
    for key, r in idx.items():
        if key[5] == 'bpe':
            continue
        b = idx.get((*key[:5], 'bpe'))
        if b is None:
            continue
        ce_fav = key[5] if r.ce_test < b.ce_test else 'bpe'
        for c in cols[1:]:
            if pd.notna(r[c]) and pd.notna(b[c]):
                fav = key[5] if r[c] > b[c] else 'bpe'
                if fav != ce_fav:
                    differ.append(dict(zip(keys, jsonable(list(key))), measure=c, ce_favours=ce_fav,
                                       correlation_favours=fav))
    return df, differ


# ---------------------------------------------------------------- per-word files, accounting
FREQ_BANDS = (('1', 1, 1), ('2-9', 2, 9), ('10-99', 10, 99), ('100-999', 100, 999), ('>=1000', 1000, np.inf))


def per_word_and_accounting(run, recs):
    (run.out / 'per_word').mkdir(parents=True, exist_ok=True)
    brackets, acc, freq = [], [], []
    for corpus in run.corpora:
        for rep in run.reps[corpus]:
            keys = [k for k, r in recs.items() if k[:2] == (corpus, rep) and k[4] == 'KN' and r is not None]
            if not keys:
                continue
            missing = {recs[k][u] for k in keys for u in ('uid_lo', 'uid_hi')} - run.have_npz
            if missing:
                print(f'per-word and accounting output skipped for {corpus} rep {rep}: {len(missing)} npz missing, '
                      f'e.g. {sorted(missing)[:3]}')
                (run.out / 'per_word' / f'{corpus}_r{rep}.parquet').unlink(missing_ok=True)
                continue
            test = run.counts(corpus, rep, 'test')
            train_words = set(run.counts(corpus, rep, 'train').word)
            counts = test['count'].to_numpy(dtype=np.float64)
            cols, lone = {}, {}

            def column(uid, enc, cond, V, order):
                name = f'{enc}|{cond}|{V}|{order}'
                if name not in cols:
                    with run.npz(uid) as z:
                        cols[name] = z[f'{cond}__lp_kn'][order - 1].copy()
                        lone[name] = z[f'{cond}__lone'].astype(bool)
                return name

            names = {}
            for k in keys:
                _, _, order, B, _, enc, cond = k
                r = recs[k]
                lo = column(r['uid_lo'], enc, cond, r['V_lo'], order)
                hi = column(r['uid_hi'], enc, cond, r['V_hi'], order)
                names[(order, B, enc, cond)] = (lo, hi, r['a'])
                brackets.append(dict(corpus=corpus, rep=rep, order=order, B=B, encoding=enc, condition=cond,
                                     col_lo=lo, col_hi=hi, a=r['a']))
            frame = pd.DataFrame({'word': test.word, 'test_count': test['count'],
                                  'seen': test.word.isin(train_words), **cols})
            frame.to_parquet(run.out / 'per_word' / f'{corpus}_r{rep}.parquet', compression='zstd', index=False)

            for order, B in run.cells:
                b = names.get((order, B, 'optional', 'bpe'))
                u = names.get((order, B, 'optional', 'unigram'))
                if b is None or u is None:
                    continue
                lp = lambda n: (1 - n[2]) * cols[n[0]].astype(np.float64) + n[2] * cols[n[1]].astype(np.float64)
                part = counts * (lp(u) - lp(b)) / counts.sum()
                fb = lone[b[1] if b[2] > 0.5 else b[0]]
                fu = lone[u[1] if u[2] > 0.5 else u[0]]
                row = dict(corpus=corpus, rep=rep, order=order, B=B, smoother='KN')
                for label, mask in (('only_unigram', fu & ~fb), ('only_bpe', fb & ~fu), ('both', fu & fb),
                                    ('neither', ~fu & ~fb)):
                    row[f'G_{label}'] = float(part[mask].sum())
                    row[f'token_share_{label}'] = float(counts[mask].sum() / counts.sum())
                row['G_parts_sum'] = sum(row[f'G_{x}'] for x in ('only_unigram', 'only_bpe', 'both', 'neither'))
                row['G_cell'] = (recs[(corpus, rep, order, B, 'KN', 'optional', 'bpe')]['ce_test']
                                 - recs[(corpus, rep, order, B, 'KN', 'optional', 'unigram')]['ce_test'])
                row['abs_error'] = abs(row['G_parts_sum'] - row['G_cell'])
                acc.append(row)

            # exploratory (not pre-registered): G split by test-word frequency band
            for (order, B), enc in itertools.product(run.cells, run.encodings):
                b = names.get((order, B, enc, 'bpe'))
                u = names.get((order, B, enc, 'unigram'))
                if b is None or u is None:
                    continue
                lp = lambda n: (1 - n[2]) * cols[n[0]].astype(np.float64) + n[2] * cols[n[1]].astype(np.float64)
                part = counts * (lp(u) - lp(b)) / counts.sum()
                G_cell = (recs[(corpus, rep, order, B, 'KN', enc, 'bpe')]['ce_test']
                          - recs[(corpus, rep, order, B, 'KN', enc, 'unigram')]['ce_test'])
                for band, lo_c, hi_c in FREQ_BANDS:
                    mask = (counts >= lo_c) & (counts <= hi_c)
                    freq.append(dict(corpus=corpus, rep=rep, order=order, B=B, encoding=enc, band=band,
                                     G_part=float(part[mask].sum()),
                                     token_share=float(counts[mask].sum() / counts.sum()),
                                     type_share=float(mask.mean()), G_cell=G_cell))
    write_json(run.out / 'per_word' / 'brackets.json', brackets)
    df = pd.DataFrame(acc)
    if len(df):
        cols = [c for c in df.columns if c.startswith(('G_', 'token_share_'))]
        df = with_means(df, ['corpus', 'order', 'B', 'smoother'], cols)
    fdf = pd.DataFrame(freq)
    if len(fdf):
        fdf = with_means(fdf, ['corpus', 'order', 'B', 'encoding', 'band'],
                         ['G_part', 'token_share', 'type_share', 'G_cell'])
    return df, fdf


# ---------------------------------------------------------------- baselines
def baselines(run, best):
    rows = []
    for corpus in run.corpora:
        for rep in run.reps[corpus]:
            char = {(r['encoding'], r['order'], r['smoother']): r for r in run.rows
                    if r['corpus'] == corpus and r['rep'] == rep and r['condition'] == 'char'}
            for alpha, s, B in itertools.product(('char27', 'char52'), SMOOTHERS, run.cfg['budgets']):
                have = sorted((r for k, r in char.items() if k[0] == alpha and k[2] == s), key=lambda r: r['order'])
                under = [r for r in have if r['S'] <= B]
                if not under:
                    continue
                lo = under[-1]
                ce_interp = np.nan
                nxt = char.get((alpha, lo['order'] + 1, s))
                if nxt is not None and nxt['S'] > B:
                    a = (math.log(B) - math.log(lo['S'])) / (math.log(nxt['S']) - math.log(lo['S']))
                    ce_interp = (1 - a) * lo['ce_test'] + a * nxt['ce_test']
                rows.append(dict(corpus=corpus, rep=rep, B=B, baseline=alpha, smoother=s, order=lo['order'],
                                 S=lo['S'], ce_test=lo['ce_test'], ce_test_interp=ce_interp))
            rows += word_list(run, corpus, rep, char.get(('char27', 3, 'WB')))
    df = pd.DataFrame(rows)
    if not len(df):
        return df, pd.DataFrame()
    shares = []
    if len(best):
        for _, c in df[df.baseline != 'wordlist'].iterrows():
            encs = ('fused',) if c.baseline == 'char52' else ('optional', 'separate')
            for enc in encs:
                b = best[(best.corpus == c.corpus) & (best.rep == c.rep) & (best.B == c.B) & (best.orders == '123')
                         & (best.smoother == c.smoother) & (best.encoding == enc)]
                b = b.set_index('condition')
                if not {'bpe', 'unigram'} <= set(b.index):
                    continue
                top = min(b.ce_test['bpe'], b.ce_test['unigram'])
                G = b.ce_test['bpe'] - b.ce_test['unigram']
                shares.append(dict(corpus=c.corpus, rep=c.rep, B=c.B, baseline=c.baseline, smoother=c.smoother,
                                   encoding=enc, G=G, ce_char=c.ce_test, ce_best_tokenizer=top,
                                   G_share=G / (c.ce_test - top) if c.ce_test != top else np.nan,
                                   G_share_interp=G / (c.ce_test_interp - top) if c.ce_test_interp != top else np.nan))
    df = with_means(df, ['corpus', 'B', 'baseline', 'smoother'], ['ce_test', 'ce_test_interp'])
    return df, pd.DataFrame(shares)


def word_list(run, corpus, rep, row3):
    """K most frequent training words get c(w)/(N+K); the rest of the mass goes to the WB character trigram."""
    if row3 is None:
        return []
    if row3['uid'] not in run.have_npz:
        print(f'word list skipped for {corpus} rep {rep}: {row3["uid"]}.npz missing')
        return []
    with run.npz(row3['uid']) as z:
        p_test = np.exp2(z['char__lp_wb'][2].astype(np.float64))
        p_train = np.exp2(z['char__lp_wb_train'][2].astype(np.float64))
    train, test = run.counts(corpus, rep, 'train'), run.counts(corpus, rep, 'test')
    words, c = train.word.to_numpy(), train['count'].to_numpy(dtype=np.float64)
    order = np.lexsort((words, -c))
    N = c.sum()
    rank = pd.Series(np.arange(len(order)), index=words[order])
    test_rank = test.word.map(rank).to_numpy()
    tc = test['count'].to_numpy(dtype=np.float64)
    out = []
    for B in run.cfg['budgets']:
        K = int(max(0, min(B - row3['S'], len(words))))
        top = order[:K]
        rest = 1 - c[top].sum() / (N + K)
        outside = max(1 - p_train[top].sum(), 1e-12)
        p = rest * p_test / outside
        inlist = test_rank < K  # NaN (unseen) compares False
        p[inlist] = c[order][test_rank[inlist].astype(int)] / (N + K)
        out.append(dict(corpus=corpus, rep=rep, B=B, baseline='wordlist', smoother='WB', order=3,
                        S=row3['S'] + K, K=K, within_budget=row3['S'] + K <= B, ce_test=float(-(tc * np.log2(p)).sum() / tc.sum())))
    return out


# ---------------------------------------------------------------- predictions
def predictions(run, con, boots):
    rows = []
    look = {(r.corpus, r.order, r.B, r.smoother, r.contrast): r for r in con.itertuples()}

    def add(pred, clause, corpus, cell, s, name, test):
        r = look.get((corpus, cell[0], cell[1], s, name))
        row = dict(prediction=pred, clause=clause, corpus=corpus, order=cell[0], B=cell[1], smoother=s,
                   primary=s == 'KN', observed=np.nan, lo95=np.nan, hi95=np.nan, boot_lo=np.nan, boot_hi=np.nan,
                   n_reps=0, result='not testable')
        if r is not None and r.n_reps > 0:
            row.update(observed=r.mean, lo95=r.lo95, hi95=r.hi95, boot_lo=r.boot_lo, boot_hi=r.boot_hi,
                       n_reps=r.n_reps, result='pass' if test(r.mean) else 'fail')
        rows.append(row)
        return row, r

    both = ('wikitext', 'gutenberg')
    for s in SMOOTHERS:
        c1, c2, c2b, c3, c3b = (1, 20000), (2, 20000), (2, 50000), (3, 150000), (3, 200000)
        add('P1', 'G_optional < 0', 'wikitext', c2, s, 'G_optional', lambda x: x < 0)
        add('P1', 'G_optional <= 0', 'gutenberg', c2, s, 'G_optional', lambda x: x <= 0)
        for c in both:
            add('P1', 'G_optional > 0', c, c2b, s, 'G_optional', lambda x: x > 0)
        add('P1', 'G_optional < 0', 'wikitext', c3b, s, 'G_optional', lambda x: x < 0)
        for c in both:
            add('P2', 'dG_separate >= 0.15', c, c2, s, 'dG_separate', lambda x: x >= 0.15)
            add('P2', 'G_separate > 0', c, c2, s, 'G_separate', lambda x: x > 0)
            add('P2', 'dG_separate < 0', c, c3, s, 'dG_separate', lambda x: x < 0)
        add('P2', 'dG_separate < 0', 'wikitext', c3b, s, 'dG_separate', lambda x: x < 0)
        add('P3', 'G_fused < 0', 'wikitext', c1, s, 'G_fused', lambda x: x < 0)
        add('P3', 'dG_fused >= 0.15', 'wikitext', c1, s, 'dG_fused', lambda x: x >= 0.15)
        for c in both:
            add('P3', 'dG_fused > 0', c, c2, s, 'dG_fused', lambda x: x > 0)
        for c, cell in itertools.product(both, (c1, c2)):
            add('P4', 'dG_nolone > 0', c, cell, s, 'dG_nolone', lambda x: x > 0)
            # scored on replicate means of the three gaps (frozen definition); t interval = per-replicate quantity
            row, r = add('P4', '|G_nolone-G_fused| < |G_optional-G_fused|', c, cell, s, P4_NAME, lambda x: x < 0)
            if r is not None and r.n_reps > 0:
                reps = json.loads(r.per_rep).keys()
                g, bt = {}, {}
                for n in P4_TERMS:
                    d = json.loads(look[(c, cell[0], cell[1], s, n)].per_rep)
                    g[n] = np.mean([d[k] for k in reps])
                    bt[n] = boots.get((c, cell[0], cell[1], s, n))
                f = lambda d: (np.abs(d['G_nolone'] - d['G_fused']) - np.abs(d['G_optional'] - d['G_fused']))
                row['observed'] = float(f(g))
                row['boot_lo'] = row['boot_hi'] = np.nan
                if all(v is not None for v in bt.values()):
                    row['boot_lo'], row['boot_hi'] = (float(x) for x in np.percentile(f(bt), [2.5, 97.5]))
                row['result'] = 'pass' if row['observed'] < 0 else 'fail'
        for c in both:
            add('P5', 'CE_longest < CE_unigram', c, c2b, s, 'longest_minus_unigram', lambda x: x < 0)
            add('P5', 'CE_longest < CE_bpe', c, c2b, s, 'longest_minus_bpe', lambda x: x < 0)
            row, r = add('P5', 'ban gain >= half of longest gain (longest gain > 0); observed = difference', c, c2b, s,
                         'P5_ban_minus_half_longest', lambda x: x >= 0)
            gain = look.get((c, 2, 50000, s, 'unigram_minus_longest'))
            if row['result'] == 'pass' and not (gain is not None and gain.mean > 0):
                row['result'] = 'fail'
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- checks
def check(name, value, limit, ok, note=''):
    return dict(name=name, value=jsonable(value), limit=jsonable(limit), note=note,
                **{'pass': bool(ok)})


def not_run(name, limit, note):
    return check(name, None, limit, False, f'not run: {note}')


def code_check_entries():
    cc = read_json(ROOT / 'results' / 'code_check.json')
    found = {}

    def walk(node, tok=None):
        if isinstance(node, dict):
            tok = node.get('tokenizer', tok)
            flag = node.get('pass', node.get('passed'))
            if tok in ('bpe', 'unigram') and isinstance(flag, bool):
                found.setdefault(tok, []).append(flag)
            for k, v in node.items():
                key = str(k).lower()
                sub = 'unigram' if 'unigram' in key else 'bpe' if 'bpe' in key else tok
                if isinstance(v, bool) and 'pass' in key and sub in ('bpe', 'unigram') and key not in ('pass', 'passed'):
                    found.setdefault(sub, []).append(v)
                walk(v, sub)
        elif isinstance(node, list):
            for v in node:
                walk(v, tok)

    walk(cc)
    limits = {'bpe': '|diff| <= 1e-6 bits, identical S', 'unigram': '|diff| <= 0.01 bits, S within 1%'}
    out = []
    for tok, lim in limits.items():
        name = f'code_check_{tok}'
        if tok not in found:
            out.append(not_run(name, lim, 'results/code_check.json missing or has no pass flag for this tokenizer'))
        else:
            out.append(check(name, f'{sum(found[tok])}/{len(found[tok])} passed', lim, all(found[tok]),
                             'results/code_check.json'))
    return out, cc


def build_checks(run, recs, acc, freq):
    out = []
    manifest = read_json(ROOT / 'results' / 'data_manifest.json')
    if manifest is None:
        out.append(not_run('data_assertions', 'all pass', 'results/data_manifest.json missing'))
        out.append(not_run('splits_disjoint', 0, 'results/data_manifest.json missing'))
    else:
        for a in manifest['assertions']:
            out.append(check(f"data_{a.get('corpus')}_{a['name']}", a.get('value'), a.get('expected'), a['pass']))
        dis = [a for a in manifest['assertions'] if 'disjoint' in a['name'] or 'overlap' in a['name']]
        out.append(check('splits_disjoint', sum(not a['pass'] for a in dis), 0, dis and all(a['pass'] for a in dis),
                         f'{len(dis)} disjointness/overlap assertions'))
    out += code_check_entries()[0]

    vit = [r['flags']['viterbi_agreement'] for r in run.rows if r.get('flags', {}).get('viterbi_agreement') is not None]
    out.append(check('viterbi_agreement_min', min(vit), '>= 0.995', min(vit) >= 0.995, f'{len(vit)} rows')
               if vit else not_run('viterbi_agreement_min', '>= 0.995', 'no viterbi_agreement flag in rows'))
    for name, sel, lim, ok in (
            ('lone_share_separate', lambda r: r['encoding'] == 'separate', '== 1', lambda v: min(v) >= 1 - 1e-9),
            ('lone_share_fused', lambda r: r['encoding'] == 'fused', '== 0', lambda v: max(v) <= 1e-12)):
        v = [r['lone_share_token'] for r in run.rows if sel(r)]
        out.append(check(name, [min(v), max(v)], lim, ok(v), 'min and max token share over rows') if v
                   else not_run(name, lim, 'no rows'))

    ban = [r for r in run.rows if r['condition'] == 'unigram_nolone']
    lim = 'type share <= fallback (no path under ban) share + 0.01'
    if ban:
        excess = max(r['lone_share_type'] - r['flags']['ban_none_share'] for r in ban)
        v = [r['lone_share_token'] for r in ban]
        big = [r['lone_share_token'] for r in ban if r['V'] >= 1000]
        out.append(check('lone_share_under_ban', excess, lim, excess <= 0.01,
                         f'value = max excess; token share over all rows {min(v):.4f} to {max(v):.4f}, max at V>=1000 '
                         f'{max(big) if big else None}; only fallback words keep a lone marker'))
    else:
        out.append(not_run('lone_share_under_ban', lim, 'no ban rows'))

    uids = sorted({r['uid'] for r in run.rows})
    bad, n_arr, n_have = 0, 0, 0
    for uid in uids:
        if uid not in run.have_npz:
            continue
        n_have += 1
        with run.npz(uid) as z:
            for k in z.files:
                if '__lp_' in k:
                    n_arr += 1
                    bad += int((~np.isfinite(z[k])).sum())
    out.append(check('finite_test_logprobs', bad, 0, bad == 0,
                     f'{n_arr} log-prob arrays; {n_have} of {len(uids)} units have arrays; run_units.evaluate asserts '
                     f'finite test log2 P for every unit at compute time') if n_arr else
               not_run('finite_test_logprobs', 0, 'no npz files'))

    rc = read_json(ROOT / 'results' / 'restore_check.json')
    if rc is None:
        out.append(not_run('restored_units_identical', 'all identical', 'results/restore_check.json missing'))
        out.append(not_run('rebuild_failed_units', 0, 'results/restore_check.json missing'))
    else:
        n, same, diff = rc['n_restored'], rc['n_restored_identical'], rc['n_restored_differing']
        out.append(check('restored_units_identical', f'{same} of {n}', 'all identical', n > 0 and diff == 0,
                         'results/restore_check.json'))
        out.append(check('rebuild_failed_units', len(rc['failed_uids']), 0, not rc['failed_uids'],
                         f"results/restore_check.json; n_new={rc['n_new']}"))

    det = read_json(run.out / 'determinism.json', read_json(ROOT / 'results' / 'determinism.json')
                    if run.out == ROOT / 'results' else None)
    if det is None:
        out.append(not_run('determinism', 'identical', f'{run.cfg["out_dir"]}/determinism.json missing'))
    else:
        flag = next((det[k] for k in ('pass', 'identical', 'passed') if k in det), False) if isinstance(det, dict) else False
        out.append(check('determinism', det, 'identical', flag))

    for c in run.corpora:
        name = f'midpoint_max_abs_d_dev_{c}'
        m = run.mid[c]
        if not m or m.get('max_abs_d_dev') is None:
            out.append(not_run(name, '<= 0.01', f'midpoint_{c}.json missing'))
        else:
            out.append(check(name, m['max_abs_d_dev'], '<= 0.01', m['max_abs_d_dev'] <= 0.01,
                             f"added_V={m.get('added_V')} (value measured before adding midpoints)"))

    resid = read_json(run.out / 'residual_interpolation.json')
    for c in run.corpora:
        name = f'midpoint_residual_after_one_round_{c}'
        v = (resid or {}).get(c, {}).get('max_abs_d_dev_overall')
        if v is None:
            out.append(not_run(name, '<= 0.01', 'residual_interpolation.json missing'))
        else:
            out.append(check(name, v, '<= 0.01', v <= 0.01,
                             f"max |d_dev| over cells within 0.01 at the first round and re-measured refined cells; "
                             f"max |d_test| on refined cells {resid[c]['max_abs_d_test_refined']}"))

    log = ROOT / 'logs' / 'test_toy.log'
    if log.exists():
        hits = re.findall(r'(\d+)/(\d+) passed', log.read_text())
        out.append(check('toy_tests', '/'.join(hits[-1]), 'all pass', hits[-1][0] == hits[-1][1]) if hits
                   else not_run('toy_tests', 'all pass', 'no summary line in logs/test_toy.log'))
    else:
        out.append(not_run('toy_tests', 'all pass', 'logs/test_toy.log missing'))

    tlog = ROOT / 'logs' / 'test_toy_resume.log'
    tlog = tlog if tlog.exists() else ROOT / 'logs' / 'test_toy.log'
    enc_lim = 'all three encodings, both tokenizers, V=220 and 3300, incl. a fused run with a missing final letter'
    if tlog.exists():
        ok = 'PASS test_real_encodings' in tlog.read_text()
        out.append(check('encoding_assertions_100k_word_sample', 'passed' if ok else 'not passed', enc_lim, ok,
                         f'test_real_encodings in logs/{tlog.name}'))
    else:
        out.append(not_run('encoding_assertions_100k_word_sample', enc_lim, 'no toy-test log'))

    viol, pairs = [], 0
    series = {}
    for r in run.rows:
        if r['condition'] != 'char' and r['smoother'] == 'KN':
            series.setdefault((r['corpus'], r['rep'], r['encoding'], r['condition'], r['order']), []).append((r['V'], r['S']))
    for key, pts in series.items():
        pts.sort()
        for (v0, s0), (v1, s1) in zip(pts, pts[1:]):
            pairs += 1
            if s1 <= s0:
                viol.append([*key, v0, v1, (s0 - s1) / s0])
    note = f'{pairs} neighbouring pairs'
    if viol:
        note += (f'; violations only at order(s) {sorted({v[4] for v in viol})}, smaller size >= {min(v[5] for v in viol)}, '
                 f'largest relative drop {max(v[7] for v in viol):.4f} (longer pieces give fewer distinct n-grams)')
    out.append(check('S_increases_with_V', len(viol), 0, not viol and pairs > 0, note))

    unatt = [[k[0], k[1], k[2], k[3], k[5], k[6]] for k, r in recs.items()
             if r is None and k[4] == 'KN']
    n_reps = sum(len(v) for v in run.reps.values())
    unexpected = [u for u in unatt if not (u[0] == 'gutenberg' and u[2] == 3 and u[3] == 200000)]
    kinds = sorted({(u[0], u[2], u[3], u[4], u[5]) for u in unatt})
    out.append(check('fixed_cells_bracketed', len(unexpected),
                     '0 unattainable apart from the expected (3, 200000) cell on Gutenberg',
                     not unexpected and n_reps > 0,
                     f'{len(unatt)} unattainable over all replicates with rows, complete or not (never extrapolated); '
                     f'distinct [corpus, order, B, encoding, condition]: {kinds}') if n_reps else
               not_run('fixed_cells_bracketed', 0, 'no replicate with rows'))

    for c in run.corpora:
        bad_reps = {u[1] for u in unexpected if u[0] == c}
        good = [r for r in run.reps[c] if r not in bad_reps]
        out.append(check(f'replicates_with_all_fixed_cells_{c}', len(good), '>= 3', len(good) >= 3,
                         f'replicates {good}; every KN fixed-cell record of every condition attainable '
                         f'(the expected unattainable Gutenberg (3, 200000) cell is ignored)'))
        with_arrays = [r for r in run.reps[c]
                       if all({v['uid_lo'], v['uid_hi']} <= run.have_npz
                              for k, v in recs.items() if k[:2] == (c, r) and v is not None)]
        out.append(check(f'bootstrap_replicates_{c}', f'{len(with_arrays)}/{len(run.reps[c])}', 'all replicates with rows',
                         run.reps[c] and len(with_arrays) == len(run.reps[c]),
                         f'replicates whose bracketing units all have arrays: {with_arrays}'))

    if len(acc):
        err = float(acc[acc.rep != 'mean'].abs_error.max())
        out.append(check('accounting_parts_sum_to_G', err, '<= 1e-4 bits', err <= 1e-4))
    else:
        out.append(not_run('accounting_parts_sum_to_G', '<= 1e-4 bits', 'no accounting rows'))
    if len(freq):
        g = freq[freq.rep != 'mean'].groupby(['corpus', 'rep', 'order', 'B', 'encoding'], sort=False)
        err = float((g.G_part.sum() - g.G_cell.first()).abs().max())
        out.append(check('frequency_parts_sum_to_G', err, '<= 1e-4 bits', err <= 1e-4))
    else:
        out.append(not_run('frequency_parts_sum_to_G', '<= 1e-4 bits', 'no frequency-band rows'))
    out.append(audit_check(run.out))

    ce = [r['ce_test'] for k, r in recs.items() if r is not None and k[4] == 'KN' and k[6] in ('bpe', 'unigram')]
    lim = 'within [10, 20] bits/word (round-1 order of magnitude)'
    out.append(check('ce_values_in_expected_range', [min(ce), max(ce)], lim, min(ce) >= 10 and max(ce) <= 20,
                     f'ce_test of {len(ce)} fixed-cell records (bpe, unigram; KN)')
               if ce else not_run('ce_values_in_expected_range', lim, 'no fixed-cell records'))

    timing = read_json(run.out / 'timing.json') or {}
    resume = timing.get('resume_epoch')
    name, lim = 'projected_grid_end', '<= 16200 s after the resume (else apply the cut order)'
    if resume is None or timing.get('projected_end_epoch') is None:
        out.append(not_run(name, lim, f'{run.cfg["out_dir"]}/timing.json missing or incomplete'))
    else:
        v = timing['projected_end_epoch'] - resume
        out.append(check(name, v, lim, v <= 16200, f"timing.json; cuts: {timing.get('cuts')}"))
    name, lim = 'per_replicate_time_as_projected', '<= 1.5'
    log = ROOT / 'logs' / f'run_units_{run.cfg["name"]}.log'
    proj = timing.get('projected_rep_wall_seconds')
    reps = re.findall(r'\b(?:wikitext|gutenberg) rep\d+: (\d+) units, \d+ unit-seconds, (\d+) s wall',
                      log.read_text()) if log.exists() else []
    walls = [int(y) for n, y in reps if int(n) > 40]
    if not proj:
        out.append(not_run(name, lim, 'timing.json or its projected_rep_wall_seconds missing'))
    elif not walls:
        out.append(not_run(name, lim, f'no replicate with more than 40 units in {log.name}'))
    else:
        v = max(walls) / proj
        out.append(check(name, v, lim, v <= 1.5,
                         f'slowest of {len(walls)} replicate runs {max(walls)} s; projected {proj} s'))

    def resumed(epoch=None):
        text = '; this step was interrupted and resumed'
        if resume is not None:
            text += f'; resume epoch {resume}'
            if epoch is not None:
                text += f', so {epoch - resume:.0f} s after the resume'
        return text

    p = ROOT / 'results' / 'grid_launch_epoch'
    if p.exists():
        launch = float(p.read_text().split()[0])
        el = launch - START_EPOCH
        out.append(check('grid_launched_by_2h', el, '<= 7200 s elapsed', el <= 7200,
                         'results/grid_launch_epoch' + resumed(launch)))
    else:
        out.append(not_run('grid_launched_by_2h', '<= 7200 s elapsed',
                           'results/grid_launch_epoch missing' + resumed()))
    stop = ROOT / 'results' / 'grid_stop_epoch'
    if stop.exists():
        el, note = float(stop.read_text().split()[0]) - START_EPOCH, 'results/grid_stop_epoch'
    else:
        el, note = max(r['mtime'] for r in run.rows) - START_EPOCH, 'modification time of the newest row file'
    out.append(check('grid_stopped_by_4h45', el, '<= 17100 s elapsed', el <= 17100,
                     note + resumed(el + START_EPOCH)))
    for c in run.corpora:
        out.append(check(f'complete_replicates_{c}', len(run.complete[c]), '>= 3', len(run.complete[c]) >= 3,
                         f'complete: {run.complete[c]}; with any rows: {run.reps[c]}'))
    cuts = read_json(ROOT / 'results' / 'cuts.json')
    out.append(check('cuts_applied', cuts if cuts else 'none', 'none', not cuts,
                     'results/cuts.json' if cuts is not None else 'results/cuts.json absent'))
    out.append(check('sentencepiece_version', spm.__version__, '0.2.3', spm.__version__ == '0.2.3'))
    log = ROOT / 'logs' / f'run_units_{run.cfg["name"]}.log'
    if log.exists():
        errors = [ln for ln in log.read_text().splitlines() if '| ERROR' in ln and ' unit ' in ln]
        restore_log = ROOT / 'logs' / 'restore_grid.log'
        if run.cfg['name'] == 'full' and restore_log.exists():
            errors += [ln for ln in restore_log.read_text().splitlines() if '| ERROR' in ln]
        out.append(check('worker_and_segmentation_assertion_errors', len(errors), 0, not errors,
                         'failed units in the grid and rebuild logs (every unit asserts the segmentation rules of plan part 4)'))
    else:
        out.append(not_run('worker_and_segmentation_assertion_errors', 0, f'{log.name} missing'))
    fb = {k: sorted({r['uid'] for r in run.rows if r.get('flags', {}).get(k)})
          for k in ('separate_fallback', 'hard_vocab_limit_false', 'required_chars_used', 'appended_symbols')}
    short = sorted({r['uid'] for r in run.rows if r['condition'] in ('bpe', 'unigram') and r['V_actual'] != r['V']})
    n_fb = {k: len(v) for k, v in fb.items()}
    out.append(check('encoding_fallbacks', dict(units_using=n_fb, units_with_V_actual_below_V=len(short)),
                     'recorded; separate-marker fallback not needed', not fb['separate_fallback'],
                     'units that needed a fallback named in the plan'))
    smoke = ROOT / 'results_smoke'
    ok = (smoke / 'full_method_out.json').exists() and (read_json(smoke / 'audit.json') or {}).get('pass', False)
    out.append(check('smoke_run_end_to_end', ok, 'units, analysis, per-word files, schema and audit run', ok,
                     'results_smoke/'))
    tfile, lfile = ROOT / 'results' / 'predictions_frozen.time', ROOT / 'results' / 'grid_launch_epoch'
    if tfile.exists() and lfile.exists():
        frozen = datetime.fromisoformat(tfile.read_text().strip().replace('Z', '+00:00')).timestamp()
        out.append(check('predictions_frozen_before_grid', frozen - START_EPOCH,
                         float(lfile.read_text().split()[0]) - START_EPOCH,
                         frozen < float(lfile.read_text().split()[0]), 'seconds elapsed: freeze vs grid launch'))
    else:
        out.append(not_run('predictions_frozen_before_grid', 'freeze before launch', 'time files missing'))
    sha_file = ROOT / 'results' / 'predictions_frozen.sha256'
    if sha_file.exists():
        now = hashlib.sha256((ROOT / 'results' / 'predictions_frozen.md').read_bytes()).hexdigest()
        rec = sha_file.read_text().split()[0]
        out.append(check('predictions_frozen_unchanged', now, rec, now == rec))
    else:
        out.append(not_run('predictions_frozen_unchanged', 'sha256 match', 'sha256 file missing'))
    return out


def audit_check(out_dir):
    a = read_json(out_dir / 'audit.json')
    if a is None:
        return not_run('audit_agreement', '|diff| <= 1e-4 bits', 'audit.json missing')
    return check('audit_agreement', a.get('max_abs_diff'), '|diff| <= 1e-4 bits', a.get('pass', False),
                 f"{len(a.get('comparisons', []))} recomputed values")


def finalize_checks(cfg):
    out = ROOT / cfg['out_dir']
    checks = read_json(out / 'checks.json')
    checks = [c for c in checks if c['name'] != 'audit_agreement'] + [audit_check(out)]
    write_json(out / 'checks.json', checks)
    path = method_out_path(out)
    mo = read_json(path)
    mo['metadata']['checks'] = checks
    write_json(path, mo)
    print(f'checks: {sum(c["pass"] for c in checks)}/{len(checks)} pass; audit: {checks[-1]["pass"]}')


# ---------------------------------------------------------------- full_method_out
def method_out(run, con, pred, checks, extra):
    datasets = []
    for corpus in run.corpora:
        ex = []
        rows = [r for r in run.rows if r['corpus'] == corpus]
        rows.sort(key=lambda r: (r['rep'], r['encoding'], r['condition'], r['V'] or 0, r['order'], r['smoother']))
        for r in rows:
            e = dict(input=f"corpus={corpus}|rep={r['rep']}|encoding={r['encoding']}|condition={r['condition']}|"
                           f"V={r['V']}|order={r['order']}|smoother={r['smoother']}",
                     output=f"{r['ce_test']:.6f}")
            e[f"predict_{r['condition']}"] = e['output']
            for out_key, key in (('ce_dev', 'ce_dev'), ('ce_seen', 'ce_seen'), ('ce_unseen', 'ce_unseen'), ('S', 'S'),
                                 ('V_actual', 'V_actual'), ('lone_share', 'lone_share_token'),
                                 ('single_piece_share', 'single_piece_share_token'),
                                 ('pieces_per_word', 'pieces_per_word_token')):
                e[f'metadata_{out_key}'] = jsonable(r.get(key))
            for m in ('pearson', 'spearman'):
                e[f'metadata_{m}'] = jsonable({'seen': r.get(f'{m}_seen'), 'unseen': r.get(f'{m}_unseen')})
            ex.append(e)
        if ex:
            datasets.append(dict(dataset=DATASET_NAMES[corpus], examples=ex))
    keep = con[con.contrast.isin(['G_optional', 'G_separate', 'G_fused', 'G_nolone', 'dG_separate', 'dG_fused',
                                  'dG_nolone'])]
    summary = keep[['corpus', 'order', 'B', 'smoother', 'contrast', 'n_reps', 'mean', 'lo95', 'hi95', 'boot_lo',
                    'boot_hi', 'p_holm', 'survives_holm', 'verdict', 'corpus_verdict', 'interp_err',
                    'verdict_before_interp_rule']].to_dict('records')
    manifest = read_json(ROOT / 'results' / 'data_manifest.json', {})
    hashes = {c: {k: v.get('train_sha256') for k, v in manifest.get(c, {}).get('replicates', {}).items()}
              for c in run.corpora}
    sha_file = ROOT / 'results' / 'predictions_frozen.sha256'
    metadata = dict(
        method_name='BPE vs unigram tokenizers for n-gram models of isolated words, three end-of-word encodings',
        parameters=run.cfg,
        grid_per_corpus={c: run.grid(c, 'bpe') for c in run.corpora},
        complete_replicates=run.complete,
        contrasts_summary=summary,
        prediction_outcomes=pred.to_dict('records'),
        code_check=code_check_entries()[1],
        data_train_sha256=hashes,
        predictions_frozen_sha256=sha_file.read_text().split()[0] if sha_file.exists() else None,
        checks=checks, **extra)
    deviations = read_json(ROOT / 'results' / 'deviations.json')
    if deviations is not None and run.out == ROOT / 'results':
        metadata['deviations'] = deviations
    path = method_out_path(run.out)
    write_json(path, dict(metadata=metadata, datasets=datasets))
    n = sum(len(d['examples']) for d in datasets)
    ex_bytes = len(json.dumps(datasets, indent=1))
    print(f'{path}: {path.stat().st_size} bytes, {n} examples, {ex_bytes / max(n, 1):.0f} bytes/example, '
          f'metadata {path.stat().st_size - ex_bytes} bytes')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--finalize-checks', action='store_true')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.finalize_checks:
        finalize_checks(cfg)
        return
    run = Run(cfg)
    run.out.mkdir(parents=True, exist_ok=True)
    (run.out / 'audit.json').unlink(missing_ok=True)  # an audit of older tables must not pass
    print(f'rows {len(run.rows)}; replicates with rows {run.reps}; complete {run.complete}')
    save = lambda df, name: df.to_csv(run.out / name, index=False)
    recs, cells = cell_records(run)
    save(cells, 'cells.csv')
    con, boots = contrasts_table(run, recs)
    interp_errors = interpolation_error(run)
    apply_interp_rule(con, interp_errors)
    save(con, 'contrasts.csv')
    best = best_within(run)
    save(best, 'best_within.csv')
    save(equal_vocab(run), 'equal_vocab.csv')
    acc, freq = per_word_and_accounting(run, recs)
    save(acc, 'accounting.csv')
    save(freq, 'gap_by_frequency.csv')
    save(unseen_table(run, recs), 'unseen.csv')
    corr, differ = correlations_table(run, recs)
    save(corr, 'correlations.csv')
    base, shares = baselines(run, best)
    save(base, 'baselines.csv')
    save(shares, 'baseline_gap_shares.csv')
    pred = predictions(run, con, boots)
    save(pred, 'predictions_check.csv')
    checks = build_checks(run, recs, acc, freq)
    write_json(run.out / 'checks.json', checks)
    method_out(run, con, pred, checks, dict(
        reversals=reversals(con, run.encodings), kn_wb_disagreements=smoother_disagreements(con),
        midpoint_checks=run.mid, residual_interpolation=read_json(run.out / 'residual_interpolation.json'),
        correlation_disagreements=differ, interpolation_error_by_corpus=interp_errors))
    print(f'checks: {sum(c["pass"] for c in checks)}/{len(checks)} pass; failing: '
          f'{[c["name"] for c in checks if not c["pass"]]}')


if __name__ == '__main__':
    main()
