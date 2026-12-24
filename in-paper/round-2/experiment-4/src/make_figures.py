"""Chart specs from the analysis tables, rendered with the data-figure skill.

Usage: make_figures.py --config <config json>. Writes <out_dir>/figures/fig{1,2,3,4}.{json,pdf,png};
each spec holds the plotted values. Rendering needs the environment variable CHART_GEN (path to the
chart_gen.py renderer); without it only the JSON specs are written.
"""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from interp import interpolate

ROOT = Path(__file__).resolve().parent
CHART = os.environ.get('CHART_GEN')
NAMES = {'wikitext': 'WikiText', 'gutenberg': 'Gutenberg'}
SHORT = {'nolone': 'no lone \'$\''}


def cell_label(order, B):
    return f'order {order}, {B // 1000 if B % 1000 == 0 else B / 1000:g}k'


def rep_text(*ns):
    lo, hi = int(min(ns)), int(max(ns))
    if lo != hi:
        return f'n={lo}-{hi}'
    return f'n={hi}'


def forest_panel(con, corpus, contrasts, title, xlabel):
    d = con[(con.corpus == corpus) & (con.smoother == 'KN') & con.contrast.isin(contrasts) & (con.n_reps > 0)]
    d = d.assign(k=d.contrast.map(contrasts.index)).sort_values(['order', 'B', 'k'])
    if d.empty:
        return None
    half = ((d.hi95 - d.lo95) / 2).fillna(0.0)  # no interval with a single replicate
    full = int(d.n_reps.max())
    labels = [f'{cell_label(r.order, r.B)} {SHORT.get(r.contrast.split("_", 1)[1], r.contrast.split("_", 1)[1])}'
              + (f' (n={r.n_reps})' if r.n_reps < full else '') for r in d.itertuples()]
    return dict(type='forest', null_line=0.0, title=f'{NAMES[corpus]} ({rep_text(*d.n_reps)})',
                xlabel=xlabel, categories=labels,
                series=[dict(values=[round(v, 5) for v in d['mean']], errors=[round(v, 5) for v in half])])


def shared_xlim(panels):
    panels = [p for p in panels if p]
    if not panels:
        return panels
    lo = min(v - e for p in panels for v, e in zip(p['series'][0]['values'], p['series'][0]['errors']))
    hi = max(v + e for p in panels for v, e in zip(p['series'][0]['values'], p['series'][0]['errors']))
    pad = 0.06 * (hi - lo)
    for p in panels:
        p['xlim'] = [round(min(lo, 0) - pad, 3), round(max(hi, 0) + pad, 3)]
    return panels


def gap_curve_panel(cfg, corpus, order):
    """G = CE(BPE) - CE(unigram) at matched stored n-grams, interpolated between grid vocabularies."""
    mid_path = ROOT / cfg['out_dir'] / f'midpoint_{corpus}.json'
    added = json.loads(mid_path.read_text()).get('added_V', []) if mid_path.exists() else []
    grid = sorted(set(cfg['grid']) | set(added))
    pts = {}  # (rep, encoding, tokenizer) -> {V: (S, ce_dev, ce_test)}
    for path in sorted((ROOT / cfg['rows_dir']).glob(f'{corpus}_r*.jsonl')):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r['order'] == order and r['smoother'] == 'KN' and r['condition'] in ('bpe', 'unigram') and r['V'] in grid:
                pts.setdefault((r['rep'], r['encoding'], r['condition']), {})[r['V']] = (r['S'], r['ce_dev'], r['ce_test'])
    reps = sorted({k[0] for k in pts if all(len(pts.get((k[0], e, t), {})) == len(grid)
                                             for e in cfg['encodings'] for t in ('bpe', 'unigram'))})
    if not reps:
        return None
    keys = [(r, e, t) for r in reps for e in cfg['encodings'] for t in ('bpe', 'unigram')]
    lo = max(min(v[0] for v in pts[k].values()) for k in keys)
    hi = min(max(v[0] for v in pts[k].values()) for k in keys)
    budgets = np.exp(np.linspace(np.log(lo * 1.001), np.log(hi * 0.999), 24))
    series = []
    for enc in cfg['encodings']:
        xs, mean, half = [], [], []
        for B in budgets:
            g = []
            for r in reps:
                b = interpolate(pts[(r, enc, 'bpe')], B, grid)
                u = interpolate(pts[(r, enc, 'unigram')], B, grid)
                if b and u:
                    g.append(b['ce_test'] - u['ce_test'])
            if len(g) == len(reps):
                xs.append(round(float(B), 1))
                mean.append(round(float(np.mean(g)), 5))
                h = stats.t.ppf(0.975, len(g) - 1) * np.std(g, ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0.0
                half.append(round(float(h), 5))
        series.append(dict(label=enc.capitalize(), x=xs, values=mean, marker='none'))
        if len(reps) > 1:
            series[-1]['band'] = half
    xs = series[0]['x']
    series.append(dict(label='No difference', x=[xs[0], xs[-1]], values=[0.0, 0.0], marker='none', linestyle='-.'))
    return dict(type='line', title=f'{NAMES[corpus]}, order {order} ({rep_text(len(reps))})', xlabel='Stored n-grams',
                ylabel='G (bits/word)', logx=bool(xs[-1] > 3 * xs[0]), series=series)  # log ticks collide on a narrow range


def line_panel(run_dir, rows_dir, corpus):
    rows = [json.loads(line) for p in sorted(rows_dir.glob(f'{corpus}_r*.jsonl'))
            for line in p.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    series, counts = [], []  # counts: replicates behind each series

    def add(label, d, n):
        if len(d):
            counts.append(n)
            d = d.sort_values('S')
            series.append(dict(label=label, x=[float(v) for v in d.S], values=[round(float(v), 5) for v in d.ce_test]))

    tok = df[(df.encoding == 'optional') & (df.order == 2) & (df.smoother == 'KN')]
    for cond, label in (('bpe', 'BPE'), ('unigram', 'Unigram'), ('unigram_longest', 'Unigram, longest match')):
        t = tok[tok.condition == cond]
        if len(t):
            reps = t.groupby('V').rep.nunique()
            t = t[t.V.isin(reps[reps == reps.max()].index)]  # only sizes present in the most replicates
            add(label, t.groupby('V')[['S', 'ce_test']].mean(), t.rep.nunique())
    raw = pd.read_csv(run_dir / 'baselines.csv')  # per-replicate rows hold the realised size S
    words = raw[(raw.corpus == corpus) & (raw.baseline == 'wordlist') & (raw.rep.astype(str) != 'mean')]
    add('Word list + char (WB)', words.groupby('B')[['S', 'ce_test']].mean().drop_duplicates('S'), words.rep.nunique())
    char = df[(df.encoding == 'char27') & (df.smoother == 'KN')]
    if len(char) and series:
        c = char.groupby('order')[['S', 'ce_test']].mean()
        lo = min(min(s['x']) for s in series)
        hi = max(max(s['x']) for s in series)
        add('Character (a-z)', c[(c.S >= lo / 3) & (c.S <= hi * 3)], char.rep.nunique())
    if not series:
        return None
    for s, n in zip(series, counts):
        if n != max(counts):
            s['label'] += f' (n={n})'
    return dict(type='line', title=f'{NAMES[corpus]} ({rep_text(*counts)})', xlabel='Stored n-grams', ylabel='Cross-entropy (bits/word)',
                logx=True, series=series)


def render(out, name, panels, title, ncols, aspect):
    panels = [p for p in panels if p]
    if not panels:
        print(f'{name}: no data')
        return
    spec = dict(type='panel', title=title, ncols=ncols, aspect=aspect, panels=panels)
    path = out / f'{name}.json'
    path.write_text(json.dumps(spec, indent=1))
    if not CHART:
        print(f'{name}: spec written, rendering skipped (CHART_GEN is not set)')
        return
    python = shutil.which('python3', path='/usr/local/bin:/usr/bin') or 'python3'
    res = subprocess.run([python, CHART, '--spec', str(path), '--out', str(out / name)],
                         capture_output=True, text=True)
    print(f'{name}: exit {res.returncode} {(res.stdout + res.stderr).replace(f"{ROOT}/", "")[-1500:]}')
    if res.returncode:
        raise SystemExit(res.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    run_dir = ROOT / cfg['out_dir']
    out = run_dir / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    con = pd.read_csv(run_dir / 'contrasts.csv')
    ncols = len(cfg['corpora'])
    render(out, 'fig1', shared_xlim([forest_panel(con, c, ['G_optional', 'G_separate', 'G_fused'], c, 'G (bits/word)')
                                     for c in cfg['corpora']]),
           'Gap CE(BPE) - CE(unigram), Kneser-Ney, 95% t interval', ncols, '4:3')
    render(out, 'fig2', shared_xlim([forest_panel(con, c, ['dG_separate', 'dG_fused', 'dG_nolone'], c,
                                                  'ΔG (bits/word)') for c in cfg['corpora']]),
           'Change of the gap against the optional encoding, 95% t interval', ncols, '4:3')
    render(out, 'fig3', [line_panel(run_dir, ROOT / cfg['rows_dir'], c) for c in cfg['corpora']],
           'Cross-entropy against model size (order 2, optional encoding)', 1, '4:3')
    render(out, 'fig4', [gap_curve_panel(cfg, c, n) for n in (2, 3) for c in cfg['corpora']],
           'Gap CE(BPE) - CE(unigram) against model size, 95% t band', ncols, '4:3')


if __name__ == '__main__':
    main()
