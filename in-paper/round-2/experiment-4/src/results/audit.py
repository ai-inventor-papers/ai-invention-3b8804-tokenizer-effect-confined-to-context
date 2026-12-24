"""Independent recomputation of one G and one dG per corpus from the per-word files.

Imports no project module. Usage: results/audit.py --config <config json>. Writes <out_dir>/audit.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-4  # per-word log-probabilities are stored as float32


def cross_entropy(frame, counts, bracket):
    lp = ((1.0 - bracket['a']) * frame[bracket['col_lo']].to_numpy(np.float64)
          + bracket['a'] * frame[bracket['col_hi']].to_numpy(np.float64))
    return -float(np.dot(counts, lp)) / float(counts.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    out_dir, data_dir = ROOT / cfg['out_dir'], ROOT / cfg['data_dir']
    brackets = json.loads((out_dir / 'per_word' / 'brackets.json').read_text())
    table = pd.read_csv(out_dir / 'contrasts.csv')
    index = {(b['corpus'], b['rep'], b['order'], b['B'], b['encoding'], b['condition']): b for b in brackets}
    cells = [tuple(c) for c in cfg['cells']]
    # cell (2, 20000) if attainable, otherwise the first attainable (order-2 if any) cell
    have = {(b['order'], b['B']) for b in brackets if b['encoding'] == 'separate'}
    cell = (2, 20000) if (2, 20000) in have else next((c for c in cells if c[0] == 2 and c in have),
                                                      next((c for c in cells if c in have), cells[0]))
    comparisons = []
    for corpus in cfg['corpora']:
        values = {'G_optional': [], 'dG_separate': []}
        for rep in sorted({b['rep'] for b in brackets if b['corpus'] == corpus}):
            path = out_dir / 'per_word' / f'{corpus}_r{rep}.parquet'
            frame = pd.read_parquet(path)
            truth = pd.read_parquet(data_dir / corpus / f'rep{rep}' / 'test_counts.parquet')
            if list(frame.word) != list(truth.word):
                raise SystemExit(f'{path}: words differ from the data table')
            counts = truth['count'].to_numpy(np.float64)
            gap = {}
            for enc in ('optional', 'separate'):
                b = index.get((corpus, rep, *cell, enc, 'bpe'))
                u = index.get((corpus, rep, *cell, enc, 'unigram'))
                if b and u:
                    gap[enc] = cross_entropy(frame, counts, b) - cross_entropy(frame, counts, u)
            if 'optional' in gap:
                values['G_optional'].append(gap['optional'])
                if 'separate' in gap:
                    values['dG_separate'].append(gap['separate'] - gap['optional'])
        for name, vals in values.items():
            row = table[(table.corpus == corpus) & (table.order == cell[0]) & (table.B == cell[1])
                        & (table.smoother == 'KN') & (table.contrast == name)]
            if not vals or row.empty:
                continue
            mine, theirs = float(np.mean(vals)), float(row['mean'].iloc[0])
            comparisons.append(dict(corpus=corpus, order=cell[0], B=cell[1], contrast=name, n_reps=len(vals),
                                    audit=mine, analysis=theirs, abs_diff=abs(mine - theirs),
                                    n_reps_match=len(vals) == int(row['n_reps'].iloc[0])))
    worst = max((c['abs_diff'] for c in comparisons), default=None)
    ok = (len(comparisons) == 2 * len(cfg['corpora']) and worst <= TOL
          and all(c['n_reps_match'] for c in comparisons))
    (out_dir / 'audit.json').write_text(json.dumps(
        {'pass': bool(ok), 'max_abs_diff': worst, 'tolerance': TOL, 'comparisons': comparisons}, indent=1))
    print(json.dumps(comparisons, indent=1))
    print('audit pass' if ok else 'audit FAIL')


if __name__ == '__main__':
    main()
