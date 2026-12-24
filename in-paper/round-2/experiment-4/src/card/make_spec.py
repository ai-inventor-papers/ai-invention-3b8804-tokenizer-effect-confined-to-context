"""Write the chart spec of the slide figure (card/figure.json) from results/contrasts.csv."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
con = pd.read_csv(ROOT / 'results' / 'contrasts.csv')
con = con[(con.smoother == 'KN') & (con.order == 2) & con.B.isin([20000, 50000])]
MARKS = [('G_optional', 'End sign may merge with letters'),
         ('G_separate', 'End sign kept separate'), ('G_fused', 'Last letter capitalised')]


def panel(corpus: str, title: str) -> dict:
    series = []
    for name, label in MARKS:
        d = con[(con.corpus == corpus) & (con.contrast == name)].sort_values('B')
        series.append(dict(label=label, values=[round(float(v), 3) for v in d['mean']],
                           errors=[round(float(v), 3) for v in (d.hi95 - d.lo95) / 2]))
    return dict(type='bar', title=title, categories=['20,000', '50,000'],
                xlabel='Piece sequences the model stores', ylabel='Unigram lead (bits/word)', ylim=[-0.12, 0.56], series=series)


spec = dict(type='panel', ncols=1, width_in=6.0, aspect='6:8', font_pt=15,
            panels=[panel('wikitext', 'Wikipedia text'), panel('gutenberg', 'Project Gutenberg books')])
(ROOT / 'card' / 'figure.json').write_text(json.dumps(spec, indent=1))
