"""Confidence intervals for the plausibility checks (reads plausibility_per_item.csv).

  python ours/case_study/plausibility_stats.py case_study_out/plausibility_per_item.csv

1. Each method against its own random baseline (item minus random), CI by resampling users.
2. TRACE vs Greedy on the same users (per-user mean per method), paired bootstrap.
3. The same comparison for near (rank <= 10) and far targets.
4. Where edits land, and explanations that insert the same movie twice.
Needs pandas and numpy.
"""
import sys
import numpy as np
import pandas as pd

B = 2000
rng = np.random.default_rng(0)
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'case_study_out/plausibility_per_item.csv')
for c in ('time_ok', 'inserted_twice'):
    if c in d:
        d[c] = d[c].map({True: 1.0, False: 0.0, 'True': 1.0, 'False': 0.0})
d['uid'] = d.seed.astype(str) + '_' + d.user_id.astype(str)
M = ['taste_fit', 'cooc_lift', 'pop_gap', 'time_ok']


def ci(boots, est):
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = max(2 * min((boots <= 0).mean(), (boots >= 0).mean()), 1 / B)
    return f'{est:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p~{p:.4f}'


print('1) Method minus random movie (users resampled)')
for m in ('TRACE', 'Greedy'):
    x = d[d.method == m]
    for k in M:
        diff = (x[k] - x[f'{k}_random']).rename('diff')
        g = pd.concat([x.uid, diff], axis=1).dropna().groupby('uid')['diff'].agg(['sum', 'count'])
        s, c = g['sum'].values, g['count'].values
        idx = rng.integers(0, len(g), (B, len(g)))
        print(f'  {m:<7}{k:<10}{ci(s[idx].sum(1) / c[idx].sum(1), s.sum() / c.sum())}')


def paired(sub, k):
    pu = sub.groupby(['uid', 'method'])[k].mean().unstack('method')
    diff = (pu['TRACE'] - pu['Greedy']).dropna().values
    return diff, diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1)


print('\n2) TRACE minus Greedy, same users')
for k in M:
    diff, boots = paired(d, k)
    print(f'  {k:<10}n={len(diff)}  {ci(boots, diff.mean())}')

print('\n3) TRACE minus Greedy, near (rank <= 10) vs far targets')
for name, sub in (('near', d[d.target_rank <= 10]), ('far', d[d.target_rank > 10])):
    for k in ('taste_fit', 'cooc_lift', 'pop_gap'):
        diff, boots = paired(sub, k)
        print(f'  {name:<5}{k:<10}n={len(diff)}  {ci(boots, diff.mean())}')

print('\n4) Where edits land')
for m in ('TRACE', 'Greedy'):
    x = d[d.method == m]
    per = x.groupby('uid')
    twice = per['inserted_twice'].max().mean() if 'inserted_twice' in x else per.inserted.apply(lambda s: s.duplicated().any()).mean()
    print(f'  {m:<7}edits per explanation {per.size().mean():.2f} | most recent movie {100 * (x.position_from_end == 1).mean():.0f}% '
          f'| within last 5 {100 * (x.position_from_end <= 5).mean():.0f}% | not yet released {int((x.time_ok == 0).sum())} '
          f'| explanations inserting a movie twice {100 * twice:.1f}%')
