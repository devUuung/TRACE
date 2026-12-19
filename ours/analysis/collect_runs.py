"""Collect per-run result files (explain_*.json) into one CSV, one row per run.
Usage: python ours/analysis/collect_runs.py FOLDER [FOLDER ...] --csv OUT.csv"""
import csv, glob, json, os, re, sys
from collections import Counter

PAT = re.compile(r'explain_(sasrec|bert4rec|gru4rec)_(.+?)_(beam|ga|greedy|random|gradient|heuristic|lxr)_'
                 r'(targeted_r\d+_\d+|pushout_top\d+)(?:_(.+?))?_seed(\d+)\.json$')
NAME = {'beam': 'TRACE', 'ga': 'GECE', 'greedy': 'Greedy', 'random': 'Random',
        'gradient': 'Gradient', 'heuristic': 'Heuristic', 'lxr': 'LXR'}

folders = [a for a in sys.argv[1:] if not a.startswith('--')]
out = sys.argv[sys.argv.index('--csv') + 1] if '--csv' in sys.argv else 'runs.csv'
folders = [f for f in folders if f != out]

rows, skipped = [], []
for folder in folders:
    for f in sorted(glob.glob(os.path.join(folder, 'explain_*.json'))):
        m = PAT.search(os.path.basename(f))
        if not m:
            skipped.append(f); continue
        model, ds, meth, task, tag, seed = m.groups()
        d = json.load(open(f))
        mt, pu = d.get('metrics', {}), d.get('per_user', [])
        hides = [u['hides_competitor'] for u in pu if 'hides_competitor' in u]
        rows.append(dict(folder=os.path.basename(os.path.normpath(folder)), tag=tag or '',
                         dataset=ds, model=model, task=task, method=NAME[meth], seed=int(seed),
                         users=len(pu), validity=mt.get('validity'), queries=mt.get('queries'),
                         hamming=mt.get('hamming_mean'), dnll=mt.get('delta_nll'),
                         time_s=mt.get('time_seconds'),
                         hides_comp=(sum(hides) / len(hides) if hides else '')))

with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

print(f"{len(rows)} runs -> {out}   ({len(skipped)} files skipped)")
for s in skipped[:10]:
    print('  skipped:', s)
groups = Counter((r['folder'], r['tag'], r['dataset'], r['task'], r['method']) for r in rows)
print(f"\n{'folder':13} {'tag':10} {'dataset':9} {'task':16} {'method':9} runs")
for k in sorted(groups):
    print(f"{k[0]:13} {k[1]:10} {k[2]:9} {k[3]:16} {k[4]:9} {groups[k]}")
