"""Popularity check: do the judges rate well-known movies as more plausible?

For every inserted movie on the 30 cards, compares its plausibility score (LLM judge, mean of the
human annotators, and each annotator) with
  - popularity     the movie's popularity percentile in ML-100K (100 = most rated, 0 = least)
  - popularity gap the case-study check: distance to the user's usual popularity level (lower = closer)
using Spearman's rho with a two-sided permutation p-value. Also compares how popular the movies
are that TRACE and Greedy insert, on the cards and over all matched users.

  python ours/case_study/popularity_check.py --dir case_study_out \
      --responses case_study_out/judge_responses_v2_qwen2.5-14b-instruct.jsonl \
      --humans case_study_out/humans --popular data/processed/ml-100k/popular_items.json

Writes <dir>/popularity_check.csv. Python 3 standard library only.
"""
import argparse, csv, json, os, random, re, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import parse_response, read_sheet, spearman, to_score  # noqa: E402

PERMUTATIONS = 10000


def perm_p(x, y, rho, rng):
    """Two-sided permutation p-value for Spearman's rho (pairs with a missing value dropped)."""
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    xs, ys = [a for a, _ in pairs], [b for _, b in pairs]
    hits = 0
    for _ in range(PERMUTATIONS):
        rng.shuffle(ys)
        r = spearman(xs, ys)
        hits += r is not None and abs(r) >= abs(rho) - 1e-12
    return (hits + 1) / (PERMUTATIONS + 1), len(pairs)


def strip_genres(label):
    return re.sub(r'\s*\[[^\]]*\]\s*$', '', label).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', default='case_study_out')
    p.add_argument('--responses', required=True, help='LLM answers (judge_responses_v2_<model>.jsonl)')
    p.add_argument('--requests', default=None, help='defaults to <dir>/judge_requests_v2.jsonl')
    p.add_argument('--humans', default=None, help='folder with one subfolder per annotator')
    p.add_argument('--popular', default='data/processed/ml-100k/popular_items.json')
    a = p.parse_args()
    rng = random.Random(0)

    key = {r['case_id']: r for r in csv.DictReader(open(os.path.join(a.dir, 'key.csv')))}
    cards = {c['case_id']: c for c in map(json.loads, open(os.path.join(a.dir, 'cards.jsonl')))}
    pop_list = json.load(open(a.popular))
    popularity = {it: 100 - 100 * k / max(1, len(pop_list) - 1) for k, it in enumerate(pop_list)}

    # inserted movie title -> (item id, popularity gap), per seed/user/method
    per_item = defaultdict(dict)
    all_pop = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(a.dir, 'plausibility_per_item.csv'))):
        per_item[(r['seed'], r['user_id'], r['method'])][r['inserted_title']] = (int(r['inserted']), float(r['pop_gap']))
        all_pop[r['method']].append(popularity.get(int(r['inserted'])))

    # LLM plausibility scores per card line
    reqs = {q['request_id']: q for q in map(json.loads, open(a.requests or os.path.join(a.dir, 'judge_requests_v2.jsonl')))}
    llm = {}
    for line in open(a.responses):
        r = json.loads(line)
        q = reqs.get(r['request_id'])
        if not q or q['kind'] != 'point':
            continue
        parsed = parse_response(r.get('response', '')) or {}
        pl = parsed.get('plausibility') if isinstance(parsed.get('plausibility'), dict) else {}
        llm[(q['case_id'], q['label'])] = [to_score(pl.get(f'M{k}')) for k in range(1, q['n_items'] + 1)]

    # human plausibility scores per card line (same order as the card)
    humans = {}
    if a.humans and os.path.isdir(a.humans):
        for name in sorted(os.listdir(a.humans)):
            f = os.path.join(a.humans, name, 'annotation_items.csv')
            if os.path.exists(f):
                h = defaultdict(list)
                for r in read_sheet(f):
                    h[(r['case_id'], r['explanation'])].append(
                        to_score(str(r.get('plausibility_1to5', '')).replace(',', '.')))
                humans[name] = h

    rows, missing = [], 0
    for cid, k in key.items():
        for lab in 'AB':
            method = k[lab]
            lookup = per_item[(k['seed'], k['user_id'], method)]
            for i, line in enumerate(cards[cid][f'explanation_{lab}']):
                m = re.search(r'with "(.*)"$', line)
                title = strip_genres(m.group(1)) if m else ''
                item, gap = lookup.get(title, (None, None))
                missing += item is None
                hs = {n: (h[(cid, lab)][i] if i < len(h[(cid, lab)]) else None) for n, h in humans.items()}
                vals = [v for v in hs.values() if v is not None]
                ls = llm.get((cid, lab)) or []
                rows.append(dict(case_id=cid, method=method, title=title,
                                 popularity=popularity.get(item), pop_gap=gap,
                                 llm=ls[i] if i < len(ls) else None,
                                 human_mean=sum(vals) / len(vals) if vals else None, **hs))
    print(f'{len(rows)} inserted movies on {len(key)} cards'
          + (f' ({missing} could not be matched to the per-item file)' if missing else ''))

    report = []
    judges = ['llm', 'human_mean'] + list(humans)
    for j in judges:
        for measure in ('popularity', 'pop_gap'):
            x, y = [r[j] for r in rows], [r[measure] for r in rows]
            rho = spearman(x, y)
            pval, n = perm_p(x, y, rho, rng) if rho is not None else (None, 0)
            report.append(dict(judge=j, measure=measure, n=n, rho=rho, p=pval))
    print('\nPlausibility score vs popularity (Spearman rho, permutation p)')
    for r in report:
        rho = '-' if r['rho'] is None else f"{r['rho']:+.2f}"
        pv = '-' if r['p'] is None else f"{r['p']:.3f}"
        print(f"  {r['judge']:<13}{r['measure']:<11} n={r['n']:<4} rho {rho}  p {pv}")

    # does the LLM still agree with the humans once popularity is taken out? (partial Spearman)
    full = [r for r in rows if None not in (r['llm'], r['human_mean'], r['popularity'])]
    if len(full) > 3:
        x, y, z = ([r[k] for r in full] for k in ('llm', 'human_mean', 'popularity'))
        rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
        part = (rxy - rxz * ryz) / ((1 - rxz ** 2) * (1 - ryz ** 2)) ** 0.5
        print(f'\nLLM vs human mean: rho {rxy:+.2f}; with popularity held fixed (partial): {part:+.2f}  (n={len(full)})')
        report.append(dict(judge='llm vs human_mean', measure='spearman', n=len(full), rho=rxy, p=''))
        report.append(dict(judge='llm vs human_mean', measure='partial spearman, popularity fixed', n=len(full), rho=part, p=''))

    def mean(v):
        v = [x for x in v if x is not None]
        return round(sum(v) / len(v), 1) if v else None
    print('\nHow popular are the inserted movies? (mean popularity percentile, 100 = most rated)')
    for m in ('TRACE', 'Greedy'):
        cards_m = mean([r['popularity'] for r in rows if r['method'] == m])
        all_m = mean(all_pop[m])
        print(f'  {m:<7} on the 30 cards {cards_m}   over all matched users {all_m} (n={len(all_pop[m])})')
        report.append(dict(judge=m, measure='mean popularity of inserted movies (cards)', n='', rho=cards_m, p=''))
        report.append(dict(judge=m, measure='mean popularity of inserted movies (all matched)', n=len(all_pop[m]), rho=all_m, p=''))

    out = os.path.join(a.dir, 'popularity_check.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['judge', 'measure', 'n', 'rho', 'p'])
        w.writeheader()
        w.writerows(report)
    print(f'\nSaved {out}')


if __name__ == '__main__':
    main()
