"""LLM-as-judge for the case cards, and agreement with the human labels.

Design (v2). The first version asked "A or B?" for everything and a 7B model picked whichever
explanation came first in almost every case. So now:
  * each explanation is judged ON ITS OWN (one prompt per explanation): a 1-5 plausibility score
    for every inserted movie, numbered M1, M2, ... so the counts cannot go wrong, plus a 1-5
    relevance and a 1-5 simplicity score. Relevance / simplicity verdicts come from comparing the
    two scores, so the order of presentation plays no role;
  * only the overall preference is asked side by side, in both orders; a verdict that flips with
    the order counts as a tie.

  python ours/case_study/judge.py build --cards case_study_out/cards.jsonl --out case_study_out/judge_requests_v2.jsonl
      4 prompts per case (2 single-explanation prompts + overall in 2 orders).

  python ours/case_study/judge.py score --dir case_study_out --responses case_study_out/judge_responses_v2.jsonl \
                        [--requests case_study_out/judge_requests_v2.jsonl] [--humans case_study_out/humans]
      Combines the answers, reports parse failures and order flips, TRACE vs Greedy, and (with
      --humans: one subfolder per annotator with their two CSVs) agreement with people.
"""
import argparse, csv, json, os, re, sys
from collections import Counter, defaultdict

CONTEXT = """USER
Most recent movies (newest first, {history_length} in the history the model sees):
{recent}
Overall taste (genre shares): {genre_profile}

GOAL
The recommender's current #1 is "{current_top1}". The change should make it recommend
"{target}" at #1 instead{rank_note}. This target was picked at random from the user's
top 50, so it may be an odd choice for them: judge the explanation for this goal, not the goal."""

POINT = """You are judging ONE explanation produced for a movie recommender system.

A recommender looked at a user's viewing history and recommended a movie. We asked: what small
change to the history would make the recommender put a different, chosen movie at #1?

{context}

EXPLANATION: had this user watched differently:
{items}

QUESTIONS
1. Plausibility, for EACH numbered line: how likely is it that THIS user watched the inserted
   movie (the one after "with"), given their movies? 1 = clearly out of character,
   3 = could go either way, 5 = fits perfectly. Judge the user's taste, not the movie's fame.
2. Relevance: how well does this change explain why the recommender would now put "{target}"
   at #1? 1 = not at all, 3 = partly, 5 = clearly (the inserted movies are closely related to it).
3. Simplicity: how easy is this explanation to understand for the user? 1 = confusing, 5 = very clear.

Answer with JSON only, with exactly these keys:
{skeleton}"""

PAIR = """You are comparing two explanations produced for a movie recommender system.

A recommender looked at a user's viewing history and recommended a movie. We asked: what small
change to the history would make the recommender put a different, chosen movie at #1? Two
methods each proposed such a change.

{context}

EXPLANATION A: had this user watched differently:
{expl_A}

EXPLANATION B: had this user watched differently:
{expl_B}

QUESTION
Which explanation would you rather show to this user, as a believable and useful reason for the
recommendation? Do not prefer an explanation because of where it appears. Answer A, B or tie.

Answer with JSON only: {{"overall": "A|B|tie", "reason": "<one sentence>"}}"""

CRITERIA = ['relevance', 'simplicity', 'overall']


def context(c):
    return CONTEXT.format(history_length=c['history_length'],
                          recent='\n'.join(f'{k}. {t}' for k, t in enumerate(c['recent_movies'], 1)),
                          genre_profile=c['genre_profile'], current_top1=c['current_top1'], target=c['target'],
                          rank_note=f" (it is now at #{c['target_rank']})" if c.get('target_rank') else '')


def build(args):
    n = 0
    with open(args.out, 'w') as out:
        for line in open(args.cards):
            c = json.loads(line)
            ctx = context(c)
            for lab in 'AB':
                lines = c[f'explanation_{lab}']
                ids = [f'M{k}' for k in range(1, len(lines) + 1)]
                skeleton = ('{"plausibility": {' + ', '.join(f'"{i}": <1-5>' for i in ids) +
                            '}, "relevance": <1-5>, "simplicity": <1-5>, "reason": "<one sentence>"}')
                prompt = POINT.format(context=ctx, target=c['target'], skeleton=skeleton,
                                      items='\n'.join(f'[{i}] {x}' for i, x in zip(ids, lines)))
                out.write(json.dumps(dict(request_id=f"{c['case_id']}_P{lab}", case_id=c['case_id'], kind='point',
                                          label=lab, n_items=len(lines), prompt=prompt), ensure_ascii=False) + '\n')
                n += 1
            for order in ('AB', 'BA'):
                first, second = ('A', 'B') if order == 'AB' else ('B', 'A')
                prompt = PAIR.format(context=ctx, expl_A='\n'.join(f'- {x}' for x in c[f'explanation_{first}']),
                                     expl_B='\n'.join(f'- {x}' for x in c[f'explanation_{second}']))
                out.write(json.dumps(dict(request_id=f"{c['case_id']}_O{order}", case_id=c['case_id'], kind='pair',
                                          order=order, prompt=prompt), ensure_ascii=False) + '\n')
                n += 1
    print(f'Wrote {n} prompts to {args.out}')


def parse_response(text):
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def unswap(v):
    return {'A': 'B', 'B': 'A'}.get(v, v)


def norm(v):
    v = (v or '').strip().lower()
    return {'a': 'A', 'b': 'B', 'tie': 'tie'}.get(v)


def kappa(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a and b]
    if not pairs:
        return None, 0
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    cx, cy = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(cx[k] * cy[k] for k in set(cx) | set(cy)) / n ** 2
    return ((po - pe) / (1 - pe) if pe < 1 else None), n  # None: no variation, kappa undefined


def spearman(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return None
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks([a for a, _ in pairs]), ranks([b for _, b in pairs])
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (sx * sy) if sx and sy else None


def read_sheet(path):
    """Read an annotator's CSV, whether saved by Excel (semicolons, BOM) or by Google Sheets (commas)."""
    text = open(path, encoding='utf-8-sig', errors='replace').read()
    try:
        dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=',;\t')
    except csv.Error:
        dialect = csv.excel
    return list(csv.DictReader(text.splitlines(), dialect=dialect))


def to_score(v):
    try:
        x = float(v)
        return x if 1 <= x <= 5 else None
    except (TypeError, ValueError):
        return None


def compare(a, b):
    if a is None or b is None:
        return None
    return 'A' if a > b else 'B' if b > a else 'tie'


def score(args):
    d = args.dir
    key = {r['case_id']: r for r in csv.DictReader(open(os.path.join(d, 'key.csv')))}
    req_path = args.requests or os.path.join(d, 'judge_requests_v2.jsonl')
    reqs = {json.loads(l)['request_id']: json.loads(l) for l in open(req_path)}

    point = defaultdict(dict)      # case -> label -> {plaus: [..], relevance, simplicity}
    pair = defaultdict(dict)       # case -> order -> verdict (in card labels)
    bad, wrong_count = [], 0
    for line in open(args.responses):
        r = json.loads(line)
        q = reqs.get(r['request_id'])
        parsed = parse_response(r.get('response', '')) if q else None
        if not q or not isinstance(parsed, dict):
            bad.append(r['request_id'])
            continue
        if q['kind'] == 'point':
            pl = parsed.get('plausibility') or {}
            pl = pl if isinstance(pl, dict) else {}
            scores = [to_score(pl.get(f'M{k}')) for k in range(1, q['n_items'] + 1)]
            wrong_count += len(pl) != q['n_items']
            point[q['case_id']][q['label']] = dict(plaus=scores, relevance=to_score(parsed.get('relevance')),
                                                   simplicity=to_score(parsed.get('simplicity')))
        else:
            v = norm(parsed.get('overall'))
            pair[q['case_id']][q['order']] = unswap(v) if q['order'] == 'BA' else v
    print(f'Parsed {sum(len(v) for v in point.values())} single-explanation and '
          f'{sum(len(v) for v in pair.values())} side-by-side answers.'
          + (f' Unusable: {len(bad)} ({", ".join(bad[:6])}{"..." if len(bad) > 6 else ""}).' if bad else '')
          + (f' {wrong_count} answers had the wrong number of plausibility scores.' if wrong_count else ''))

    llm = {}
    flips = 0
    for cid in key:
        v = {}
        pa, pb = point[cid].get('A', {}), point[cid].get('B', {})
        for c in ('relevance', 'simplicity'):
            v[c] = compare(pa.get(c), pb.get(c))
            v[f'{c}_scores'] = (pa.get(c), pb.get(c))
        o = pair[cid]
        if 'AB' in o and 'BA' in o:
            v['overall'] = o['AB'] if o['AB'] == o['BA'] else 'tie'
            flips += o['AB'] != o['BA']
        else:
            v['overall'] = None
        v['plaus'] = {'A': pa.get('plaus'), 'B': pb.get('plaus')}
        llm[cid] = v
    n_pairs = sum(1 for cid in key if 'AB' in pair[cid] and 'BA' in pair[cid])
    print(f'Side-by-side "overall": {flips} of {n_pairs} verdicts flipped when A and B were swapped (counted as tie).')

    # humans
    humans = {}
    if args.humans and os.path.isdir(args.humans):
        for name in sorted(os.listdir(args.humans)):
            hd = os.path.join(args.humans, name)
            fc, fi = os.path.join(hd, 'annotation_cases.csv'), os.path.join(hd, 'annotation_items.csv')
            if not (os.path.exists(fc) and os.path.exists(fi)):
                continue
            cases = {r['case_id']: {c: norm(r.get(f'{c}_A_B_tie')) for c in CRITERIA} for r in read_sheet(fc)}
            plaus = defaultdict(lambda: defaultdict(list))
            for r in read_sheet(fi):
                plaus[r['case_id']][r['explanation']].append(to_score(str(r.get('plausibility_1to5', '')).replace(',', '.')))
            humans[name] = dict(cases=cases, plaus=plaus)
    print(f'Annotators found: {list(humans) or "none"}')

    majority = {}
    for cid in key:
        majority[cid] = {}
        for c in CRITERIA:
            votes = Counter(h['cases'].get(cid, {}).get(c) for h in humans.values())
            votes.pop(None, None)
            top = votes.most_common(2)
            majority[cid][c] = top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else ('tie' if votes else None)

    report = []
    names = list(humans)
    for c in CRITERIA:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                k, n = kappa([humans[names[i]]['cases'].get(cid, {}).get(c) for cid in key],
                             [humans[names[j]]['cases'].get(cid, {}).get(c) for cid in key])
                report.append(dict(comparison=f'{names[i]} vs {names[j]}', criterion=c, n=n, value=k))
        if humans:
            k, n = kappa([llm[cid].get(c) for cid in key], [majority[cid][c] for cid in key])
            report.append(dict(comparison='LLM vs human majority', criterion=c, n=n, value=k))
    if humans:  # plausibility per inserted movie: LLM vs mean human score
        lx, hy = [], []
        for cid in key:
            for lab in 'AB':
                ls = llm[cid]['plaus'].get(lab) or []
                hs = [h['plaus'].get(cid, {}).get(lab, []) for h in humans.values()]
                for k in range(len(ls)):
                    vals = [s[k] for s in hs if k < len(s) and s[k] is not None]
                    lx.append(ls[k])
                    hy.append(sum(vals) / len(vals) if vals else None)
        report.append(dict(comparison='LLM vs humans (Spearman, per movie)', criterion='plausibility',
                           n=sum(a is not None and b is not None for a, b in zip(lx, hy)), value=spearman(lx, hy)))
    if report:
        print("\nAgreement (Cohen's kappa; Spearman for plausibility)")
        for r in report:
            v = '-' if r['value'] is None else f"{r['value']:.2f}"
            print(f"  {r['comparison']:<36}{r['criterion']:<13} n={r['n']:<4} {v}")

    def method(cid, lab):
        return key[cid][lab] if lab in ('A', 'B') else 'tie'

    results = []
    sources = [('LLM', llm)] + ([('Humans (majority)', majority)] if humans else [])
    for source, verdicts in sources:
        for c in CRITERIA:
            cnt = Counter(method(cid, verdicts[cid].get(c)) for cid in key if verdicts[cid].get(c))
            results.append(dict(judge=source, criterion=c, TRACE=cnt['TRACE'], Greedy=cnt['Greedy'], tie=cnt['tie']))
        means = {}
        for m in ('TRACE', 'Greedy'):
            vals = []
            for cid in key:
                lab = 'A' if key[cid]['A'] == m else 'B'
                if source == 'LLM':
                    vals += [s for s in (llm[cid]['plaus'].get(lab) or []) if s is not None]
                else:
                    vals += [s for h in humans.values() for s in h['plaus'].get(cid, {}).get(lab, []) if s is not None]
            means[m] = round(sum(vals) / len(vals), 2) if vals else None
        results.append(dict(judge=source, criterion='plausibility (mean 1-5)', TRACE=means['TRACE'], Greedy=means['Greedy'], tie=''))
    for c in ('relevance', 'simplicity'):  # LLM mean 1-5 scores per method
        means = {}
        for m in ('TRACE', 'Greedy'):
            vals = [llm[cid][f'{c}_scores'][0 if key[cid]['A'] == m else 1] for cid in key]
            vals = [x for x in vals if x is not None]
            means[m] = round(sum(vals) / len(vals), 2) if vals else None
        results.append(dict(judge='LLM', criterion=f'{c} (mean 1-5)', TRACE=means['TRACE'], Greedy=means['Greedy'], tie=''))

    print('\nTRACE vs Greedy (cases won, or mean score)')
    for r in results:
        tie = f"  tie {r['tie']}" if r['tie'] != '' else ''
        print(f"  {r['judge']:<18}{r['criterion']:<26}TRACE {r['TRACE']}  Greedy {r['Greedy']}{tie}")
    tag = f'_{args.tag}' if getattr(args, 'tag', None) else ''
    for name, rows in ((f'agreement{tag}.csv', report), (f'trace_vs_greedy{tag}.csv', results)):
        if rows:
            with open(os.path.join(d, name), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    print(f'\nSaved {f"agreement{tag}.csv and " if report else ""}trace_vs_greedy{tag}.csv in {d}/')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--cards', required=True)
    b.add_argument('--out', required=True)
    s = sub.add_parser('score')
    s.add_argument('--dir', required=True, help='case_study_out folder (key.csv, cards.jsonl)')
    s.add_argument('--responses', required=True)
    s.add_argument('--requests', default=None, help='defaults to <dir>/judge_requests_v2.jsonl')
    s.add_argument('--humans', default=None)
    s.add_argument('--tag', default=None, help='suffix for the output files, e.g. the judge model name')
    a = p.parse_args()
    build(a) if a.cmd == 'build' else score(a)


if __name__ == '__main__':
    main()
