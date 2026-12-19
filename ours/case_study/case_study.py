"""Case study: TRACE vs Greedy on ML-100K (bring-in, loophole fix on).

What it does
  1. Reads the saved result files of TRACE (beam) and Greedy for one model and seed.
  2. Keeps users that BOTH methods solved, and sorts them into identical /
     overlapping / different explanations.
  3. Samples cases with different explanations, split into near (rank 2-10) and
     far (rank 11-50) targets.
  4. Writes blind A/B case cards (Markdown for people, JSONL for an LLM judge),
     with the A/B key in a separate file.
  5. Computes four model-independent plausibility checks for every inserted movie
     of every matched user (not only the sampled cases):
       - taste fit       share of the user's own history that shares a genre with it
       - co-occurrence   lift: how much more often users who watched the user's
                         other movies also watched it, compared with chance
       - time feasible   was it released before the interaction it replaces?
       - popularity gap  distance (percentile points) between its popularity and
                         the user's usual popularity level
     Each check is reported next to a random-movie baseline.

Run from the fork root on Snellius (paths are the defaults of the fork):
  python ours/case_study/case_study.py --results results/matched_fix --model sasrec --seed 42 43 44 --out case_study_out

Needs: the two result files explain_<model>_ml-100k_{beam,greedy}_targeted_r2_50*_seed<seed>.json
(produced with explainer.forbid_constraint_items=true), data/processed/ml-100k/
{user_seqs,item2id,category_map,popular_items}.json and data/raw/ml-100k/{u.item,u.data}.
No model or GPU is needed.
"""
import argparse, csv, glob, json, math, os, random, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

GENRES = ['unknown', 'Action', 'Adventure', 'Animation', "Children's", 'Comedy', 'Crime',
          'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery',
          'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
METHODS = {'beam': 'TRACE', 'greedy': 'Greedy'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', default='results', help='folder with explain_*.json files (fix on)')
    p.add_argument('--processed', default='data/processed/ml-100k')
    p.add_argument('--raw', default='data/raw/ml-100k', help='folder with u.item and u.data')
    p.add_argument('--model', default='sasrec')
    p.add_argument('--seed', type=int, nargs='+', default=[42], help='seed(s) of the runs to read, e.g. --seed 42 43 44')
    p.add_argument('--n_near', type=int, default=15, help='cases with target rank 2-10')
    p.add_argument('--n_far', type=int, default=15, help='cases with target rank 11-50')
    p.add_argument('--near_max', type=int, default=10)
    p.add_argument('--recent', type=int, default=15, help='recent movies shown on a card')
    p.add_argument('--sample_seed', type=int, default=0, help='seed for sampling cases and A/B order')
    p.add_argument('--out', default='case_study_out')
    return p.parse_args()


# ── loading ──────────────────────────────────────────────────────────────────

def find_result(folder, model, method, seed):
    pat = re.compile(rf'explain_{model}_ml-100k_{method}_targeted_r2_50.*_seed{seed}\.json$')
    hits = [f for f in glob.glob(os.path.join(folder, '**', '*.json'), recursive=True) if pat.search(os.path.basename(f))]
    if len(hits) != 1:
        sys.exit(f'Expected exactly one {method} result file for {model}/seed {seed} in {folder}, found {len(hits)}: {hits}')
    return hits[0]


def edited_history(rec):
    """The explanation a method returned: the edited history, wherever the file stores it."""
    for key in ('cf_seq', 'counterfactual_seq'):
        if rec.get(key):
            return list(rec[key])
    cfs = rec.get('top_k_cfs') or []
    if cfs and cfs[0].get('seq'):
        return list(cfs[0]['seq'])
    return None


def load_items(raw_dir, item2id):
    """Processed item id -> title, year, release date, genres (from u.item)."""
    items = {}
    with open(os.path.join(raw_dir, 'u.item'), encoding='latin-1') as f:
        for line in f:
            parts = line.rstrip('\n').split('|')
            if len(parts) < 6:
                continue
            raw_id = parts[0]
            if raw_id not in item2id:
                continue
            title, date = parts[1], parts[2]
            try:
                release = datetime.strptime(date, '%d-%b-%Y').replace(tzinfo=timezone.utc)
            except ValueError:
                release = None
            genres = [GENRES[i] for i, flag in enumerate(parts[5:5 + len(GENRES)]) if flag == '1']
            items[item2id[raw_id]] = dict(title=title, release=release, genres=genres)
    return items


def load_timestamps(raw_dir, item2id_saved):
    """{processed user id: {processed item id: unix time}}, rebuilt exactly like data/preprocess.py
    (5-core filter, then ids by sorted raw id). Returns None if the rebuild does not match."""
    rows = []
    with open(os.path.join(raw_dir, 'u.data'), encoding='latin-1') as f:
        for line in f:
            u, i, _, t = line.split('\t')
            rows.append((int(u), int(i), int(t)))
    while True:  # iterative 5-core, users then items, as in five_core_filter
        n = len(rows)
        uc = Counter(r[0] for r in rows)
        rows = [r for r in rows if uc[r[0]] >= 5]
        ic = Counter(r[1] for r in rows)
        rows = [r for r in rows if ic[r[1]] >= 5]
        if len(rows) == n:
            break
    item2id = {it: k + 1 for k, it in enumerate(sorted({r[1] for r in rows}))}
    user2id = {us: k + 1 for k, us in enumerate(sorted({r[0] for r in rows}))}
    if {str(k): v for k, v in item2id.items()} != item2id_saved:
        print('WARNING: rebuilt item ids differ from item2id.json; the time check is skipped.')
        return None
    ts = defaultdict(dict)
    for u, i, t in rows:
        ts[user2id[u]][item2id[i]] = t
    return ts


# ── comparing explanations ──────────────────────────────────────────────────

def edits_of(original, edited):
    """[(position, replaced item, inserted item)] for every changed, non-padding position."""
    return [(p, o, e) for p, (o, e) in enumerate(zip(original, edited)) if o != e and e != 0]


def relation(edits_a, edits_b):
    a = {(p, e) for p, _, e in edits_a}
    b = {(p, e) for p, _, e in edits_b}
    if a == b:
        return 'identical'
    if {e for _, _, e in edits_a} & {e for _, _, e in edits_b} or a & b:
        return 'overlapping'
    return 'different'


# ── plausibility checks ─────────────────────────────────────────────────────

class Plausibility:
    def __init__(self, user_seqs, items, pop_list, timestamps):
        self.items, self.ts = items, timestamps
        self.watchers = defaultdict(set)
        for u, seq in user_seqs.items():
            for i in set(seq):
                self.watchers[i].add(u)
        self.n_users = len(user_seqs)
        self.pop_pct = {it: 100 * k / max(1, len(pop_list) - 1) for k, it in enumerate(pop_list)}
        self.all_items = list(pop_list)

    def genres(self, i):
        return set(self.items.get(i, {}).get('genres', [])) - {'unknown'}

    def taste_fit(self, item, history):
        g = self.genres(item)
        return sum(bool(g & self.genres(h)) for h in history) / len(history) if history and g else None

    def lift(self, item, history, user):
        """Mean over history movies h of P(item | h) / P(item), counted over the OTHER users."""
        wi = self.watchers[item] - {user}
        p_i = len(wi) / max(1, self.n_users - 1)
        if p_i == 0:
            return None
        vals = []
        for h in history:
            wh = self.watchers[h] - {user}
            if wh:
                vals.append((len(wi & wh) / len(wh)) / p_i)
        return sum(vals) / len(vals) if vals else None

    def time_ok(self, user, item, replaced):
        if self.ts is None:
            return None
        t = self.ts.get(user, {}).get(replaced)
        rel = self.items.get(item, {}).get('release')
        if t is None or rel is None:
            return None
        return rel.timestamp() <= t

    def pop_gap(self, item, history):
        pcts = sorted(self.pop_pct[h] for h in history if h in self.pop_pct)
        if not pcts or item not in self.pop_pct:
            return None
        median = pcts[len(pcts) // 2]
        return abs(self.pop_pct[item] - median)

    def check(self, user, history, item, replaced):
        return dict(taste_fit=self.taste_fit(item, history), cooc_lift=self.lift(item, history, user),
                    time_ok=self.time_ok(user, item, replaced), pop_gap=self.pop_gap(item, history))

    @staticmethod
    def duplicates(edits):
        """Inserted movies that appear more than once in one explanation (nobody rates a movie twice)."""
        c = Counter(e for _, _, e in edits)
        return {e for e, n in c.items() if n > 1}

    def random_baseline(self, user, history, replaced, rng, n=30):
        """The same checks for random movies the user has not watched (expected value of a random edit)."""
        seen = set(history) | {replaced}
        pool = [i for i in self.all_items if i not in seen]
        picks = rng.sample(pool, min(n, len(pool)))
        res = [self.check(user, history, i, replaced) for i in picks]
        return {k: mean([r[k] for r in res]) for k in ('taste_fit', 'cooc_lift', 'time_ok', 'pop_gap')}


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ── cards ────────────────────────────────────────────────────────────────────

def label(items, i):
    it = items.get(i)
    if not it:
        return f'item {i}'
    g = ', '.join(x for x in it['genres'] if x != 'unknown') or 'no genre'
    return f"{it['title']} [{g}]"


def describe(items, edits, history_len):
    lines = []
    for p, o, e in edits:
        ago = history_len - p  # 1 = most recent movie
        when = 'the most recent movie' if ago == 1 else f'watched {ago} movies ago'
        lines.append(f'replace "{label(items, o)}" ({when}) with "{label(items, e)}"')
    return lines


def genre_profile(items, history):
    c = Counter(g for h in history for g in items.get(h, {}).get('genres', []) if g != 'unknown')
    total = sum(c.values()) or 1
    return ', '.join(f'{g} {100 * n / total:.0f}%' for g, n in c.most_common(5))


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.sample_seed)

    user_seqs = {int(k): v for k, v in json.load(open(os.path.join(a.processed, 'user_seqs.json'))).items()}
    item2id = json.load(open(os.path.join(a.processed, 'item2id.json')))
    pop_list = json.load(open(os.path.join(a.processed, 'popular_items.json')))
    items = load_items(a.raw, item2id)
    timestamps = load_timestamps(a.raw, item2id)
    plaus = Plausibility(user_seqs, items, pop_list, timestamps)

    runs = {'TRACE': {}, 'Greedy': {}}
    for seed in a.seed:
        for method, name in METHODS.items():
            f = find_result(a.results, a.model, method, seed)
            recs = json.load(open(f))['per_user']
            runs[name].update({(seed, r['user_id']): r for r in recs})
            print(f'{name} seed {seed}: {f} ({len(recs)} users)')

    # users both methods solved, with the original history rebuilt as the evaluator does
    matched, missing = [], Counter()
    for seed, uid in sorted(set(runs['TRACE']) & set(runs['Greedy'])):
        rt, rg = runs['TRACE'][(seed, uid)], runs['Greedy'][(seed, uid)]
        if not (rt.get('valid') and rg.get('valid')):
            continue
        et, eg = edited_history(rt), edited_history(rg)
        if et is None or eg is None:
            missing['TRACE' if et is None else 'Greedy'] += 1
            continue
        L = len(et)
        seq = user_seqs[uid][:-1][-L:]
        original = [0] * (L - len(seq)) + list(seq)
        rc = rt.get('rank_constraint') or {}
        target = rc.get('target_item', rt.get('constraint_item'))
        forb = rc.get('forbidden_items')
        rank = len(forb) if forb else None  # forbidden = the target and every movie above it
        matched.append(dict(seed=seed, uid=uid, original=original, target=target, rank=rank, top1=rt.get('original_rec'),
                            edits={'TRACE': edits_of(original, et), 'Greedy': edits_of(original, eg)},
                            queries={'TRACE': rt.get('queries_used'), 'Greedy': rg.get('queries_used')}))
    if missing:
        print(f'WARNING: {sum(missing.values())} solved users have no saved edited history ({dict(missing)}).')
        if missing['Greedy'] and not matched:
            sys.exit('Greedy result files do not store the edited history. Apply greedy_save_cf.patch, '
                     'rerun Greedy for this model/seed (fix on), and run this script again.')
    for m in matched:
        m['relation'] = relation(m['edits']['TRACE'], m['edits']['Greedy'])
    rel_counts = Counter(m['relation'] for m in matched)
    print(f'Matched users (both solved): {len(matched)} -> {dict(rel_counts)}')

    # ── plausibility over all matched users ──
    rows = []
    for m in matched:
        history = [h for h in m['original'] if h != 0]
        for method in ('TRACE', 'Greedy'):
            dups = plaus.duplicates(m['edits'][method])
            for p, o, e in m['edits'][method]:
                kept = [h for h in history if h != o]
                chk = plaus.check(m['uid'], kept, e, o)
                base = plaus.random_baseline(m['uid'], kept, o, rng)
                rows.append(dict(seed=m['seed'], user_id=m['uid'], method=method, relation=m['relation'], target_rank=m['rank'],
                                 position_from_end=len(m['original']) - p, replaced=o, inserted=e,
                                 inserted_title=items.get(e, {}).get('title', ''),
                                 **chk, inserted_twice=e in dups, **{f'{k}_random': v for k, v in base.items()}))
    with open(os.path.join(a.out, 'plausibility_per_item.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['empty'])
        w.writeheader()
        w.writerows(rows)

    metrics = ['taste_fit', 'cooc_lift', 'time_ok', 'pop_gap']
    summary = []
    for method in ('TRACE', 'Greedy'):
        r = [x for x in rows if x['method'] == method]
        summary.append(dict(method=method, inserted_items=len(r),
                            **{k: mean([x[k] for x in r]) for k in metrics},
                            **{f'{k}_random': mean([x[f'{k}_random'] for x in r]) for k in metrics}))
    with open(os.path.join(a.out, 'plausibility_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print('\nPlausibility (mean per inserted movie; "rand" = random unwatched movie)')
    print(f"{'method':<8}{'items':>6}{'taste fit':>11}{'rand':>7}{'co-occ lift':>13}{'rand':>7}"
          f"{'time ok':>9}{'rand':>7}{'pop gap':>9}{'rand':>7}")
    fmt = lambda v, pct=False: '-' if v is None else (f'{100 * v:.0f}%' if pct else f'{v:.2f}')
    for s in summary:
        print(f"{s['method']:<8}{s['inserted_items']:>6}{fmt(s['taste_fit'], 1):>11}{fmt(s['taste_fit_random'], 1):>7}"
              f"{fmt(s['cooc_lift']):>13}{fmt(s['cooc_lift_random']):>7}{fmt(s['time_ok'], 1):>9}"
              f"{fmt(s['time_ok_random'], 1):>7}{fmt(s['pop_gap']):>9}{fmt(s['pop_gap_random']):>7}")

    # ── sample cases: different explanations, near and far targets ──
    diff = [m for m in matched if m['relation'] == 'different']
    near = [m for m in diff if m['rank'] is not None and m['rank'] <= a.near_max]
    far = [m for m in diff if m['rank'] is not None and m['rank'] > a.near_max]
    unknown = [m for m in diff if m['rank'] is None]
    if unknown:
        print(f'NOTE: {len(unknown)} cases have no saved target rank; they are sampled as "far".')
        far += unknown
    want = a.n_near + a.n_far
    n_near = min(a.n_near, len(near))
    n_far = min(len(far), want - n_near)          # fill up with far cases if near ones run out
    n_near = min(len(near), want - n_far)         # and the other way round
    def sample_unique(pool, k, taken):
        # at most one case per user, so a user drawn in several seeds is not judged twice
        out = []
        for m in rng.sample(pool, len(pool)):
            if len(out) == k:
                break
            if m['uid'] not in taken:
                taken.add(m['uid'])
                out.append(m)
        return out
    taken = set()
    picked = sample_unique(near, n_near, taken) + sample_unique(far, n_far, taken)
    if len(picked) < want:  # repeated users were skipped: fill up from whatever is left
        picked += sample_unique([m for m in near + far if m['uid'] not in taken], want - len(picked), taken)
    n_near_got = sum(m['rank'] is not None and m['rank'] <= a.near_max for m in picked)
    print(f'Cases: {n_near_got} near (rank 2-{a.near_max}) + {len(picked) - n_near_got} far '
          f'(one per user), out of {len(near)} near and {len(far)} far available.')
    rng.shuffle(picked)

    cards_md, cards_jsonl, key_rows, ann_items, ann_cases = [], [], [], [], []
    for n, m in enumerate(picked, 1):
        cid = f'C{n:02d}'
        order = ['TRACE', 'Greedy']
        rng.shuffle(order)
        history = [h for h in m['original'] if h != 0]
        recent = history[-a.recent:][::-1]
        expl = {lab: describe(items, m['edits'][meth], len(m['original'])) for lab, meth in zip('AB', order)}
        card = dict(case_id=cid,
                    recent_movies=[label(items, h) for h in recent],
                    genre_profile=genre_profile(items, history),
                    history_length=len(history),
                    current_top1=label(items, m['top1']),
                    target=label(items, m['target']),
                    target_rank=m['rank'],
                    explanation_A=expl['A'], explanation_B=expl['B'])
        cards_jsonl.append(card)
        key_rows.append(dict(case_id=cid, seed=m['seed'], user_id=m['uid'], A=order[0], B=order[1], target_rank=m['rank'],
                             edits_A=len(m['edits'][order[0]]), edits_B=len(m['edits'][order[1]])))
        md = [f'## Case {cid}', '',
              f"**This user's {len(recent)} most recent movies** (newest first, {len(history)} in the history the model sees):", '']
        md += [f'{k}. {t}' for k, t in enumerate(card['recent_movies'], 1)]
        md += ['', f"**Overall taste:** {card['genre_profile']}", '',
               f"**Goal:** the recommender's current #1 is \"{card['current_top1']}\". "
               f"Make it recommend \"{card['target']}\" as #1 instead"
               + (f" (it is now at #{m['rank']})." if m['rank'] else '.'), '']
        for lab in 'AB':
            md += [f'**Explanation {lab}:** had this user watched differently:']
            md += [f'- {line}' for line in expl[lab]]
            md += ['']
        cards_md.append('\n'.join(md))
        for lab, meth in zip('AB', order):
            for p, o, e in m['edits'][meth]:
                ann_items.append(dict(case_id=cid, explanation=lab, replaced=label(items, o), inserted=label(items, e),
                                      plausibility_1to5=''))
        ann_cases.append(dict(case_id=cid, relevance_A_B_tie='', simplicity_A_B_tie='', overall_A_B_tie='', notes=''))

    header = ('# Case cards: which explanation makes more sense?\n\n'
              'Each case shows a real user and two ways to change their history so that the recommender '
              'puts a chosen movie at #1. The two explanations come from different methods, in random order.\n\n'
              'Fill in `annotation_items.csv` (plausibility of each inserted movie, 1-5) and '
              '`annotation_cases.csv` (relevance, simplicity, overall: A, B or tie). '
              'Do not open `key.csv` until everyone has finished.\n\n'
              '**Plausibility, 1-5:** given this user\'s movies, how likely is it that they watched the inserted movie? '
              '1 = clearly out of character, 3 = could go either way, 5 = fits perfectly. '
              'If the same movie is inserted twice, rate each line; nobody rates a movie twice in this data.\n\n'
              '**Note on the goal:** the target movie was picked at random from the user\'s top 50, so it can be an odd '
              'choice for this user. Judge the explanations for the goal as given, not the goal itself.\n\n'
              '**Relevance:** which explanation makes more sense as a reason to recommend the target movie?\n\n'
              '**Simplicity:** which explanation is easier to understand?\n\n'
              '**Overall:** which explanation would you rather show to this user?\n\n---\n\n')
    open(os.path.join(a.out, 'cards.md'), 'w').write(header + '\n\n---\n\n'.join(cards_md) + '\n')
    with open(os.path.join(a.out, 'cards.jsonl'), 'w') as f:
        for c in cards_jsonl:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
    for name, data in (('key.csv', key_rows), ('annotation_items.csv', ann_items), ('annotation_cases.csv', ann_cases)):
        if data:
            with open(os.path.join(a.out, name), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
                w.writeheader()
                w.writerows(data)
    json.dump(dict(model=a.model, seed=a.seed, matched=len(matched), relations=dict(rel_counts),
                   near_available=len(near), far_available=len(far), cases=len(picked), sample_seed=a.sample_seed),
              open(os.path.join(a.out, 'run_info.json'), 'w'), indent=2)
    print(f'\nWrote {len(picked)} case cards and the plausibility files to {a.out}/')


if __name__ == '__main__':
    main()
