"""Metrics beyond dNLL for ML-100K: genre match, popularity and time per user.
Reads results/matched_orig and results/matched_fix (TRACE, GECE, Greedy) plus the
genre and popularity files from preprocessing. CPU only, no model needed."""
import json, glob, os, re, statistics as st

DATA = "data/processed/ml-100k"
FOLDERS = {"orig": "results/matched_orig", "fixed": "results/matched_fix"}
NAMES = {"beam": "TRACE", "ga": "GECE", "greedy": "Greedy"}

user_seqs = {int(k): v for k, v in json.load(open(f"{DATA}/user_seqs.json")).items()}
cats = {int(k): set(v) for k, v in json.load(open(f"{DATA}/category_map.json")).items()}
pop_list = json.load(open(f"{DATA}/popular_items.json"))
pop_pct = {item: 100 * i / (len(pop_list) - 1) for i, item in enumerate(pop_list)}  # 0 = most popular
all_items = list(pop_list)

def shares_genre(a, b):
    return bool(cats.get(a, set()) & cats.get(b, set()))

random_match_cache = {}
def random_match(item):
    """Chance that a random movie shares at least one genre with `item` (the 'random' reference)."""
    if item not in random_match_cache:
        random_match_cache[item] = sum(shares_genre(x, item) for x in all_items if x != item) / (len(all_items) - 1)
    return random_match_cache[item]

def original_input(uid, length):
    """Rebuild the history the method started from, exactly as the evaluator does."""
    seq = user_seqs[uid][:-1][-length:]
    return [0] * (length - len(seq)) + list(seq)

def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None

pat = re.compile(r"explain_(\w+?)_ml-100k_(beam|ga|greedy)_(targeted_r2_50|pushout_top50)_seed(\d+)\.json")
rows = {}
for version, folder in FOLDERS.items():
    for f in glob.glob(f"{folder}/explain_*_ml-100k_*_seed*.json"):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        model, method, task, seed = m.groups()
        d = json.load(open(f))
        users = d["per_user"]
        r = rows.setdefault((version, "bring-in" if task.startswith("targeted") else "push-out", model, NAMES[method]),
                            dict(seeds=0, solved=0, tgt=[], tgt_rand=[], swap=[], swap_rand=[], pop=[], sec=[]))
        r["seeds"] += 1
        r["sec"].append(d["metrics"].get("time_seconds", 0) / max(1, len(users)))
        for u in users:
            cfs = u.get("top_k_cfs") or []
            if not u.get("valid") or not cfs:
                continue
            cf = cfs[0]["seq"]
            orig = original_input(u["user_id"], len(cf))
            orig_set, cf_set = set(orig), set(cf)
            target = u["constraint_item"]
            inserted = [x for x in dict.fromkeys(cf) if x != 0 and x not in orig_set]
            swaps = [(o, c) for o, c in zip(orig, cf)
                     if o != c and o != 0 and c != 0 and c not in orig_set and o not in cf_set]
            r["solved"] += 1
            if inserted:
                r["tgt"].append(mean([shares_genre(x, target) for x in inserted]))
                r["tgt_rand"].append(random_match(target))
                r["pop"].append(mean([pop_pct[x] for x in inserted]))
            if swaps:
                r["swap"].append(mean([shares_genre(c, o) for o, c in swaps]))
                r["swap_rand"].append(mean([random_match(o) for o, _ in swaps]))

def pct(x):
    return f"{100 * x:.0f}%" if x is not None else "-"

print(f"{'version':<8}{'task':<9}{'model':<9}{'method':<7}{'seeds':>6}{'solved':>7}"
      f"{'target genre':>14}{'(random)':>9}{'swap genre':>12}{'(random)':>9}{'popularity':>12}{'sec/user':>10}")
for key in sorted(rows, key=lambda k: (k[0] != "orig", k[1], k[2], k[3])):
    version, task, model, method = key
    r = rows[key]
    popv = mean(r["pop"])
    print(f"{version:<8}{task:<9}{model:<9}{method:<7}{r['seeds']:>6}{r['solved']:>7}"
          f"{pct(mean(r['tgt'])):>14}{pct(mean(r['tgt_rand'])):>9}{pct(mean(r['swap'])):>12}{pct(mean(r['swap_rand'])):>9}"
          f"{(f'{popv:.0f}' if popv is not None else '-'):>12}{mean(r['sec']):>10.2f}")
