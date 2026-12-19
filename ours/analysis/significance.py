import json, os, statistics as st
from math import comb

def load(version, model, method, task, seed):
    tag = "" if version == "orig" else "_fixtrue"
    folder = "results/e1" if version == "orig" else "results/e2"
    path = f"{folder}/explain_{model}_ml-100k_{method}_{task}{tag}_seed{seed}.json"
    if not os.path.exists(path):
        return None
    return {(seed, u["user_id"]): u for u in json.load(open(path))["per_user"]}

def mcnemar_p(b, c):
    """Exact two-sided McNemar test: is 'only TRACE solved it' vs 'only the other solved it' a fair coin?"""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)

print(f"{'version':<8}{'task':<9}{'model':<9}{'TRACE vs':<9}{'only TRACE':>11}{'only other':>11}{'p-value':>9}  "
      f"{'verdict':<18}{'both solved':>12}{'swaps TRACE':>12}{'swaps other':>12}")
for version in ["orig", "fixed"]:
    for task, tname in [("targeted_r2_50", "bring-in"), ("pushout_top50", "push-out")]:
        for model in ["sasrec", "bert4rec", "gru4rec"]:
            for other, oname in [("greedy", "Greedy"), ("ga", "GECE")]:
                t_all, o_all = {}, {}
                for seed in (42, 43, 44):
                    t, o = load(version, model, "beam", task, seed), load(version, model, other, task, seed)
                    if t and o:
                        t_all.update(t); o_all.update(o)
                keys = t_all.keys() & o_all.keys()
                if not keys:
                    continue
                b = sum(1 for k in keys if t_all[k].get("valid") and not o_all[k].get("valid"))
                c = sum(1 for k in keys if o_all[k].get("valid") and not t_all[k].get("valid"))
                p = mcnemar_p(b, c)
                verdict = "no real difference" if p >= 0.05 else ("TRACE better" if b > c else f"{oname} better")
                both = [k for k in keys if t_all[k].get("valid") and o_all[k].get("valid")]
                sw_t = st.mean(t_all[k]["edit_distance"] for k in both) if both else float("nan")
                sw_o = st.mean(o_all[k]["edit_distance"] for k in both) if both else float("nan")
                print(f"{version:<8}{tname:<9}{model:<9}{oname:<9}{b:>11}{c:>11}{p:>9.3g}  {verdict:<18}"
                      f"{len(both):>12}{sw_t:>12.2f}{sw_o:>12.2f}")
