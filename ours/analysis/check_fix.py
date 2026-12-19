import json, glob, os, re
names = {"beam": "TRACE", "ga": "GECE", "greedy": "Greedy"}
print(f"{'task':<9}{'method':<7}{'fix':<5}{'valid%':>7}{'queries':>8}{'hamming':>8}{'dNLL':>8}  {'uses forbidden':<15}hid competitor")
for f in sorted(glob.glob("results/fixtest/explain_*.json")):
    m = re.match(r"explain_sasrec_ml-100k_(beam|ga|greedy)_(targeted_r2_50|pushout_top50)_fix(false|true)_seed42\.json", os.path.basename(f))
    if not m:
        continue
    method, task, fix = m.groups()
    d = json.load(open(f)); users, met = d["per_user"], d["metrics"]
    solved = [u for u in users if u.get("valid")]
    bad = "-"
    if method != "greedy":
        n = 0
        for u in solved:
            forb = set(u["rank_constraint"].get("forbidden_items", []))
            cfs = u.get("top_k_cfs") or []
            if cfs and forb & set(cfs[0]["seq"]):
                n += 1
        bad = f"{n}/{len(solved)}"
    checked = [u for u in users if "hides_competitor" in u]
    hid = f"{sum(u['hides_competitor'] for u in checked)}/{len(checked)}" if task.startswith("targeted") else "-"
    print(f"{'bring-in' if task.startswith('targeted') else 'push-out':<9}{names[method]:<7}{'on' if fix == 'true' else 'off':<5}"
          f"{100 * len(solved) / len(users):>7.0f}{met.get('queries', 0):>8.0f}"
          f"{met.get('hamming_mean') or 0:>8.2f}{met.get('delta_nll') or 0:>8.3f}  {bad:<15}{hid}")
