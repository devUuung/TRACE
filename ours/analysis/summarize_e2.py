import json, glob, os, re, statistics as st
names = {"beam": "TRACE", "ga": "GECE", "greedy": "Greedy"}
pat = re.compile(r"explain_(\w+?)_ml-100k_(beam|ga|greedy)_(targeted_r2_50|pushout_top50)(?:_(fixtrue|fixfalse))?_seed(\d+)\.json")
runs = {}
for folder in ["results/e1", "results/e2"]:
    for f in glob.glob(f"{folder}/explain_*_ml-100k_*.json"):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        model, method, task, tag, seed = m.groups()
        version = "fixed" if tag == "fixtrue" else "orig"
        if version == "orig" and folder.endswith("e2"):
            version = "orig_ref"          # TRACE bring-in, original code, measured by the referee
        d = json.load(open(f)); users, met = d["per_user"], d["metrics"]
        solved = [u for u in users if u.get("valid")]
        cheat = sum(1 for u in solved if u.get("top_k_cfs") and u["constraint_item"] in u["top_k_cfs"][0]["seq"])
        checked = [u for u in users if "hides_competitor" in u]
        key = ("bring-in" if task.startswith("targeted") else "push-out", model, names[method])
        runs.setdefault(key, {}).setdefault(version, []).append(dict(
            valid=100 * len(solved) / len(users), q=met.get("queries", 0), ham=met.get("hamming_mean") or 0,
            dnll=met.get("delta_nll") or 0, cheat=cheat, solved=len(solved),
            hid=sum(u["hides_competitor"] for u in checked), checked=len(checked)))
def avg(r, k, fmt):
    return format(st.mean(x[k] for x in r), fmt) if r else "?"
def frac(r, a, b):
    return f"{sum(x[a] for x in r)}/{sum(x[b] for x in r)}" if r else "?"
print(f"{'task':<9}{'model':<9}{'method':<7}{'seeds':>6}{'valid% orig>fix':>17}{'queries orig>fix':>18}"
      f"{'hamming orig>fix':>18}{'dNLL orig>fix':>16}  {'cheat (orig)':<14}caught (fix)")
for key in sorted(runs):
    task, model, method = key
    o, fx, oref = runs[key].get("orig", []), runs[key].get("fixed", []), runs[key].get("orig_ref", [])
    if task == "push-out":
        cheat = frac(o, "cheat", "solved") if method != "Greedy" else "-"
        caught = "-"
    else:
        cheat = frac(oref, "hid", "checked") if oref else "-"
        caught = frac(fx, "hid", "checked")
    print(f"{task:<9}{model:<9}{method:<7}{len(o)}/{len(fx):<4}"
          f"{avg(o,'valid','.1f'):>9}>{avg(fx,'valid','.1f'):<6}{avg(o,'q','.0f'):>10}>{avg(fx,'q','.0f'):<6}"
          f"{avg(o,'ham','.2f'):>11}>{avg(fx,'ham','.2f'):<6}{avg(o,'dnll','.3f'):>9}>{avg(fx,'dnll','.3f'):<6}  {cheat:<14}{caught}")
