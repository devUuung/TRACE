import json, glob, os, re, statistics as st
names = {"beam": "TRACE", "ga": "GECE", "greedy": "Greedy"}
paper = {("sasrec", "GECE"): (.6469, .0692), ("sasrec", "TRACE"): (.1691, -.0249),
         ("bert4rec", "GECE"): (.2570, .2458), ("bert4rec", "TRACE"): (.0365, -.0355),
         ("gru4rec", "GECE"): (.4750, .1772), ("gru4rec", "TRACE"): (.1494, -.0354)}
runs = {}
for f in glob.glob("results/e1/explain_*_ml-100k_*_seed*.json"):
    m = re.match(r"explain_(\w+?)_ml-100k_(beam|ga|greedy)_(targeted_r2_50|pushout_top50)_seed(\d+)\.json", os.path.basename(f))
    if not m:
        continue
    model, method, task, seed = m.groups()
    d = json.load(open(f)); users, met = d["per_user"], d["metrics"]
    solved = [u for u in users if u.get("valid")]
    hid = sum(1 for u in solved if u.get("top_k_cfs") and u["constraint_item"] in u["top_k_cfs"][0]["seq"])
    key = ("bring-in" if task.startswith("targeted") else "push-out", model, names[method])
    runs.setdefault(key, []).append(dict(valid=100 * len(solved) / len(users), q=met.get("queries", 0),
                                         ham=met.get("hamming_mean") or 0, dnll=met.get("delta_nll") or 0,
                                         hid=hid, solved=len(solved)))
def ms(xs):
    return f"{st.mean(xs):.3f}±{st.stdev(xs):.3f}" if len(xs) > 1 else f"{xs[0]:.3f}"
print(f"{'task':<9}{'model':<9}{'method':<7}{'seeds':>6}{'valid%':>8}{'queries':>8}{'hamming':>8}{'dNLL mean±sd':>16}{'paper':>8}  inserts #1")
for key in sorted(runs):
    r = runs[key]; task, model, method = key
    p = paper.get((model, method))
    pv = "" if p is None else f"{p[0] if task == 'bring-in' else p[1]:.3f}"
    loop = f"{sum(x['hid'] for x in r)}/{sum(x['solved'] for x in r)}" if task == "push-out" and method != "Greedy" else "-"
    print(f"{task:<9}{model:<9}{method:<7}{len(r):>6}{st.mean(x['valid'] for x in r):>8.1f}"
          f"{st.mean(x['q'] for x in r):>8.0f}{st.mean(x['ham'] for x in r):>8.2f}"
          f"{ms([x['dnll'] for x in r]):>16}{pv:>8}  {loop}")
