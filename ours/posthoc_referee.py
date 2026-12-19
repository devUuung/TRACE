# Post-hoc referee: apply the evaluator's _hides_competitor to saved ORIGINAL-code bring-in results.
import json, glob, os, re, sys
sys.path.insert(0, os.getcwd())
import torch
from data.datasets import load_dataset
from models.trainer import load_trained_model
from evaluation.evaluator import _hides_competitor

folder, only = sys.argv[1], set(sys.argv[2:])
device = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = {"beam": "TRACE", "ga": "GECE", "greedy": "Greedy"}
pat = re.compile(r"explain_(\w+?)_(ml-100k|ml-1m|steam|beauty|sports)_(beam|ga|greedy)"
                 r"_targeted_r2_50(_[\w-]+?)?_seed(\d+)\.json")
groups = {}
for f in sorted(glob.glob(f"{folder}/**/explain_*_targeted_*.json", recursive=True)):
    m = pat.match(os.path.basename(f))
    if m and (not only or m.group(2) in only):
        groups.setdefault((m.group(2), m.group(1)), []).append((m.group(3), m.group(4) or "", f))

print("device", device)
for (dataset, model_name), files in sorted(groups.items()):
    ckpt = f"checkpoints/{model_name}_{dataset}.pt"
    if not os.path.exists(ckpt):
        print("missing", ckpt)
        continue
    model = load_trained_model(ckpt, device=device)
    model.eval()
    user_seqs, _ = load_dataset("data/processed", dataset)
    stats = {}
    for method, tag, f in files:
        s = stats.setdefault((method, tag), [0, 0, 0])   # solved, checked, hid
        for u in json.load(open(f))["per_user"]:
            if not u.get("valid"):
                continue
            s[0] += 1
            cfs = u.get("top_k_cfs") or []
            if not cfs:
                continue
            cf = [int(i) for i in cfs[0]["seq"]]
            seq = user_seqs[int(u["user_id"])][:-1][-len(cf):]
            orig = [0] * (len(cf) - len(seq)) + list(seq)
            s[1] += 1
            s[2] += bool(_hides_competitor(model, orig, cf, int(u["constraint_item"]), device))
    for (method, tag), (solved, checked, hid) in sorted(stats.items()):
        res = f"{hid}/{checked} ({100 * hid / checked:.0f}%)" if checked else "no saved histories"
        print(f"{dataset:<9}{model_name:<9}{NAMES[method]:<7}{tag:<8}solved {solved:<6} hid: {res}", flush=True)
