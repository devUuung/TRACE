"""Count the loophole in ORIGINAL-code TRACE results (fix off), for any dataset.
Usage: python ours/analysis/count_loophole.py <results folder>
push-out: solutions that insert the top-1 item; bring-in: solutions that only hide a competitor (referee flag)."""
import json, glob, os, re, sys
folder = sys.argv[1] if len(sys.argv) > 1 else "results"
pat = re.compile(r"explain_(\w+?)_(ml-100k|ml-1m|steam|beauty|sports)_beam_(targeted_r2_50|pushout_top50)(_[\w-]+?)?_seed(\d+)\.json")
rows = {}
for f in glob.glob(os.path.join(folder, "**", "explain_*_beam_*.json"), recursive=True):
    m = pat.match(os.path.basename(f))
    if not m:
        continue
    model, dataset, task, tag, seed = m.groups()
    users = json.load(open(f))["per_user"]
    solved = [u for u in users if u.get("valid")]
    r = rows.setdefault((dataset, model, "push-out" if task.startswith("push") else "bring-in", tag or ""),
                        dict(seeds=0, solved=0, cheat=0, checked=0))
    r["seeds"] += 1
    r["solved"] += len(solved)
    if task.startswith("push"):
        r["cheat"] += sum(1 for u in solved if u.get("top_k_cfs") and u["constraint_item"] in u["top_k_cfs"][0]["seq"])
        r["checked"] += len(solved)
    else:
        flagged = [u for u in solved if "hides_competitor" in u]
        r["cheat"] += sum(u["hides_competitor"] for u in flagged)
        r["checked"] += len(flagged)
print(f"{'dataset':<9}{'model':<9}{'task':<9}{'tag':<12}{'seeds':>6}{'solved':>8}  cheating solutions")
for (dataset, model, task, tag), r in sorted(rows.items()):
    if r["checked"] == 0:
        res = "not measured (no referee flag: rerun TRACE bring-in with the fork's code)"
    else:
        res = f"{r['cheat']}/{r['checked']} ({100 * r['cheat'] / r['checked']:.0f}%)"
    print(f"{dataset:<9}{model:<9}{task:<9}{tag:<12}{r['seeds']:>6}{r['solved']:>8}  {res}")
