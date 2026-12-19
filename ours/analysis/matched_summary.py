"""One readable table from the same-users stats tests (run_stat_tests.py output).
Differences are 'other method minus TRACE', on users that BOTH methods solved."""
import csv, os

NAMES = {"greedy": "Greedy", "ga": "GECE"}

def fmt(row):
    if row["p_value"] in ("", None):
        return "-"
    p = float(row["p_value"])
    return f"{float(row['mean_diff']):+.3f} ({'p<0.001' if p < 0.001 else f'p={p:.3f}'})"

def verdict(row, other):
    if row["p_value"] in ("", None) or float(row["p_value"]) >= 0.05:
        return "no difference"
    trace_lower = float(row["mean_diff"]) > 0      # other - TRACE > 0  ->  TRACE is lower
    return "TRACE lower" if trace_lower else f"{other} lower"

print(f"{'version':<8}{'task':<9}{'model':<9}{'TRACE vs':<9}{'both solved':>12}  "
      f"{'swaps: other-TRACE':<22}{'verdict swaps':<15}{'dNLL: other-TRACE':<22}{'verdict dNLL'}")
for version, folder in [("orig", "results/matched_orig"), ("fixed", "results/matched_fix")]:
    for task, suffix in [("bring-in", "bringin"), ("push-out", "pushout")]:
        path = f"{folder}/stat_tests_{suffix}.csv"
        if not os.path.exists(path):
            print(f"{version:<8}{task:<9}(no {path}: run run_stat_tests.py on {folder} first)")
            continue
        rows = list(csv.DictReader(open(path)))
        for model in ["sasrec", "bert4rec", "gru4rec"]:
            for key, other in NAMES.items():
                pick = {r["metric"]: r for r in rows
                        if r["model"] == model and r["method_a"] == key and r["method_b"] == "beam"}
                if "delta_nll" not in pick:
                    continue
                ham, dnll = pick["hamming"], pick["delta_nll"]
                print(f"{version:<8}{task:<9}{model:<9}{other:<9}{dnll['n_pairs']:>12}  "
                      f"{fmt(ham):<22}{verdict(ham, other).replace('lower', 'fewer'):<15}"
                      f"{fmt(dnll):<22}{verdict(dnll, other)}")
