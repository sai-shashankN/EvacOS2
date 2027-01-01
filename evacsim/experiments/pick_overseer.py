"""Pick the trained overseer by the rule written down before training. Prints 'CHECKPOINT HELPER', or 'none none' if the gate fails."""
import json

t = json.load(open("evacsim/runs/bench_report.json"))
runs = {k: v for k, v in t["all"].items() if k.startswith("checkpoint-")}
best = max(runs, key=lambda k: runs[k][0])
if runs[best][1] <= 0:
    print("none none")
else:
    print(best.split("_")[0], "7b" if t["crowded only"][best][0] > 0 else "7b-routes")
