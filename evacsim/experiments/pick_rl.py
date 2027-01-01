"""Best RL checkpoint by dev gain. Prints 'BEST_AFTER_COPYING BEST_RL_ONLY WINNER_OR_none' by the rule written down before training."""
import json

t = {k: v[0] for k, v in json.load(open("evacsim/runs/bench_report.json"))["all"].items()}
best = [max((k for k in t if k.startswith(arm)), key=t.get) for arm in ("rlA-", "rlB-")]
top = max(best, key=t.get)
print(*(k.split("_")[0] for k in best), top.split("_")[0] if t[top] > t["checkpoint-2500_v1"] else "none")
