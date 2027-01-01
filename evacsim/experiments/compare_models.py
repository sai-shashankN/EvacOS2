"""Compare model runs made on the same buildings. Usage: compare_models.py NAME=FILE.json ..."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

runs = {}
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    runs[name] = (json.loads(Path(path).read_text()), Path(path).with_suffix(".decisions.jsonl"))
first = next(iter(runs.values()))[0]
keys = [(r["hazard"], r["tier"], r["seed"], r["layout_hash"]) for r in first["rows"]]
rates = {arm: np.array([r["runs"][arm]["saved_percent"] for r in first["rows"]]) for arm in first["rows"][0]["runs"]
         if not arm.startswith("llm3b")}
for name, (data, _) in runs.items():
    assert keys == [(r["hazard"], r["tier"], r["seed"], r["layout_hash"]) for r in data["rows"]], name
    rates[name] = np.array([r["runs"]["llm3b"]["saved_percent"] for r in data["rows"]])
cells = sorted({key[:2] for key in keys})
index = {cell: np.array([i for i, key in enumerate(keys) if key[:2] == cell]) for cell in cells}
rng = np.random.default_rng(1046)
draws = {cell: rng.choice(rows, size=(20_000, len(rows))) for cell, rows in index.items()}


def gap(a, b, chosen):
    delta = rates[a] - rates[b]
    boot = np.mean([delta[draws[cell]].mean(axis=1) for cell in chosen], axis=0)
    mean = np.mean([delta[index[cell]].mean() for cell in chosen])
    return f"{mean:+.1f} [{np.quantile(boot, .025):+.1f}, {np.quantile(boot, .975):+.1f}]"


print("saved %".ljust(14), *("/".join(cell).rjust(13) for cell in cells))
for name, values in rates.items():
    print(name.ljust(14), *(f"{values[index[cell]].mean():13.1f}" for cell in cells))
names = list(runs)
for hazard in sorted({cell[0] for cell in cells}):
    chosen = [cell for cell in cells if cell[0] == hazard]
    print(f"\n{hazard}, average of tiers [95% CI]")
    for name in names:
        delta = (rates[name] - rates["nearest"])[np.concatenate([index[c] for c in chosen])]
        print(f"  nearest - {name}: {gap('nearest', name, chosen)}  worst buildings {np.sort(delta)[:4].round().tolist()}")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            print(f"  {a} - {b}: {gap(a, b, chosen)}")
print("\nshares of groups: wrong way, blocked option, hold, unanswered; share of prompts: whole floor to one option")
for name, (_, log) in runs.items():
    count = {}
    with log.open() as lines:
        for line in lines:
            row = json.loads(line)
            if row["arm"] != "llm3b":
                continue
            c = count.setdefault(row["hazard"], Counter())
            c["prompts"] += 1
            c["same"] += row["all_same_option"]
            c["groups"] += len(row["groups"])
            c["missing"] += row["line_stats"]["missing_group"]
            for choice in row["reply_choices"].values():
                option = row["options"].get(choice)
                c["hold"] += option is None
                c["wrong"] += option is not None and not option["toward_safety"]
                c["blocked"] += option is not None and bool(option["blocked"])
    for hazard, c in count.items():
        print(f"  {name} {hazard}: " + ", ".join(f"{100 * c[k] / c['groups']:.1f}%" for k in
              ("wrong", "blocked", "hold", "missing")) + f"; {100 * c['same'] / c['prompts']:.0f}%")
