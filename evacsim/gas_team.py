"""Gas with a director (rule or 7B) choosing up or down per floor, and floor agents (script or 3B) routing groups."""
import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import inf
from pathlib import Path
from time import perf_counter

import numpy as np

from .evaluate_floors import _order_seed, _seed_range
from .evaluate_oncall import Models
from .floor_agent import _parse_choices, build_prompt
from .gas import DOWN, UP, _choose, _preference, ways_out
from .generator import generate
from .policies import _dispatch
from .world import Simulator

EVERY = 3
SYSTEM = (
    "You oversee a building evacuation during a gas leak. A place with gas is deadly. You see every floor; each floor agent sees only its own. "
    "People are safe if they leave by the ground exits or reach the terrace on the roof. "
    "The gas keeps spreading along corridors and stairs. It is either heavy, so it moves down stairs quickly and up slowly, "
    "or light, so it moves up stairs quickly and down slowly. Nobody knows which, but the rounds in which gas reached each floor are a clue. "
    "For every floor, decide whether its people should go down to the exits or up to the terrace. "
    "People must not be sent through gas, and long lines at stairs cost time. "
    "Reply with exactly one line per floor and nothing else, using the format floor N -> up or floor N -> down."
)
LINE = re.compile(r"floor\s*(\d+)\s*(?:->|→|:)\s*(up|down)\b", re.IGNORECASE)


def walkers(sim, floor):
    return {n: c for n in sim.layout.floor_nodes[floor] if (c := sum(not p.casualty for p in sim.queues[n]))}


def steps_to_safety(sim, floor, maps, way):
    groups = {n: c for n, c in walkers(sim, floor).items() if n in maps[way]}
    return sum(maps[way][n] * c for n, c in groups.items()) / sum(groups.values()) if groups else inf


def direct_by_rule(sim, rule):
    layout = sim.layout
    closed, blocked = sim.round_conditions()
    maps = ways_out(layout, closed, blocked, sim._routes_cache)
    seen = {n: 0 for n in closed}
    out = {}
    for floor in range(len(layout.floor_nodes)):
        way = _preference(sim, rule, floor, seen, closed, layout, None)
        steps = {w: steps_to_safety(sim, floor, maps, w) for w in (DOWN, UP)}
        out[floor] = way or min((DOWN, UP), key=steps.get)
    return out


def clear_messages(sim, last):
    """Second wording: only floors with people, and what lies on the way in each direction."""
    layout = sim.layout
    closed, blocked = sim.round_conditions()
    maps = ways_out(layout, closed, blocked, sim._routes_cache)
    top = len(layout.floor_nodes) - 1
    count = [len(closed & layout.floor_geometry[f][0]) for f in range(top + 1)]
    first = [min((int(sim.timeline.deadlines[n]) for n in layout.floor_geometry[f][0] if n in closed), default=None) for f in range(top + 1)]
    lines = [f"Round {sim.round} of {layout.horizon}. Exits are on floor 0, the lowest floor. The terrace is above floor {top}, the highest floor.",
             "Gas: " + "; ".join(f"floor {f} has gas in {count[f]} of {len(layout.floor_nodes[f])} places since round {first[f]}"
                                 for f in range(top + 1) if count[f]) + ". All other floors are clear.", "Floors with people:"]
    asked = [f for f in range(top + 1) if walkers(sim, f)]
    for f in asked:
        parts = []
        for way, name, on_way in ((DOWN, "exits", range(f)), (UP, "terrace", range(f + 1, top + 1))):
            steps = steps_to_safety(sim, f, maps, way)
            gassed = [str(x) for x in on_way if count[x]]
            parts.append(f"{way} to the {name}: " + (f"{steps:.0f} steps, " + (f"passes gas on floor {', '.join(gassed)}" if gassed else "no gas on the way")
                                                    if steps < inf else "no open route"))
        lines.append(f"floor {f} ({sum(walkers(sim, f).values())} people): " + "; ".join(parts) + (f"; now going {last[f]}" if last else ""))
    lines.append("Now give one line for each of these floors: " + ", ".join(map(str, asked)) + ". Then stop.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def director_messages(sim, last):
    layout = sim.layout
    closed, blocked = sim.round_conditions()
    maps = ways_out(layout, closed, blocked, sim._routes_cache)
    top = len(layout.floor_nodes) - 1
    lines = [f"Round {sim.round} of {layout.horizon}. Exits are on floor 0. The terrace is above floor {top}."]
    for floor in range(top, -1, -1):
        nodes = layout.floor_nodes[floor]
        gas = sorted(int(sim.timeline.deadlines[n]) for n in nodes if n in closed)
        text = f"gas in {len(gas)} of {len(nodes)} places, first in round {gas[0]}" if gas else "no gas"
        people = sum(walkers(sim, floor).values())
        parts = []
        for way, name in ((DOWN, "exits"), (UP, "terrace")):
            steps = steps_to_safety(sim, floor, maps, way)
            parts.append(f"{name} {steps:.0f} steps away" if steps < inf else f"no open way to the {name}")
        lines.append(f"Floor {floor}: {people} people, {text}" + (f", {', '.join(parts)}" if people else "")
                     + (f", now going {last[floor]}" if last and people else ""))
    lines.append(f"Now give one line for each floor (0 to {top}), then stop.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def floor_prompt(sim, floor, way, seed):
    """The 3B's usual prompt. Going down looks like the fire layout and going up like the flood layout."""
    obs = replace(sim.floor_observation(floor), hazard="fire" if way == DOWN else "flood")
    prompt = build_prompt(obs, _order_seed(seed, sim.round, floor), cache=sim._routes_cache)
    system, user = prompt.messages
    text = user["content"].replace(f"Hazard: {obs.hazard}.", "Hazard: gas.", 1)
    return replace(prompt, messages=[system, {"role": "user", "content": text}])


def script_floor(sim, floor, way):
    closed, blocked = sim.round_conditions()
    layout = sim.layout
    nodes, halls = layout.floor_geometry[floor]
    stairs = {i for i, (a, b, _) in enumerate(layout.segments) if floor in (layout.floors[a], layout.floors[b])}
    shut, cut = closed & nodes, blocked & (stairs | halls)
    return _choose(sim, floor, shut, cut, ways_out(layout, shut, cut, sim._routes_cache), way, True)


def play(cases, director, agent, models, log):
    sims = [Simulator(c.building, c.timeline) for c in cases]
    ways = [None] * len(sims)
    counts = Counter()
    while any(not s.done for s in sims):
        live = [i for i, s in enumerate(sims) if not s.done]
        for i in live:
            _dispatch(sims[i], "local")
        due = [i for i in live if sims[i].round % EVERY == 0]
        if director.startswith("7b") and due:
            write = director_messages if director == "7b" else clear_messages
            msgs = [write(sims[i], ways[i]) for i in due]
            for i, m, reply in zip(due, msgs, models.ask("7brl" if director == "7brl" else "7b", msgs)):
                said = {int(f): w.lower() for f, w in LINE.findall(reply)}
                fallback = ways[i] or direct_by_rule(sims[i], "height")
                script = direct_by_rule(sims[i], "away")
                for f in fallback:
                    if walkers(sims[i], f):
                        counts["asked"] += 1
                        counts["missing"] += f not in said
                        counts["same_as_away"] += said.get(f) == script[f]
                ways[i] = {f: said.get(f, w) for f, w in fallback.items()}
                log.write(json.dumps({"arm": f"{director}+{agent}", "seed": cases[i].building.seed, "drift": cases[i].timeline.drift, "round": sims[i].round,
                                      "prompt": m[1]["content"], "reply": reply, "away": script}) + "\n")
        elif due:
            for i in due:
                ways[i] = direct_by_rule(sims[i], director)
        orders = {i: {} for i in live}
        jobs = [(i, f) for i in live for f in range(len(sims[i].layout.floor_nodes)) if walkers(sims[i], f)]
        if agent.startswith("3b"):
            prompts = [floor_prompt(sims[i], f, ways[i][f], cases[i].building.seed) for i, f in jobs]
            for (i, f), p, reply in zip(jobs, prompts, models.ask(agent, [p.messages for p in prompts])):
                chosen = _parse_choices(reply, p)[0]
                counts["groups"] += len(p.groups)
                counts["wrong_way"] += sum(o != "hold" and not p.options[o].toward_safety for o in chosen.values())
                orders[i][f] = p.orders(chosen)
        else:
            for i, f in jobs:
                orders[i][f] = script_floor(sims[i], f, ways[i][f])
        for i in live:
            sims[i].step(orders[i])
    results = [s.result() for s in sims]
    assert all(r["saved"] <= c.ceiling_saved for r, c in zip(results, cases))
    return [100 * r["saved"] / r["total"] for r in results], dict(counts)


def _case(key):
    return generate(*key)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--seeds", type=_seed_range, required=True)
    q.add_argument("--arms", nargs="+", required=True, help="DIRECTOR+AGENT, e.g. height+script away+3b 7b+3b")
    q.add_argument("--floor-model", default="evacsim/runs/sft_grpo/checkpoint-200")
    q.add_argument("--raw-floor-model", help="untrained 3B, used by the agent 3braw")
    q.add_argument("--overseer-model")
    q.add_argument("--rl-overseer-model", help="gas-trained 7B, used by the director 7brl")
    q.add_argument("--out", type=Path, required=True)
    a = q.parse_args()
    keys = [(s, "gas", t) for t in ("medium", "hard") for s in a.seeds]
    with ProcessPoolExecutor(12) as pool:
        cases = list(pool.map(_case, keys))
    models = Models({"3b": a.floor_model, "3braw": a.raw_floor_model, "7b": a.overseer_model, "7brl": a.rl_overseer_model},
                    {"3b": 13_000, "3braw": 13_000, "7b": 2_500, "7brl": 2_500})
    n = len(a.seeds)
    runs, counts = {}, {}
    setup = {"keys": [list(k) for k in keys], "models": {k: str(v) for k, v in models.paths.items()}}
    if a.out.exists():  # finished arms are kept when the run is started again
        old = json.loads(a.out.read_text())
        if {k: old.get(k) for k in setup} != setup:
            raise SystemExit(f"{a.out} holds a run with other buildings or models")
        runs, counts = old["saved_percent"], old["counts"]
    with a.out.with_suffix(".calls.jsonl").open("a" if runs else "w") as log:
        for arm in a.arms:
            if arm in runs:
                continue
            start = perf_counter()
            runs[arm], counts[arm] = play(cases, *arm.split("+"), models, log)
            x = np.array(runs[arm])
            print(f"{arm:14s} medium {x[:n].mean():.1f} hard {x[n:].mean():.1f} avg {x.mean():.1f}  {counts[arm]}  {perf_counter() - start:.0f}s", flush=True)
            a.out.write_text(json.dumps({**setup, "saved_percent": runs, "counts": counts}))
    models.close()
    rng = np.random.default_rng(7)
    names = [arm for arm in a.arms if arm in runs]
    for i, b in enumerate(names):
        for c in names[i + 1:]:
            d = (np.array(runs[c]) - np.array(runs[b])).reshape(2, n).T
            low, high = np.quantile(d[rng.integers(n, size=(10000, n))].mean((1, 2)), [.025, .975])
            print(f"{c} minus {b}: {d.mean():+.2f} [{low:+.2f}, {high:+.2f}] tiers {d.mean(0).round(2)} up>3 {(d > 3).sum()} down>3 {(d < -3).sum()}")


if __name__ == "__main__":
    main()
