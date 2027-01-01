"""3B floors with an on-call helper (none, facts, fair or 7B). Run with .venv-unsloth on the GPU."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from .evaluate_floors import _prompts, _seed_range
from .floor_agent import _nearest_choices, _parse_choices
from .generator import SPLITS, generate
from .oncall import Alarm, facts_choices, overseer_messages
from .policies import _dispatch
from .world import Simulator

HELPERS = ("none", "facts", "fair", "7b", "facts-routes", "fair-routes", "7b-routes")
ROUTE_REASONS = ("dead end", "stalled")  # "-routes" helpers are not called for crowding


def make_case(task):
    return generate(*task)


def fair_orders(task):
    from .experiments.oncall_room import FUTURES, candidates
    from .hazards import sample_future
    from .reward import rollout_value

    sim, seed, floors = task
    sim._routes_cache = {}
    whole = sim.overseer_observation()
    npr, rng = np.random.default_rng([seed, sim.round, 41]), Random(seed * 1000 + sim.round)
    worlds = [Simulator.from_observation(whole, sample_future(whole, npr)) for _ in range(FUTURES)]
    out = {}
    for floor, obs, prompt in _prompts(sim, seed):
        if floor in floors:
            cands = [floors[floor]] + candidates(obs, prompt, sim._routes_cache, rng)
            gain = np.array([[rollout_value(w, floor, c) for w in worlds] for c in cands])
            gain -= gain[0].copy()
            best = int(gain.mean(1).argmax())
            out[floor] = cands[best] if gain[best].mean() > gain[best].std(ddof=1) / FUTURES ** .5 else cands[0]
    return out


def _serve(path, budget, pipe):
    from .llm4 import FourBitFloorModel
    model = FourBitFloorModel(path, token_budget=budget)
    pipe.send("ready")
    while (messages := pipe.recv()) is not None:
        pipe.send(model.generate(messages))


class Models:
    """Each model runs in its own process, because dropping a model inside one process left gigabytes on the GPU and the
    next model could not load. EVACSIM_MODELS_LOADED says how many stay loaded: 1 suits 8 GB, 2 suits 24 GB."""

    def __init__(self, paths, budgets):
        self.paths, self.budgets = paths, budgets
        self.open = {}  # name -> (process, pipe), least recently used first
        self.most = int(os.environ.get("EVACSIM_MODELS_LOADED", 1))
        self.seconds, self.prompts, self.swap = Counter(), Counter(), 0.0
        self.cache = {}

    def close(self, name=None):
        for n in [name] if name else list(self.open):
            process, pipe = self.open.pop(n)
            try:
                pipe.send(None)
            except OSError:
                pass
            pipe.close()
            process.join(60)
            if process.is_alive():
                process.kill()
                process.join()

    def load(self, name):
        if name in self.open:
            self.open[name] = self.open.pop(name)
            return self.open[name][1]
        while len(self.open) >= self.most:
            self.close(next(iter(self.open)))
        context = get_context("spawn")
        pipe, theirs = context.Pipe()
        process = context.Process(target=_serve, args=(self.paths[name], self.budgets[name], theirs), daemon=True)
        process.start()
        theirs.close()  # so a crash in the other process ends recv() here instead of hanging it
        self.open[name] = process, pipe
        if pipe.recv() != "ready":
            raise RuntimeError(f"the {name} model did not start")
        return pipe

    def ask(self, name, messages):
        keys = [(name, json.dumps(m)) for m in messages]
        todo = {k: m for k, m in zip(keys, messages) if k not in self.cache}
        if todo:
            try:
                start = perf_counter()
                pipe = self.load(name)
                self.swap += perf_counter() - start
                start = perf_counter()
                pipe.send(list(todo.values()))
                replies = pipe.recv()
            except (EOFError, OSError) as error:
                self.close()
                raise RuntimeError(f"the {name} model's process stopped; its own error is printed above") from error
            self.seconds[name] += perf_counter() - start
            self.prompts[name] += len(todo)
            self.cache.update(zip(todo, replies))
        return [self.cache[k] for k in keys]


def play(cases, floor_agent, helper, models, pool, log):
    sims = [Simulator(c.building, c.timeline) for c in cases]
    seeds = [c.building.seed for c in cases]
    alarms = [Alarm(ROUTE_REASONS) if helper.endswith("-routes") else Alarm() for _ in cases]
    helper = helper.removesuffix("-routes")
    counts = [Counter() for _ in cases]
    while any(not s.done for s in sims):
        live = {i: None for i, s in enumerate(sims) if not s.done}
        for i in live:
            _dispatch(sims[i], "local")
            live[i] = list(_prompts(sims[i], seeds[i]))
        items = [(i, f, p) for i, ps in live.items() for f, _, p in ps]
        choices = {i: {} for i in live}
        if floor_agent == "nearest":
            for i, f, p in items:
                choices[i][f] = _nearest_choices(p)
        else:
            for (i, f, p), reply in zip(items, models.ask("3b", [p.messages for *_, p in items])):
                choices[i][f] = _parse_choices(reply, p)[0]
        orders = {i: {f: p.orders(choices[i][f]) for f, _, p in ps} for i, ps in live.items()}
        for i in live:
            counts[i]["floor_rounds"] += len(live[i])
        if helper != "none":
            called = {i: alarms[i].check(sims[i], live[i], choices[i]) for i in live}
            for i in live:
                counts[i]["called"] += len(called[i])
            jobs = [(i, f, p, *called[i][f]) for i, f, p in items if f in called[i]]
            if helper == "facts":
                for i, f, p, remaining, _ in jobs:
                    orders[i][f] = p.orders(facts_choices(p, remaining))
            elif helper == "fair":
                tasks = [(sims[i], seeds[i], {f: orders[i][f] for f in called[i]}) for i in live if called[i]]
                for (i, new) in zip([i for i in live if called[i]], pool.map(fair_orders, tasks)):
                    orders[i].update(new)
            elif jobs:
                msgs = [overseer_messages(sims[i], f, p, choices[i][f], remaining, alarms[i].last[f])
                        for i, f, p, remaining, _ in jobs]
                for (i, f, p, remaining, why), m, reply in zip(jobs, msgs, models.ask("7b", msgs)):
                    new, stats = _parse_choices(reply, p)
                    counts[i]["missing"] += stats["missing_group"]
                    counts[i]["groups"] += len(p.groups)
                    counts[i]["changed"] += sum(new.get(g, c) != c for g, c in choices[i][f].items())
                    orders[i][f] = p.orders(choices[i][f] | new)
                    log.write(json.dumps({"seed": seeds[i], "tier": cases[i].tier if hasattr(cases[i], "tier") else None,
                                          "round": sims[i].round, "floor": f, "why": sorted(why), "prompt": m[-1]["content"],
                                          "floor_choices": choices[i][f], "facts": facts_choices(p, remaining), "reply": reply}) + "\n")
        for i in live:
            sims[i].step(orders[i])
    rows = []
    for s, c, n, a in zip(sims, cases, counts, alarms):
        r = s.result()
        if r["saved"] > c.ceiling_saved:
            raise AssertionError("saved count exceeded the ceiling")
        rows.append({"saved_percent": 100 * r["saved"] / r["total"], "counts": dict(n), "reasons": a.reasons})
    return rows


def main(argv=None):
    q = argparse.ArgumentParser()
    q.add_argument("--hazard", default="fire")
    q.add_argument("--tiers", nargs="+", default=["medium", "hard"])
    q.add_argument("--seeds", type=_seed_range, required=True)
    q.add_argument("--arms", nargs="+", required=True, help="FLOOR+HELPER, e.g. nearest+none 3b+none 3b+facts 3b+fair 3b+7b")
    q.add_argument("--floor-model", default="evacsim/runs/sft_grpo/checkpoint-200")
    q.add_argument("--overseer-model")
    q.add_argument("--workers", type=int, default=12)
    q.add_argument("--out", type=Path, required=True)
    a = q.parse_args(argv)
    seeds = list(a.seeds)
    low, high = SPLITS["dev"][0], SPLITS["dev"][-1]
    if min(seeds) < low or max(seeds) > high:
        q.error("on-call experiments use dev seeds only")
    arms = [x.split("+") for x in a.arms]
    if any(f not in ("nearest", "3b") or h not in HELPERS for f, h in arms):
        q.error("unknown arm")
    keys = [(s, a.hazard, t) for t in a.tiers for s in seeds]
    models = Models({"3b": a.floor_model, "7b": a.overseer_model}, {"3b": 13_000, "7b": 2_500})
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool, \
            a.out.with_suffix(".calls.jsonl").open("w") as log:
        cases = list(pool.map(make_case, keys))
        runs = {}
        for name, (floor_agent, helper) in zip(a.arms, arms):
            start = perf_counter()
            runs[name] = play(cases, floor_agent, helper, models, pool, log)
            print(name, {t: round(float(np.mean([r["saved_percent"] for k, r in zip(keys, runs[name]) if k[2] == t])), 1)
                         for t in a.tiers}, "called",
                  round(sum(r["counts"].get("called", 0) for r in runs[name])
                        / max(1, sum(r["counts"]["floor_rounds"] for r in runs[name])), 3),
                  f"{perf_counter() - start:.0f}s", flush=True)
            a.out.write_text(json.dumps({"hazard": a.hazard, "keys": keys, "runs": runs, "model_seconds": models.seconds,
                                         "model_prompts": models.prompts, "swap_seconds": models.swap}))
    models.close()
    g = np.random.default_rng(11)
    tiers = np.array([k[2] for k in keys])
    x = {n: np.array([r["saved_percent"] for r in rs]) for n, rs in runs.items()}
    names = list(x)
    for i, n in enumerate(names):
        for m in names[i + 1:]:
            boots, means = [], []
            for t in a.tiers:
                d = (x[m] - x[n])[tiers == t]
                means.append(d.mean())
                boots.append(d[g.integers(len(d), size=(10000, len(d)))].mean(1))
            lo, hi = np.quantile(np.mean(boots, 0), [.025, .975])
            d = x[m] - x[n]
            print(f"{m} minus {n}: {np.mean(means):+.2f} [{lo:+.2f}, {hi:+.2f}] tiers {np.round(means, 2)} up>3 {(d > 3).sum()} down>3 {(d < -3).sum()}")
    print("model seconds", dict(models.seconds), "prompts", dict(models.prompts), "swap", round(models.swap))


if __name__ == "__main__":
    main()
