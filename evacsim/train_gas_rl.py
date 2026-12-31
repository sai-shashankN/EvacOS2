"""Reinforcement learning for the 7B that picks up or down for each floor in a gas leak.

collect FIRST LAST OUT                                   CPU: situations from training buildings
train SITUATIONS OUT START [steps lr prompts samples save]  GPU, .venv-unsloth. START is the base model or an adapter
Reward: people saved plus earliness when the reply's directions are kept to the end, averaged over futures sampled
from the visible state. Scripted floor agents route the people. No correct answer is shown and no rule for choosing
up or down is used in the reward.
"""
from concurrent.futures import ProcessPoolExecutor
import pickle
from random import Random
import sys

import numpy as np

from .gas import DOWN, UP, play_plan
from .gas_team import EVERY, LINE, clear_messages, direct_by_rule, script_floor, walkers
from .generator import SPLITS, generate
from .hazards import sample_future
from .policies import _dispatch
from .world import Simulator

FUTURES = 8
MIN_SPREAD = 0.05  # of the people still inside


def worlds_for(sim, seed, draw):
    whole = sim.overseer_observation()
    rng = np.random.default_rng([seed, sim.round, 2000 + draw])
    worlds = [Simulator.from_observation(whole, sample_future(whole, rng)) for _ in range(FUTURES)]
    for w in worlds:
        w._routes_cache = sim._routes_cache
    return worlds


def value(worlds, ways):
    plan = tuple((ways[f], None) for f in range(len(ways)))
    return sum(play_plan(w, plan) for w in worlds) / len(worlds)


def collect_one(key):
    """Situations from one building, under directions that are random, by floor height or by the one-line rule."""
    seed, tier = key
    if not SPLITS["train"][0] <= seed <= SPLITS["train"][-1]:
        raise ValueError("training uses training buildings only")
    case = generate(seed, "gas", tier)
    sim = Simulator(case.building, case.timeline)
    rng = Random(seed)
    style = rng.choice(["random", "random", "height", "away"])
    ways, found = None, []
    while not sim.done:
        _dispatch(sim, "local")
        floors = range(len(sim.layout.floor_nodes))
        if sim.round % EVERY == 0:
            if any(walkers(sim, f) for f in floors):
                worlds = worlds_for(sim, seed, 0)
                splits = [{f: UP if f >= k else DOWN for f in floors} for k in range(len(floors) + 1)]
                got = [value(worlds, s) for s in splits]
                inside = sum(sum(walkers(sim, f).values()) for f in floors)
                if max(got) - min(got) > MIN_SPREAD * inside:
                    snap = sim.clone()
                    snap._routes_cache = {}
                    found.append((snap, seed, ways))
            ways = {f: rng.choice([UP, DOWN]) for f in floors} if style == "random" else direct_by_rule(sim, style)
        sim.step({f: script_floor(sim, f, ways[f]) for f in floors if walkers(sim, f)})
    return found if len(found) <= 3 else rng.sample(found, 3)


def collect(first, last, out):
    keys = [(s, t) for s in range(int(first), int(last) + 1) for t in ("medium", "hard")]
    with ProcessPoolExecutor(12) as pool:
        rows = [r for got in pool.map(collect_one, keys, chunksize=4) for r in got]
    pickle.dump(rows, open(out, "wb"))
    print(len(keys), "buildings,", len(rows), "situations")


def prepare(row):
    sim, _, last = row
    return clear_messages(sim, last)


def reward(task):
    """Rewards for several replies to one situation, all judged on the same sampled futures."""
    (sim, seed, last), replies, draw = task
    sim = sim.clone()
    sim._routes_cache = {}
    worlds = worlds_for(sim, seed, draw)
    keep = last or direct_by_rule(sim, "height")
    asked = [f for f in keep if walkers(sim, f)]
    people = sum(sum(walkers(sim, f).values()) for f in asked)
    known = {}

    def worth(ways):
        key = tuple(ways[f] for f in range(len(ways)))
        if key not in known:
            known[key] = value(worlds, ways)
        return known[key]

    out = []
    for text in replies:
        said = {int(f): w.lower() for f, w in LINE.findall(text)}
        ways = {f: said.get(f, w) for f, w in keep.items()}
        gain = worth(ways) - worth(keep)
        missing = sum(f not in said for f in asked)
        out.append({"gain": gain, "reward": 10 * gain / people - missing / len(asked), "changed": ways != keep})
    return out


def train(*args):
    from .train_overseer_rl import train as run
    run(*args, prepare=prepare, reward=reward)


if __name__ == "__main__":
    {"collect": collect, "train": train}[sys.argv[1]](*sys.argv[2:])
