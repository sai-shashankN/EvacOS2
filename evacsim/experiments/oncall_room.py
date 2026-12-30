"""Headroom above `nearest` for a helper that may replace any floor's orders (CPU, dev seeds)."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
from random import Random
import numpy as np
from evacsim.evaluate_floors import _prompts
from evacsim.floor_agent import _nearest_choices
from evacsim.generator import generate
from evacsim.hazards import sample_future
from evacsim.policies import _dispatch, balance
from evacsim.reward import rollout_value
from evacsim.world import HOLD, Simulator

FUTURES = 8


def candidates(obs, prompt, cache, rng):
    base = _nearest_choices(prompt)
    good = [k for k, o in prompt.options.items() if o.toward_safety and not o.blocked]
    dist = lambda g, k: prompt.distances[prompt.options[k].node].get(prompt.groups[g].node)
    out = [prompt.orders(base), balance(obs, cache), prompt.orders(dict.fromkeys(base, HOLD))]
    for k in good:
        out.append(prompt.orders({g: k if dist(g, k) is not None else c for g, c in base.items()}))
        out.append(prompt.orders({g: min(((dist(g, x), x) for x in good if x != k and dist(g, x) is not None),
                                         default=(0, HOLD))[1] for g in base}))
    if len(good) > 1:
        for _ in range(4):
            out.append(prompt.orders({g: rng.choice([x for x in good if dist(g, x) is not None] or [HOLD])
                                      for g in base}))
    unique = []
    for c in out:
        if c not in unique:
            unique.append(c)
    return unique


def play(case, arm):
    sim = Simulator(case.building, case.timeline)
    seed = case.building.seed
    npr, rng = np.random.default_rng([seed, 41]), Random(seed)
    floors = changed = 0
    while not sim.done:
        _dispatch(sim, "local")
        prompts = list(_prompts(sim, seed))
        worlds = None
        actions = {}
        for floor, obs, prompt in prompts:
            cands = candidates(obs, prompt, sim._routes_cache, rng) if arm != "nearest" else [prompt.orders(_nearest_choices(prompt))]
            pick = 0
            floors += 1
            if len(cands) > 1:
                if worlds is None:
                    if arm == "foresight":
                        worlds = [sim]
                    else:
                        whole = sim.overseer_observation()
                        worlds = [Simulator.from_observation(whole, sample_future(whole, npr)) for _ in range(FUTURES)]
                        for w in worlds:
                            w._routes_cache = sim._routes_cache
                v = np.array([[rollout_value(w, floor, c) for w in worlds] for c in cands])
                gain = v - v[0]
                best = int(gain.mean(1).argmax())
                se = gain[best].std(ddof=1) / FUTURES ** .5 if len(worlds) > 1 else 0
                if gain[best].mean() > se:
                    pick = best
            changed += pick > 0
            actions[floor] = cands[pick]
        sim.step(actions)
    r = sim.result()
    assert r["saved"] <= case.ceiling_saved
    return 100 * r["saved"] / r["total"], changed / max(floors, 1)


def run(task):
    seed, hazard, tier = task
    t = time.time()
    case = generate(seed, hazard, tier)
    res = [play(case, a) for a in ("nearest", "fair", "foresight")]
    return (hazard, tier), [x[0] for x in res] + [res[1][1], res[2][1], 100 * case.ceiling_saved / len(case.building.people), time.time() - t]


if __name__ == "__main__":
    first, n = int(sys.argv[1]), int(sys.argv[2])
    hazards = sys.argv[3].split(",")
    tasks = [(s, h, t) for h in hazards for s in range(first, first + n) for t in ("hard", "medium")]
    with ProcessPoolExecutor(int(sys.argv[4])) as pool:
        rows = list(pool.map(run, tasks))
    g = np.random.default_rng(5)
    print("hazard tier n | nearest fair foresight | changed fair, foresight | ceiling | s/building")
    for key in dict.fromkeys(k for k, _ in rows):
        x = np.array([v for k, v in rows if k == key])
        m = x.mean(0)
        idx = g.integers(len(x), size=(10000, len(x)))
        gaps = []
        for j, name in ((1, "fair"), (2, "foresight")):
            d = x[:, j] - x[:, 0]
            q = np.quantile(d[idx].mean(1), [.025, .975])
            gaps.append(f"{name}-nearest {d.mean():+.2f} [{q[0]:+.2f},{q[1]:+.2f}] worse in {(d < 0).sum()}")
        print(*key, len(x), "|", *m[:3].round(1), "|", *m[3:5].round(3), "|", m[5].round(1), "|", m[6].round(1), "|", "; ".join(gaps))
