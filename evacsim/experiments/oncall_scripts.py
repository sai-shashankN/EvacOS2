"""Does an alarm plus a helper beat `nearest` everywhere? Scripts only, dev seeds."""
import sys
from concurrent.futures import ProcessPoolExecutor
from random import Random
import numpy as np
from evacsim.evaluate_floors import _prompts
from evacsim.experiments.oncall_room import FUTURES, candidates
from evacsim.floor_agent import _nearest_choices
from evacsim.generator import generate
from evacsim.hazards import sample_future
from evacsim.oncall import Alarm, distance_to_safety, facts_choices, onward, visible_map
from evacsim.policies import _dispatch
from evacsim.reward import rollout_value
from evacsim.world import Simulator

ARMS = ("nearest", "alarm_facts", "always_facts", "alarm_fair", "always_fair")


def play(case, arm):
    sim, seed = Simulator(case.building, case.timeline), case.building.seed
    alarm, npr, rng = Alarm(), np.random.default_rng([seed, 41]), Random(seed)
    total = n_called = 0
    while not sim.done:
        _dispatch(sim, "local")
        prompts = list(_prompts(sim, seed))
        choices = {f: _nearest_choices(p) for f, _, p in prompts}
        actions = {f: p.orders(choices[f]) for f, _, p in prompts}
        total += len(prompts)
        if arm != "nearest":
            called = alarm.check(sim, prompts, choices)
            worlds = None
            for f, obs, p in prompts:
                if arm.startswith("alarm") and f not in called:
                    continue
                n_called += 1
                if arm.endswith("facts"):
                    actions[f] = p.orders(facts_choices(p, onward(sim, p, distance_to_safety(sim, *visible_map(sim)))))
                    continue
                if worlds is None:
                    whole = sim.overseer_observation()
                    worlds = [Simulator.from_observation(whole, sample_future(whole, npr)) for _ in range(FUTURES)]
                    for w in worlds:
                        w._routes_cache = sim._routes_cache
                cands = candidates(obs, p, sim._routes_cache, rng)
                gain = np.array([[rollout_value(w, f, c) for w in worlds] for c in cands])
                gain -= gain[0].copy()
                best = int(gain.mean(1).argmax())
                if gain[best].mean() > gain[best].std(ddof=1) / FUTURES ** .5:
                    actions[f] = cands[best]
        sim.step(actions)
    r = sim.result()
    assert r["saved"] <= case.ceiling_saved
    return 100 * r["saved"] / r["total"], n_called / max(total, 1), alarm.reasons


def run(task):
    seed, hazard, tier = task
    case = generate(seed, hazard, tier)
    return [play(case, a) for a in ARMS]


def report(name, d, g):
    q = np.quantile(d[g.integers(len(d), size=(10000, len(d)))].mean(1), [.025, .975])
    print(f"  {name} {d.mean():+.2f} [{q[0]:+.2f},{q[1]:+.2f}] up>3: {(d > 3).sum()} down>3: {(d < -3).sum()} worst {d.min():.0f} best {d.max():.0f}")


if __name__ == "__main__":
    first, count, hazard, tier, workers = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
    with ProcessPoolExecutor(workers) as pool:
        out = list(pool.map(run, [(s, hazard, tier) for s in range(first, first + count)]))
    x = np.array([[a[0] for a in r] for r in out])
    g = np.random.default_rng(7)
    print(hazard, tier, count, dict(zip(ARMS, x.mean(0).round(1))))
    print("  called share of floor-rounds", {a: round(np.mean([r[j][1] for r in out]), 3) for j, a in enumerate(ARMS) if a.startswith("alarm")})
    reasons = {}
    for r in out:
        for k, v in r[1][2].items():
            reasons[k] = reasons.get(k, 0) + v
    print("  alarm reasons", reasons)
    for j in range(1, len(ARMS)):
        report(f"{ARMS[j]}-nearest", x[:, j] - x[:, 0], g)
    report("alarm_fair-alarm_facts", x[:, 3] - x[:, 1], g)
