"""Score overseer prompt versions offline on saved alarm moments (dev seeds). Steps: collect, ask, report."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json, pickle, sys
import numpy as np
from evacsim.evaluate_floors import _prompts
from evacsim.oncall import Alarm, facts_choices, onward, distance_to_safety, visible_map, overseer_messages, OVERSEER_SYSTEM
from evacsim.world import Simulator

CALLS, REPLIES = "evacsim/runs/bench_calls.pkl", "evacsim/runs/bench_replies.json"

THINK = OVERSEER_SYSTEM.replace(
    "Reply with exactly one line per group and nothing else, using the format group -> option or group -> hold.",
    "First think in at most four short sentences: are any orders going to a dead end, which line will be long, and is "
    "another route faster even counting its longer walk. Then write ORDERS: on its own line, followed by exactly one line "
    "per group in the format group -> option or group -> hold.")
CARE = (" The floor agent is usually right, so only change an order when it goes to a dead end, or when its line costs more "
        "rounds than the extra walk to another option. Moving only some of the groups is often better than moving all of them.")


def with_lines(prompt, choices, messages):
    """Add how many people the floor agent is sending to each option and how many rounds that line takes."""
    load = {}
    for g, c in choices.items():
        load[c] = load.get(c, 0) + prompt.groups[g].size
    rows = []
    for line in messages[1]["content"].splitlines():
        label = line.split(":")[0]
        if label in prompt.options and prompt.options[label].toward_safety:
            n = load.get(label, 0)
            line += f"; the floor agent sends {n} people here, about {-(-n // prompt.options[label].capacity)} rounds to pass"
        rows.append(line)
    return [messages[0], {"role": "user", "content": "\n".join(rows)}]


def version(name, sim, floor, prompt, choices, remaining, why):
    m = overseer_messages(sim, floor, prompt, choices, remaining, why)
    if name != "v1":
        m = with_lines(prompt, choices, m)
    system = {"v1": OVERSEER_SYSTEM, "v2_lines": OVERSEER_SYSTEM, "v3_care": OVERSEER_SYSTEM + CARE,
              "v4_think": THINK, "v5_think_care": THINK + CARE}[name]
    user = m[1]["content"]
    if "think" in name:
        user = user.rsplit("\n", 1)[0] + "\nThink briefly, then write ORDERS: and one line for each group."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def orders_text(reply):
    return reply.rsplit("ORDERS", 1)[-1].lstrip(":* \n") if "ORDERS" in reply else reply


def collect(first, count, limit, path=CALLS, hazards=("fire",)):
    from random import Random
    from evacsim.evaluate_oncall import Models, make_case
    from evacsim.floor_agent import _parse_choices
    from evacsim.policies import _dispatch
    with ProcessPoolExecutor(12, mp_context=get_context("spawn")) as pool:
        cases = list(pool.map(make_case, [(s, h, t) for h in hazards for t in ("medium", "hard") for s in range(first, first + count)]))
    models = Models({"3b": "evacsim/runs/sft_grpo/checkpoint-200"}, {"3b": 13_000})
    sims, alarms, calls = [Simulator(c.building, c.timeline) for c in cases], [Alarm() for _ in cases], []
    while any(not s.done for s in sims):
        items = []
        for i, s in enumerate(sims):
            if not s.done:
                _dispatch(s, "local")
                items += [(i, f, o, p) for f, o, p in _prompts(s, cases[i].building.seed)]
        print("round", max(s.round for s in sims), "running", sum(not s.done for s in sims), "asks", len(items), flush=True)
        replies = models.ask("3b", [p.messages for *_, p in items]) if items else []
        picks = {}
        for (i, f, o, p), r in zip(items, replies):
            picks.setdefault(i, []).append(((f, o, p), _parse_choices(r, p)[0]))
        for i, s in enumerate(sims):
            if s.done:
                continue
            rows = picks.get(i, [])  # nobody left to order still needs a step, or the loop never ends
            ch = {x[0]: c for x, c in rows}
            for f, (_, why) in alarms[i].check(s, [x for x, _ in rows], ch).items():
                if why:
                    snap = s.clone(); snap._routes_cache = {}
                    calls.append((snap, cases[i].building.seed, f, ch[f], sorted(why)))
            s.step({x[0]: x[2].orders(c) for x, c in rows})
    print("alarm moments", len(calls))
    Random(1).shuffle(calls)
    pickle.dump(calls[:limit], open(path, "wb"))


def restore(call):
    sim, seed, floor, choices, why = call
    prompt = next(p for f, _, p in _prompts(sim, seed) if f == floor)
    return sim, seed, floor, prompt, choices, why, onward(sim, prompt, distance_to_safety(sim, *visible_map(sim)))


def ask(model, names):
    import os, re, time
    tag = os.environ.get("TAG", "")  # keeps replies of trained models apart
    from evacsim import llm
    from evacsim.llm4 import FourBitFloorModel
    calls = [restore(c) for c in pickle.load(open(CALLS, "rb"))]
    m = FourBitFloorModel(model, token_budget=2600)
    try: out = json.load(open(REPLIES))
    except FileNotFoundError: out = {}
    plain = llm.reply_limit
    for name in names:
        llm.reply_limit = (lambda chat: plain([{"role": "user", "content": re.sub(r"\nThink briefly.*", "", chat[-1]["content"])}]) + 170) if "think" in name else plain
        t = time.time()
        out[tag + name] = m.generate([version(name, s, f, p, c, r, w) for s, _, f, p, c, w, r in calls])
        print(name, len(calls), "calls", round(time.time() - t), "s", flush=True)
        json.dump(out, open(REPLIES, "w"))


def value(task):
    from evacsim.experiments.oncall_room import candidates
    from random import Random
    from evacsim.floor_agent import _parse_choices
    from evacsim.hazards import sample_future
    from evacsim.reward import rollout_value
    call, replies = task
    sim, seed, floor, prompt, choices, why, rem = restore(call)
    whole = sim.overseer_observation()
    npr = np.random.default_rng([seed, sim.round, floor, 99])
    worlds = [Simulator.from_observation(whole, sample_future(whole, npr)) for _ in range(16)]
    v = lambda o: np.array([rollout_value(w, floor, o) for w in worlds])
    keep = v(prompt.orders(choices))
    out = {"facts": (v(prompt.orders(facts_choices(prompt, rem))) - keep).mean()}
    # pick on the first 8 futures, score on the other 8, so the best script is not flattered
    obs = sim.floor_observation(floor)
    c = [v(o) - keep for o in candidates(obs, prompt, sim._routes_cache, Random(seed))]
    b = max(c, key=lambda x: x[:8].mean())
    out["fair"] = b[8:].mean() if b[:8].mean() > 0 else 0.0
    info = {}
    for name, r in replies.items():
        new, st = _parse_choices(orders_text(r), prompt)
        out[name] = (v(prompt.orders(choices | new)) - keep).mean()
        info[name] = (sum(new.get(g, x) != x for g, x in choices.items()), len(choices), st["missing_group"])
    return why, out, info


def report():
    calls, rep = pickle.load(open(CALLS, "rb")), json.load(open(REPLIES))
    with ProcessPoolExecutor(16) as pool:
        rows = list(pool.map(value, [(c, {k: v[i] for k, v in rep.items()}) for i, c in enumerate(calls)], chunksize=4))
    g, table = np.random.default_rng(3), {}
    for title, sel in (("all", rows), ("dead end or stalled", [r for r in rows if r[0] != ["crowded"]]), ("crowded only", [r for r in rows if r[0] == ["crowded"]])):
        print(title, len(sel), "calls: mean value gain over keeping the 3B's orders (people plus earliness)")
        for n in ["facts", "fair", *rep]:
            x = np.array([r[1][n] for r in sel]); q = np.quantile(x[g.integers(len(x), size=(5000, len(x)))].mean(1), [.025, .975])
            table.setdefault(title, {})[n] = [float(x.mean()), float(q[0]), float(q[1])]
            extra = ""
            if n in rep:
                k = np.array([r[2][n] for r in sel]).sum(0); extra = f"changed {k[0] / k[1]:.0%} missing {k[2] / k[1]:.1%}"
            print(f"  {n:14} {x.mean():+.3f} [{q[0]:+.3f},{q[1]:+.3f}] helps {(x > .05).mean():.0%} hurts {(x < -.05).mean():.0%} {extra}")
    json.dump(table, open("evacsim/runs/bench_report.json", "w"))


if __name__ == "__main__":
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1)  # kill -USR1 PID prints where it is
    a = sys.argv
    {"collect": lambda: collect(*map(int, a[2:5]), *([a[5], a[6].split(",")] if len(a) > 5 else [])), "ask": lambda: ask(a[2], a[3:]), "report": report}[a[1]]()
