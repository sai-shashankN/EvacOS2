import argparse
from dataclasses import replace

import numpy as np
import pytest

from evacsim.evaluate_floors import _key, _model_rollouts, _prompts, _Replies, _scripted, _seed_range, main
from evacsim.floor_agent import build_prompt, first_option, nearest, parse_reply
from evacsim.generator import generate
from evacsim.policies import _dispatch, balance, rollout
from evacsim.world import HOLD, Person, Simulator


@pytest.mark.parametrize("hazard", ["fire", "flood"])
def test_prompt_ignores_future_and_other_floors(hazard):
    case = generate(109000, hazard, "medium")
    sim = Simulator(case.building, case.timeline)
    floor = 1
    layout = sim.layout
    local = set(layout.floor_nodes[floor])
    timeline = replace(
        case.timeline,
        deadlines=tuple((d + 3 if d > 0 else d) if node in local else 0
                        for node, d in enumerate(case.timeline.deadlines)),
        block_rounds=tuple((r + 3 if r > 0 else r) if local.intersection((a, b)) else 0
                           for (a, b, _), r in zip(layout.segments, case.timeline.block_rounds)),
        hallway_rounds=tuple((r + 3 if r > 0 else r) if a in local else 0
                             for (a, _, _), r in zip(layout.hallways, case.timeline.hallway_rounds)),
        injury_seed=case.timeline.injury_seed ^ 123,
    )
    modified = Simulator(case.building, timeline)
    remote = layout.floor_nodes[0][0]
    modified.queues[remote].append(Person(0, 10_000, False))
    modified.orders[remote] = HOLD
    modified.crews.clear()

    assert sim.overseer_observation() != modified.overseer_observation()
    assert build_prompt(sim.floor_observation(floor), 22) == build_prompt(modified.floor_observation(floor), 22)


@pytest.mark.parametrize("hazard", ["fire", "flood"])
def test_every_option_translates_to_legal_orders_and_nearest_ignores_shuffle(hazard):
    checked = 0
    seen = set()
    for seed in range(109000, 109006):
        case = generate(seed, hazard, "medium")
        sim = Simulator(case.building, case.timeline)
        rng = np.random.default_rng(seed)
        while not sim.done:
            _dispatch(sim, "local")
            actions = {}
            for floor, obs, prompt in _prompts(sim, seed):
                other = build_prompt(obs, int(rng.integers(2**32)))
                assert nearest(prompt) == nearest(other)
                assert first_option(prompt) == prompt.orders(dict.fromkeys(prompt.groups, next(iter(prompt.options))))
                for option_id, option in prompt.options.items():
                    orders, stats = parse_reply("\n".join(f"{g} -> {option_id}" for g in prompt.groups), prompt)
                    assert stats["valid"] == len(prompt.groups)
                    sim._update_orders({floor: orders})
                    for group in prompt.groups.values():
                        checked += 1
                        order = orders[group.node]
                        if group.node != option.node:
                            assert order == option.node
                        elif option.direction:
                            assert order == option.direction
                            seen.add(option.direction)
                        elif option.sink:
                            assert order == option.node
                            seen.add("sink")
                # Mix options so the test visits wrong-way landings and gets to safety.
                if sim.round % 7 == 0:
                    actions[floor] = prompt.orders({g: rng.choice(list(prompt.options)) for g in prompt.groups})
                else:
                    actions[floor] = balance(obs)
            sim.step(actions)
            assert not sim.illegal
    assert checked > 1_000
    assert {"up", "down", "sink"} <= seen


@pytest.mark.parametrize("hazard", ["fire", "flood"])
def test_prompt_capacities_and_blockages_are_floor_local(hazard):
    case = generate(109001, hazard, "medium")
    sim = Simulator(case.building, case.timeline)
    floor = 1
    obs = sim.floor_observation(floor)
    layout = sim.layout
    stair = layout.stairs[0]
    landing = stair[floor]
    next_edge = layout.stair_moves[landing, "up"][1]
    obs = replace(obs, stair_open=obs.stair_open | {next_edge: False})
    prompt = build_prompt(obs, 2)
    options = {option.direction: option for option in prompt.options.values() if option.node == landing}
    assert set(options) == {"up", "down"}
    assert options["up"].blocked
    assert options["down"].blocked == (not obs.stair_open[layout.stair_moves[landing, "down"][1]])
    for name, option in prompt.options.items():
        state = "blocked" if option.blocked else "open"
        assert f"\n{name}: {option.capacity} people per round, {state}\n" in prompt.messages[1]["content"]
    if hazard == "fire":
        assert options["up"].capacity == layout.segments[next_edge][2]
        assert options["down"].capacity == min(layout.stair_capacities[0][:floor])
    else:
        down_edge = layout.stair_moves[landing, "down"][1]
        terrace = dict(layout.terrace)
        expected = (min(*layout.stair_capacities[0][floor:], terrace[stair[-1]])
                    if stair[-1] in terrace else layout.segments[next_edge][2])
        assert options["up"].capacity == expected
        assert options["down"].capacity == layout.segments[down_edge][2]
    assert build_prompt(obs, 2) == prompt
    assert len({tuple(build_prompt(obs, seed).options.values()) for seed in range(12)}) > 1


def test_parser_counts_malformed_missing_and_duplicate_lines():
    case = generate(109002, "fire", "medium")
    obs = Simulator(case.building, case.timeline).floor_observation(1)
    prompt = build_prompt(obs, 7)
    assert len(prompt.groups) >= 4
    one, two = list(prompt.options)[:2]
    reply = f"""
```text
- **G1** → `{one.upper()}`
2. g2 : Hold
  * `g3`->`{two}`.
g1 -> {two}
g99 -> {one}
g4 -> stair99-down
g4 -> {one}
This is not an order.
```
"""
    actions, stats = parse_reply(reply, prompt)
    assert actions == prompt.orders({"g1": one, "g2": HOLD, "g3": two})
    assert stats == dict(valid=3, unknown_group=1, unknown_option=1, unparseable=1,
                         missing_group=len(prompt.groups) - 3, duplicate_group=2)
    actions, stats = parse_reply(f"g1: {one}, g2 -> {two}; g3: hold", prompt)
    assert actions == prompt.orders({"g1": one, "g2": two, "g3": HOLD})
    assert stats["unparseable"] == 0
    for empty in ("", "  \n\n", None):
        actions, stats = parse_reply(empty, prompt)
        assert actions == {}
        assert stats["missing_group"] == len(prompt.groups)
        assert sum(stats.values()) == stats["missing_group"]


def test_lockstep_balance_oracle_and_v1_match():
    cases = [generate(seed, hazard, tier) for seed in (109003, 109004)
             for hazard in ("fire", "flood") for tier in ("medium", "hard")]
    answers = {}
    expected = []
    for case in cases:
        sim = Simulator(case.building, case.timeline)
        while not sim.done:
            _dispatch(sim, "local")
            actions = {}
            for floor, obs, prompt in _prompts(sim, case.building.seed):
                action = actions[floor] = balance(obs)
                lines = []
                for group_id, group in prompt.groups.items():
                    order = action[group.node]
                    choice = HOLD if order == HOLD else next(
                        oid for oid, option in prompt.options.items() if option.order(group.node) == order
                    )
                    lines.append(f"{group_id} -> {choice}")
                key, text = _key(prompt.messages), "\n".join(lines)
                assert answers.setdefault(key, text) == text
            sim.step(actions)
        legacy = rollout(Simulator(case.building, case.timeline), "local", np.random.default_rng(9))
        scripted = _scripted((case, "balance"))
        assert sim.result() == legacy
        assert {key: scripted[key] for key in legacy} == legacy
        expected.append(legacy)

    class BalanceGenerator:
        def __init__(self):
            self.seen = set()
            self.rounds = []
            self.batch_sizes = []

        def generate(self, messages):
            keys = [_key(chat) for chat in messages]
            assert len(set(keys)) == len(keys)
            assert not (set(keys) & self.seen)
            self.seen.update(keys)
            rounds = {key[-1][1].split("Round ", 1)[1].split(" ", 1)[0] for key in keys}
            assert len(rounds) == 1
            self.rounds.append(int(rounds.pop()))
            self.batch_sizes.append(len(keys))
            return [answers[key] for key in keys]

    generator = BalanceGenerator()
    replies = _Replies(generator)
    results = _model_rollouts(cases + cases[:1], "llm3b", replies)
    assert generator.rounds == sorted(set(generator.rounds))
    assert generator.batch_sizes[0] > max(len(case.building.layout.floor_nodes) for case in cases)
    assert replies.stats()["decisions"] > replies.stats()["unique_prompts"] == len(answers)
    for actual, target in zip(results, expected + expected[:1]):
        assert {key: actual[key] for key in target} == target
        assert actual["decisions"]["balance_matches"] == actual["decisions"]["groups"]
        assert actual["line_stats"]["valid"] == actual["decisions"]["groups"]


def test_repaired_missing_orders_use_nearest():
    case = generate(109005, "fire", "medium")

    class EmptyGenerator:
        def generate(self, messages):
            return [""] * len(messages)

    repaired, = _model_rollouts([case], "llm3b_repaired", _Replies(EmptyGenerator()))
    scripted = _scripted((case, "nearest"))
    assert {key: repaired[key] for key in ("saved", "lost", "walkers_saved", "casualties_saved")} == {
        key: scripted[key] for key in ("saved", "lost", "walkers_saved", "casualties_saved")
    }
    assert repaired["line_stats"]["missing_group"] == repaired["decisions"]["groups"]


def test_seed_range_and_test_split_lock(tmp_path):
    assert list(_seed_range("109000-109005")) == list(range(109000, 109006))
    with pytest.raises(argparse.ArgumentTypeError):
        _seed_range("109005-109000")
    out = ["--fake", "--out", str(tmp_path / "x.json")]
    for value in ("200000", "199999-200000", "209999-210000"):
        with pytest.raises(SystemExit):
            main(["--seeds", value, *out])
    with pytest.raises(SystemExit):
        main(["--seeds", "109000", "--final-test", *out])
    assert not list(tmp_path.iterdir())
