from math import inf

from evacsim.evaluate_floors import _prompts
from evacsim.floor_agent import _nearest_choices
from evacsim.generator import generate
from evacsim.oncall import Alarm, distance_to_safety, facts_choices, onward, overseer_messages, visible_map
from evacsim.policies import _dispatch
from evacsim.world import Simulator


def states(seed=108403, hazard="fire"):
    case = generate(seed, hazard, "hard")
    sim, alarm = Simulator(case.building, case.timeline), Alarm()
    while not sim.done:
        _dispatch(sim, "local")
        prompts = list(_prompts(sim, seed))
        choices = {f: _nearest_choices(p) for f, _, p in prompts}
        yield sim, prompts, choices, alarm.check(sim, prompts, choices), alarm
        sim.step({f: p.orders(choices[f]) for f, _, p in prompts})


def test_alarm_catches_hidden_dead_end_and_facts_avoids_it():
    found = 0
    for sim, prompts, choices, called, alarm in states():
        for floor, _, prompt in prompts:
            if floor not in called or "dead end" not in called[floor][1]:
                continue
            remaining = called[floor][0]
            fixed = facts_choices(prompt, remaining)
            if any(rest < inf for rest in remaining.values()):
                found += 1
                assert all(remaining.get(c, 0) < inf for c in fixed.values())
            text = overseer_messages(sim, floor, prompt, choices[floor], remaining, alarm.last[floor])[1]["content"]
            assert "dead end" in text and all(f"{g} (" in text for g in prompt.groups)
    assert found


def test_alarm_ignores_the_hidden_future():
    """Same visible state, different future: the alarm facts must not change."""
    from dataclasses import replace
    checked = 0
    for sim, prompts, _, _, _ in states(hazard="flood"):
        other = sim.clone()
        later = tuple(d if d <= sim.round else d + 1000 for d in sim.timeline.deadlines)
        other.timeline = replace(sim.timeline, deadlines=later)
        if visible_map(other) == visible_map(sim):
            checked += 1
            for _, _, prompt in prompts:
                assert (onward(sim, prompt, distance_to_safety(sim, *visible_map(sim)))
                        == onward(other, prompt, distance_to_safety(other, *visible_map(other))))
    assert checked


def test_route_only_alarm_never_calls_for_crowding():
    full, routes = 0, 0
    case = generate(108403, "fire", "hard")
    sim, a, b = Simulator(case.building, case.timeline), Alarm(), Alarm(("dead end", "stalled"))
    while not sim.done:
        _dispatch(sim, "local")
        prompts = list(_prompts(sim, 108403))
        choices = {f: _nearest_choices(p) for f, _, p in prompts}
        everything, limited = a.check(sim, prompts, choices), b.check(sim, prompts, choices)
        assert set(limited) <= set(everything)
        assert all("crowded" not in why for _, why in limited.values())
        full, routes = full + len(everything), routes + len(limited)
        sim.step({f: p.orders(choices[f]) for f, _, p in prompts})
    assert 0 < routes < full
