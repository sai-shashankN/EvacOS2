import numpy as np

from evacsim.generator import generate
from evacsim.hazards import gas_rates, heavy_probability, sample_future
from evacsim.world import HOLD, Simulator


def sims(n=12):
    for seed in range(100_600, 100_600 + n):
        case = generate(seed, "gas", "medium")
        yield case, Simulator(case.building, case.timeline)


def test_both_exits_and_terrace_are_safe():
    case, sim = next(sims())
    layout = case.building.layout
    assert set(sim._sinks) == {n for n, _ in layout.exits + layout.terrace}


def test_drift_is_hidden_and_only_arrived_gas_is_visible():
    for case, sim in sims(4):
        for _ in range(8):
            sim.step({})
        whole = sim.overseer_observation()
        assert "drift" not in vars(whole)
        assert whole.gas_seen == {n: d for n, d in enumerate(case.timeline.deadlines) if d <= sim.round}
        for floor, nodes in enumerate(case.building.layout.floor_nodes):
            assert set(sim.floor_observation(floor).gas_seen) <= set(nodes)


def test_drift_is_inferred_and_calibrated():
    chances, heavy = [], []
    for case, sim in sims(120):
        seen = {n: d for n, d in enumerate(case.timeline.deadlines) if d <= 14}
        chances.append(heavy_probability(case.building.layout, seen, 14))
        heavy.append(case.timeline.drift == "heavy")
    chances, heavy = np.array(chances), np.array(heavy)
    assert np.mean((chances > 0.5) == heavy) > 0.8
    assert abs(chances.mean() - heavy.mean()) < 0.1
    sure = chances > 0.9
    assert heavy[sure].mean() > 0.85


def test_sampled_future_keeps_the_past():
    rng = np.random.default_rng(0)
    for case, sim in sims(4):
        for _ in range(6):
            sim.step({})
        whole = sim.overseer_observation()
        future = sample_future(whole, rng)
        for node, deadline in enumerate(future.deadlines):
            assert deadline == whole.gas_seen[node] if node in whole.gas_seen else deadline > sim.round


def test_heavy_gas_sinks_faster_than_it_rises():
    _, up, down = gas_rates("heavy")
    assert down > up and gas_rates("light")[1:] == (down, up)


def test_random_play_keeps_the_count():
    from evacsim.policies import _dispatch, random_legal
    for _, sim in sims(4):
        rng = np.random.default_rng(1)
        while not sim.done:
            _dispatch(sim, "local")
            sim.step({f: random_legal(sim.floor_observation(f), rng) for f in range(len(sim.layout.floor_nodes))})
        assert not sim.illegal and HOLD


def test_a_reply_has_room_for_every_floor():
    """The limit once counted only group lines, which cut every reply after four floors."""
    from evacsim.gas_team import clear_messages, director_messages, walkers
    from evacsim.llm import reply_limit
    case = generate(100600, "gas", "hard")
    sim = Simulator(case.building, case.timeline)
    asked = sum(bool(walkers(sim, f)) for f in range(len(sim.layout.floor_nodes)))
    assert asked > 4
    assert reply_limit(clear_messages(sim, None)) == 24 + 8 * asked
    assert reply_limit(director_messages(sim, None)) == 24 + 8 * len(sim.layout.floor_nodes)
