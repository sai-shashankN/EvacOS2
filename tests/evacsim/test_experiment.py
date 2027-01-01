from dataclasses import replace
from math import inf

import numpy as np
import pytest

from evacsim.evaluate import main
from evacsim.generator import SPLITS, _layout_and_people, generate
from evacsim.hazards import generate_timeline, sample_future
from evacsim.policies import (
    OVERSEERS, RULES, RescueBoard, SearchBudget, _candidate_plans, _rule_plan,
    random_legal, rollout, search,
)
from evacsim.world import Building, HazardTimeline, Job, Layout, Simulator


def test_determinism_and_no_hidden_state_in_observations_or_fair_decision():
    generated = generate(100002, "fire", "medium")
    assert generated == generate(100002, "fire", "medium")
    timeline = generated.timeline
    second_timeline = replace(timeline,
                              deadlines=tuple(value if value == 0 else value + 3 for value in timeline.deadlines),
                              block_rounds=tuple(value if value == 0 else value + 5 for value in timeline.block_rounds),
                              hallway_rounds=tuple(value if value == 0 else value + 7 for value in timeline.hallway_rounds),
                              injury_seed=timeline.injury_seed ^ 1)
    assert timeline != second_timeline
    first = Simulator(generated.building, timeline)
    second = Simulator(replace(generated.building, seed=884), second_timeline)
    assert first.overseer_observation() == second.overseer_observation()
    for floor in range(len(first.layout.floor_nodes)):
        obs = first.floor_observation(floor)
        assert obs == second.floor_observation(floor)
        assert set(obs.conditions) == set(first.layout.floor_nodes[floor])
        assert all(floor in (first.layout.floors[first.layout.segments[i][0]],
                             first.layout.floors[first.layout.segments[i][1]]) for i in obs.stair_open)
        assert not hasattr(obs.layout, "seed") and not hasattr(obs.layout, "people")
    budget = SearchBudget(6, 2)
    assert search(first.overseer_observation(), np.random.default_rng(11), budget) == search(
        second.overseer_observation(), np.random.default_rng(11), budget)
    assert rollout(first.clone(), "fair", np.random.default_rng(99), budget) == rollout(
        first.clone(), "fair", np.random.default_rng(99), budget)


@pytest.fixture
def hazard_layout():
    return Layout((0, 0, 1, 1), ("room", "landing", "landing", "landing"),
                  ((0, 1, 6), (2, 3, 6)), ((1, 2),), ((5,),), (0, 8, 8, 8),
                  ((1, 5),), ((2, 5),), 30)


def test_sample_fire_matches_conditional_generator(hazard_layout):
    building = Building(hazard_layout, ((0, False),))
    observed = Simulator(building, HazardTimeline("fire", (0, 3, inf, inf), (inf,)))
    observed.round = 4
    snapshot = observed.overseer_observation()
    rng = np.random.default_rng(123)
    truth, sampled = [], []
    for seed in range(10000):
        timeline = generate_timeline(hazard_layout, "fire", seed)
        if timeline.deadlines[1] <= 4 < timeline.deadlines[2] and timeline.block_rounds[0] > 4:
            truth.append((timeline.deadlines[2] <= 9, timeline.block_rounds[0] <= 30))
    assert len(truth) >= 1200
    for _ in range(len(truth) * 4):
        timeline = sample_future(snapshot, rng)
        sampled.append((timeline.deadlines[2] <= 9, timeline.block_rounds[0] <= 30))
    assert np.max(abs(np.mean(truth, axis=0) - np.mean(sampled, axis=0))) < 0.05


def test_sample_flood_matches_conditional_generator(hazard_layout):
    building = Building(hazard_layout, ((0, False),))
    observed = Simulator(building, HazardTimeline("flood", (12, 12, 21, 21), (inf,)))
    observed.round = 18
    snapshot = observed.overseer_observation()
    rng = np.random.default_rng(483)
    truth, sampled = [], []
    for seed in range(2100):
        timeline = generate_timeline(hazard_layout, "flood", seed)
        if 18 < timeline.deadlines[2] <= 21:
            truth.append(timeline.deadlines[2])
    assert len(truth) >= 450
    for _ in range(len(truth) * 3):
        timeline = sample_future(snapshot, rng)
        assert 18 < timeline.deadlines[2] <= 21
        sampled.append(timeline.deadlines[2])
    assert abs(np.mean(truth) - np.mean(sampled)) < 0.1


def test_split_disjointness_and_sample_layout_uniqueness():
    sets = [set(values) for values in SPLITS.values()]
    assert sum(map(len, sets)) == len(set.union(*sets)) == 120_000
    # Check train and dev geometry without running or opening any test case.
    seeds = [*SPLITS["train"][:24], *SPLITS["dev"][:24]]
    layouts = [_layout_and_people(seed, tier, np.random.default_rng(seed)).layout_hash
               for seed in seeds for tier in ("easy", "medium", "hard")]
    assert len(set(layouts)) == len(layouts) == 144


def test_policies_are_bounded_by_ceiling_on_40_buildings():
    budget = SearchBudget(6, 1)
    for i in range(40):
        hazard = ("fire", "flood")[i % 2]
        tier = ("medium", "hard")[i // 2 % 2]
        generated = generate(i, hazard, tier, skip_ceiling_filter=True)
        for policy in OVERSEERS + ("random", "wait"):
            floor = policy if policy in ("random", "wait") else "balance"
            overseer = policy if floor == "balance" else "no_crews"
            sim = Simulator(generated.building, generated.timeline)
            result = rollout(sim, overseer, np.random.default_rng(i), budget, floor)
            assert not result["illegal"], (i, policy, result)
            assert result["saved"] <= generated.ceiling_saved, (i, policy, result)


def test_test_split_is_locked(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--split", "test", "--out", "unused.json"])
    assert error.value.code == 2
    assert "requires --final" in capsys.readouterr().err


def test_futures_keep_cleared_blockages_open_and_sample_unknowns():
    generated = generate(100000, "fire", "medium")
    timeline = generated.timeline
    offset = len(timeline.block_rounds)
    sim = Simulator(generated.building, replace(
        timeline, block_rounds=(0, 0) + (inf,) * (offset - 2),
        hallway_rounds=(0, 0) + (inf,) * (len(timeline.hallway_rounds) - 2),
    ))
    sim.reopened = {0: 0, offset: 0}
    observation = sim.overseer_observation()
    rng = np.random.default_rng(4)
    futures = [sample_future(observation, rng) for _ in range(30)]
    assert all(f.block_rounds[:2] == f.hallway_rounds[:2] == (inf, 0) for f in futures)
    assert all(f.block_rounds[2] > 0 and f.hallway_rounds[2] > 0 for f in futures)
    assert len({f.block_rounds[2] for f in futures}) > 1
    assert len({f.hallway_rounds[2] for f in futures}) > 1
    assert len({f.injury_seed for f in futures}) == len(futures)
    assert not hasattr(observation, "injury_seed") and not hasattr(observation, "timeline")


def test_generator_loop_fraction_and_crew_counts():
    for tier, crews in (("easy", 1), ("medium", 2), ("hard", 3)):
        for seed in range(10):
            building = _layout_and_people(seed, tier, np.random.default_rng(seed))
            layout = building.layout
            counts = [sum(layout.floors[a] == floor for a, _, _ in layout.hallways)
                      for floor in range(len(layout.floor_nodes))]
            loops = sum(count == sum(layout.kinds[node] == "corridor" for node in nodes)
                        for count, nodes in zip(counts, layout.floor_nodes))
            assert 5 * loops >= 4 * len(layout.floor_nodes)
            assert len(building.crew_starts) == crews
            assert set(building.crew_starts) <= dict(layout.exits).keys()


def test_random_play_conserves_every_round():
    rng = np.random.default_rng(730)
    for seed in range(8):
        hazard = "fire" if seed % 2 == 0 else "flood"
        generated = generate(seed, hazard, "hard", skip_ceiling_filter=True)
        sim = Simulator(generated.building, generated.timeline)
        while not sim.done:
            if sim.round % 3 == 0:
                obs = sim.overseer_observation()
                jobs = [Job("carry", node) for node, queue in obs.people.items()
                        if any(person.casualty for person in queue)]
                jobs += [Job("clear", edge) for edge in sorted(obs.blocked)]
                if jobs:
                    sim.apply_overseer({"jobs": {i: tuple(jobs[k] for k in rng.integers(len(jobs), size=3))
                                               for i in sim.crews}})
            sim.step({floor: random_legal(sim.floor_observation(floor), rng)
                      for floor in range(len(sim.layout.floor_nodes))})
            active = [person.id for queue in sim.queues for person in queue]
            active += [crew.cargo.id for crew in sim.crews.values() if crew.cargo]
            assert len(active) == len(set(active))
            assert sim.saved + sim.lost + len(active) == sim.total


def test_test_split_minimum_and_dev_file(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--split", "test", "--final", "--n", "149", "--out", "unused.json"])
    assert error.value.code == 2
    assert "at least 150" in capsys.readouterr().err


def test_search_compares_the_same_crew_queues_with_and_without_stair_advice():
    generated = generate(100001, "fire", "hard")
    sim = Simulator(generated.building, generated.timeline)
    observation = sim.overseer_observation()
    board = RescueBoard(observation, {})
    budget = SearchBudget()
    with_advice = _candidate_plans(board, np.random.default_rng(4), np.random.default_rng(5),
                                   budget.candidates, False)
    crews_only = _candidate_plans(board, np.random.default_rng(4), np.random.default_rng(5),
                                  budget.candidates, True)
    assert len(with_advice) == len(crews_only) == 24 and budget.futures == 4
    assert [plan["jobs"] for plan in with_advice] == [plan["jobs"] for plan in crews_only]
    assert all("directives" not in plan for plan in crews_only)
    for rule in RULES:
        queues = _rule_plan(rule, board)
        assert {"jobs": queues} in with_advice
        jobs = [job for queue in queues.values() for job in queue]
        assert len(jobs) == len(set(jobs))


def test_injury_seed_depends_only_on_the_supplied_hazard_seed(hazard_layout):
    other_layout = replace(hazard_layout, kinds=("corridor",) * 4)
    fire = generate_timeline(hazard_layout, "fire", 104)
    flood = generate_timeline(other_layout, "flood", 104)
    assert fire.injury_seed == flood.injury_seed
    assert fire.injury_seed != generate_timeline(hazard_layout, "fire", 105).injury_seed
