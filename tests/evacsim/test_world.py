from collections import Counter

import numpy as np

from evacsim.ceiling import ceiling
from evacsim.policies import rollout
from evacsim.world import Building, HazardTimeline, Job, Layout, Simulator, injury_roll

INF = float("inf")


def scenario(people, *, stair_capacity=3, landing_space=3, deadlines=None, block=INF, crews=(), injury_seed=0):
    # Ground landing 0 joins upper landing 3. Ground exit 2 is two corridor hops away.
    layout = Layout((0, 0, 0, 1, 1, 1), ("landing", "corridor", "exit", "landing", "room", "room"),
                    ((0, 1, 6), (1, 2, 6), (3, 4, 6), (3, 5, 6)), ((0, 3),),
                    ((stair_capacity,),), (landing_space, 0, 0, landing_space, 0, 0),
                    ((2, 3),), ((3, 3),), 24)
    building = Building(layout, tuple(people), crew_starts=crews)
    timeline = HazardTimeline("fire", deadlines or (INF,) * 6, (block,), injury_seed=injury_seed)
    return building, Simulator(building, timeline)


def ids(sim, node):
    return [person.id for person in sim.queues[node]]


def test_fifo_and_one_hop():
    _, sim = scenario([(4, False), (3, False), (3, False)], stair_capacity=1, landing_space=6)
    sim.step({1: {3: "down", 4: 3}})
    assert ids(sim, 0) == [1]
    assert ids(sim, 3) == [2, 0]
    sim.step({0: {0: 2}})
    assert ids(sim, 1) == [1]
    assert ids(sim, 0) == [2]
    assert ids(sim, 3) == [0]
    assert sim.result()["saved"] == 0


def test_head_that_does_not_fit_closes_queue():
    _, sim = scenario([(3, False), (3, False), (3, False)], stair_capacity=1, landing_space=10)
    sim.step({1: {3: "down"}})
    assert ids(sim, 0) == [0]
    assert ids(sim, 3) == [1, 2]


def test_shared_stair_capacity_and_safety_direction_before_reverse():
    _, sim = scenario([(0, False), (3, False)], stair_capacity=1, landing_space=6)
    sim.step({0: {0: "up"}, 1: {3: "down"}})
    assert ids(sim, 0) == [0, 1]
    assert ids(sim, 3) == []


def test_landing_priority_and_no_displacement():
    _, sim = scenario([(0, True), (1, False), (3, False), (1, False)], landing_space=2)
    other = sim.clone()
    orders = {0: {1: 0}, 1: {3: "down"}}
    sim.step(orders, {"priority": {0: "through"}})
    other.step(orders, {"priority": {0: "floor"}})
    assert ids(sim, 0) == [0, 2]
    assert ids(sim, 1) == [1, 3]
    assert ids(other, 0) == [0, 1]
    assert ids(other, 3) == [2]


def test_casualty_does_not_block_movers_or_resume_walking():
    _, sim = scenario([(3, True), (3, False)], landing_space=6)
    sim.step({})
    sim.step({1: {3: "down"}})
    assert ids(sim, 3) == [0]
    assert ids(sim, 0) == [1]
    sim.step({})
    assert ids(sim, 3) == [0]
    assert ids(sim, 0) == [1]


def test_grace_departure_but_no_entry_at_deadline():
    building, sim = scenario([(0, False), (1, False), (3, False)],
                             landing_space=6, deadlines=(0, INF, INF, INF, INF, INF))
    sim.step({0: {0: 2, 1: 0}, 1: {3: "down"}})
    assert ids(sim, 1) == [1, 0]
    assert ids(sim, 3) == [2]
    assert sim.result()["lost"] == 0
    assert ceiling(building, sim.timeline) == 2


def test_grace_exit_and_deadline_loss_are_after_movement():
    _, sim = scenario([(2, True), (2, False), (4, False)],
                      deadlines=(INF, INF, 0, INF, 0, INF))
    sim.step({0: {2: 2}})
    assert sim.result() == {"saved": 1, "lost": 2, "remaining": 0, "total": 3,
                            "illegal": {}, "rounds": 1, "assisted_saved": 0,
                            "injured_saved": 0, "crews_lost": 0, "impossible_jobs": 0}


def test_carry_timing_and_half_speed_stairs():
    _, sim = scenario([(4, True)], landing_space=6, crews=(2,))
    sim.step({}, {"jobs": {0: (Job("carry", 4),)}})
    journey = [1]
    carrying = [False]
    while not sim.done:
        sim.step({})
        journey.append(sim.crews[0].node)
        carrying.append(sim.crews[0].cargo is not None)
    assert journey == [1, 0, 3, 4, 4, 3, 0, 1, 2, 2]
    assert carrying == [False] * 4 + [True] * 5 + [False]
    assert (sim.saved, sim.lost, sim.assisted_saved, sim.round) == (1, 0, 1, 10)

    _, sim = scenario([(3, True)], landing_space=6, crews=(3,))
    sim.step({}, {"jobs": {0: (Job("carry", 3),)}})
    assert sim.crews[0].cargo is not None
    sim.step({})
    assert sim.crews[0].node == 3
    sim.step({})
    assert sim.crews[0].node == 0


def test_carry_uses_three_units_of_stair_and_landing_capacity():
    _, sim = scenario([(3, True), (3, False), (0, True)], landing_space=4, crews=(3,))
    sim.step({}, {"jobs": {0: (Job("carry", 3),)}})
    sim.step({})
    sim.step({1: {3: "down"}})
    assert sim.crews[0].node == 0
    assert ids(sim, 0) == [2]
    assert ids(sim, 3) == [1]
    sim.step({1: {3: "down"}})
    assert ids(sim, 0) == [2, 1]


def test_crew_loss_with_cargo_and_an_impossible_job_count():
    _, sim = scenario([(4, True)], crews=(4,), deadlines=(INF, INF, INF, 1, 1, INF))
    sim.step({}, {"jobs": {0: (Job("carry", 4),)}})
    assert sim.crews[0].cargo is not None
    sim.step({})
    assert sim.crews == {}
    assert (sim.saved, sim.lost, sim.crews_lost, sim.impossible_jobs) == (0, 1, 1, 1)


def test_carrying_crew_ignores_new_orders_and_clone_and_snapshot_are_independent():
    _, sim = scenario([(4, True), (5, True)], crews=(4,), landing_space=6)
    original = (Job("carry", 4), Job("carry", 5))
    sim.step({}, {"jobs": {0: original}})
    fork = sim.clone()
    restored = Simulator.from_observation(sim.overseer_observation(), sim.timeline)
    assert restored.crews == fork.crews == sim.crews
    assert restored.total == 2
    fork.step({})
    fork.step({})
    fork.step({}, {"jobs": {0: (Job("clear", 0),)}})
    assert fork.crews[0].cargo == sim.crews[0].cargo
    assert fork.crews[0].jobs == sim.crews[0].jobs == original[1:]
    assert sim.crews[0].node == 4 and fork.crews[0].node == 1
    assert restored.crews == sim.crews


def test_queued_job_begins_between_overseer_turns():
    _, sim = scenario([(2, True), (2, True)], crews=(2,))
    job = Job("carry", 2)
    sim.step({}, {"jobs": {0: (job, job)}})
    sim.step({})
    assert sim.saved == 1 and sim.crews[0].jobs == (job,)
    sim.step({})
    assert sim.crews[0].cargo.id == 1 and not sim.crews[0].jobs
    sim.step({})
    assert sim.saved == 2


def test_repair_requires_four_crew_rounds_and_reopens_next_round():
    for count, elapsed in ((1, 4), (2, 2)):
        _, sim = scenario([(3, False)], crews=(0,) * count, block=0, landing_space=6)
        sim.step({1: {3: "down"}}, {"jobs": {i: (Job("clear", 0),) for i in range(count)}})
        restored = Simulator.from_observation(sim.overseer_observation(), sim.timeline)
        assert restored.repairs == sim.repairs == {0: count}
        for _ in range(elapsed - 1):
            sim.step({})
        assert ids(sim, 3) == [0]
        assert sim.round == elapsed
        assert sim.overseer_observation().stair_open[0]
        assert sim.overseer_observation().cleared == {0}
        sim.step({})
        assert ids(sim, 0) == [0]


def test_blocked_hallway_uses_open_detour_and_clear_work_is_visible():
    layout = Layout((0, 0, 0, 0), ("corridor", "corridor", "corridor", "exit"),
                    ((0, 1, 4), (0, 2, 4), (1, 2, 4), (1, 3, 4)), (), (), (0,) * 4,
                    ((3, 4),), (), 20)
    building = Building(layout, ((0, False),), crew_starts=(0,))
    sim = Simulator(building, HazardTimeline("fire", (INF,) * 4, (), (0, INF, INF)))
    assert sim.floor_observation(0).hallway_open == {0: False, 1: True, 2: True}
    sim.step({0: {0: 3}}, {"jobs": {0: (Job("clear", 0),)}})
    assert ids(sim, 2) == [0]
    assert sim.floor_observation(0).repairs == {0: 1}


def test_paired_injury_luck_depends_on_person_and_round():
    seed = next(s for s in range(1000) if injury_roll(s, 0, 0) < int(0.05 * 2**32))
    _, stays = scenario([(1, False)], deadlines=(0, INF, INF, INF, INF, INF), injury_seed=seed)
    moves = stays.clone()
    same_exposure = stays.clone()
    stays.step({})
    same_exposure.step({0: {1: 0}})
    moves.step({0: {1: 2}})
    assert stays.queues[1][0].injured and same_exposure.queues[1][0].injured
    assert not moves.queues[2][0].injured


def test_block_is_binding_in_its_round():
    _, sim = scenario([(3, False)], block=0)
    sim.step({1: {3: "down"}})
    assert ids(sim, 3) == [0]


def test_illegal_entries_counted_and_old_order_survives():
    _, sim = scenario([(3, False), (3, False)], stair_capacity=1, landing_space=6)
    sim.step({5: {}, 0: {0: "down", 3: 2}, 1: {3: "down"}},
             {"priority": {5: "floor", 3: []},
              "directives": {9: {}, 1: {"use": [2]}, 0: {"use": [2]}}})
    sim.step({1: {3: []}}, {"priority": {3: "floor"}})
    assert ids(sim, 0) == [0, 1]
    assert sim.illegal == Counter(floor=1, empty_node=1, floor_node=1, priority=2,
                                  directive_floor=1, directive=1, floor_target=1, overseer_round=1)


def test_clone_independence_and_building_json_round_trip():
    building, sim = scenario([(3, False)], landing_space=6)
    fork = sim.clone()
    fork.step({1: {3: "down", 4: []}}, {"directives": {0: {"use": [2]}}, "priority": {0: "floor"}})
    assert ids(sim, 3) == [0]
    assert sim.round == 0
    assert sim.result()["illegal"] == {}
    assert not sim.orders and not sim.directives and not sim.priorities and not sim.history
    assert Building.from_json(building.to_json()) == building
    assert Building(building.layout, building.people, 999).layout_hash == building.layout_hash
    assert rollout(sim, "no_crews", np.random.default_rng(0))["saved"] == 1


def test_floor_view_keeps_remote_crew_orders_private():
    _, sim = scenario([(4, True), (1, True)], crews=(0,))
    local = Job("carry", 1)
    remote = Job("carry", 4)
    sim.apply_overseer({"jobs": {0: (remote, local)}})
    assert sim.overseer_observation().crews[0].jobs == (remote, local)
    assert sim.floor_observation(0).crews[0].jobs == (local,)
    assert not sim.floor_observation(1).crews
