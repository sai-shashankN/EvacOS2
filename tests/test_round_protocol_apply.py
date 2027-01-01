from __future__ import annotations

import pytest

from evacos_ma.env import EvacEnvironment
from evacos_ma.models import DisasterType, Elevator, HazardType, Occupancy
from evacos_ma.round_protocol import RoundProtocol
from evacos_ma.schemas.multi_agent import ActionBundleMA, ActionEnvelopeMA, ActionTypeMA


def _action(ep, action_type, arguments, agent_id="floor_0_agent"):
    return ActionEnvelopeMA(
        episode_id=ep.episode_id,
        round_id=ep.step,
        agent_id=agent_id,
        action_id=f"{agent_id}-{action_type.value}",
        action_type=action_type,
        arguments=arguments,
    )


def _fire_environment():
    env = EvacEnvironment(validate_population=True)
    episode_id, _ = env.reset_multi_agent("task_1_fire_easy", seed=42)
    return env, env.get_internal_state(episode_id)


def test_opening_exit_changes_access_without_saving_civilians():
    env, ep = _fire_environment()
    exit_obj = ep.building.floors[0].exits[0]
    exit_obj.blocked = True
    action = _action(ep, ActionTypeMA.open_exit, {"exit_id": exit_obj.exit_id})

    applied, rejected = RoundProtocol()._apply(env, ep, [action])
    env._apply_pending_exit_opens(ep)

    assert applied == [action]
    assert rejected == []
    assert exit_obj.blocked is False
    assert ep.civilians_saved.total == 0
    env._assert_population(ep)


@pytest.mark.parametrize("target_key", ["exit_id", "to_room_id"])
def test_only_arrival_at_exit_saves_actual_occupants(target_key):
    env, ep = _fire_environment()
    exit_obj = ep.building.floors[0].exits[0]
    exit_obj.blocked = False
    source = env._room_lookup(ep.building)[exit_obj.adjacent_room_id]
    source.occupancy = Occupancy(mobile=2, injured=1)
    ep.total_civilians = env._count_total_civilians(ep.building)
    env._sync_room_incident_outcomes(ep)
    action = _action(ep, ActionTypeMA.route_within_floor, {
        "from_room_id": source.room_id,
        target_key: exit_obj.exit_id,
    })

    applied, rejected = RoundProtocol()._apply(env, ep, [action])

    assert applied == [action]
    assert rejected == []
    assert source.occupancy.total == 0
    assert ep.civilians_saved.total == 0
    assert sum(group.occupancy.total for group in ep.civilians_in_transit) == 3
    env._assert_population(ep)

    assert env._resolve_transit(ep) == {"floor_0_agent": {"saved": 2, "lost": 0}}
    assert ep.civilians_saved == Occupancy(mobile=2)
    assert env._resolve_transit(ep) == {"floor_0_agent": {"saved": 1, "lost": 0}}
    assert ep.civilians_saved == Occupancy(mobile=2, injured=1)
    env._assert_population(ep)


@pytest.mark.parametrize("blocked", [False, True])
def test_interfloor_transfer_uses_stairwell_without_phantom_outcomes(blocked):
    env, ep = _fire_environment()
    stairwell = ep.building.floors[0].stairwells[0]
    stairwell.blocked = blocked
    source = env._room_lookup(ep.building)[stairwell.entry_room_ids[0]]
    target = env._room_lookup(ep.building)[stairwell.entry_room_ids[1]]
    source.occupancy = Occupancy(mobile=4, mobility_impaired=1)
    ep.total_civilians = env._count_total_civilians(ep.building)
    env._sync_room_incident_outcomes(ep)
    target_before = target.occupancy.total
    action = _action(ep, ActionTypeMA.route_between_floors, {
        "source_floor_id": "floor_0",
        "target_floor_id": "floor_1",
        "civilian_group_count": 2,
        "stairwell_id": stairwell.stairwell_id,
    }, agent_id="orchestrator")

    applied, rejected = RoundProtocol()._apply(env, ep, [action])
    env._resolve_transit(ep)

    assert len(applied) == (0 if blocked else 1)
    assert len(rejected) == (1 if blocked else 0)
    assert source.occupancy.mobile == (4 if blocked else 2)
    assert source.occupancy.mobility_impaired == 1
    assert target.occupancy.total == target_before + (0 if blocked else 2)
    assert ep.civilians_saved.total == ep.civilians_lost.total == 0
    env._assert_population(ep)


def test_elevator_dispatch_does_not_save_civilians():
    env, ep = _fire_environment()
    ep.building.floors[0].elevators.append(Elevator(
        elevator_id="elevator_test", floor_ids=[0, 1], current_floor=0, operational=True,
    ))
    action = _action(ep, ActionTypeMA.call_elevator, {
        "elevator_id": "elevator_test",
        "target_floor_id": "floor_1",
    }, agent_id="orchestrator")

    applied, rejected = RoundProtocol()._apply(env, ep, [action])

    assert applied == [action]
    assert rejected == []
    assert env._elevator_lookup(ep.building)["elevator_test"].target_floor == 1
    assert ep.civilians_saved.total == 0
    env._assert_population(ep)


def test_concurrent_floor_and_orchestrator_routes_share_remaining_occupancy():
    env, ep = _fire_environment()
    exit_obj = ep.building.floors[0].exits[0]
    stairwell = ep.building.floors[0].stairwells[0]
    rooms = env._room_lookup(ep.building)
    source = rooms[exit_obj.adjacent_room_id]
    assert stairwell.entry_room_ids[0] == source.room_id
    source.occupancy = Occupancy(mobile=3)
    ep.total_civilians = env._count_total_civilians(ep.building)
    env._sync_room_incident_outcomes(ep)
    destination = rooms[stairwell.entry_room_ids[1]]
    destination_before = destination.occupancy.total
    inter_floor = _action(ep, ActionTypeMA.route_between_floors, {
        "source_floor_id": "floor_0",
        "target_floor_id": "floor_1",
        "civilian_group_count": 2,
        "stairwell_id": stairwell.stairwell_id,
    }, agent_id="orchestrator")
    exit_route = _action(ep, ActionTypeMA.route_within_floor, {
        "from_room_id": source.room_id,
        "exit_id": exit_obj.exit_id,
    })

    applied, rejected = RoundProtocol()._apply(env, ep, [inter_floor, exit_route])
    resolved = env._resolve_transit(ep)

    assert applied == [inter_floor, exit_route]
    assert rejected == []
    assert source.occupancy.total == 0
    assert destination.occupancy.total == destination_before + 2
    assert resolved == {"floor_0_agent": {"saved": 1, "lost": 0}}
    env._assert_population(ep)


def test_replay_first_round_of_heldout_fire_overcount():
    env = EvacEnvironment(validate_population=True)
    episode_id, _ = env.reset_multi_agent(
        "procgen_easy_fire", seed=9101, procgen_tier="easy",
        procgen_disaster_family=DisasterType.fire, procgen_max_steps=50,
    )
    ep = env.get_internal_state(episode_id)
    # Archived trained trace entered with 34 civilians and previously counted
    # five as saved before removing anyone from the building.
    floor_actions = {}
    for floor, room in enumerate(("F0_R0", "F1_R2", "F2_R1", "F3_R1", "F4_R0")):
        agent = f"floor_{floor}_agent"
        target = {"stairwell_id": "SW0"} if floor else {"exit_id": "EX0"}
        floor_actions[agent] = _action(
            ep, ActionTypeMA.route_within_floor, {"from_room_id": room, **target}, agent,
        )

    env.step_multi_agent(ActionBundleMA(
        episode_id=episode_id, round_id=0, orchestrator_action=None, floor_actions=floor_actions,
    ))

    assert ep.total_civilians.total == 34
    env._assert_population(ep)


def test_population_audit_accounts_for_hazard_losses_and_rejects_overcount():
    env, ep = _fire_environment()
    room = next(room for room in env._iter_rooms(ep.building) if room.occupancy.total)
    room.hazard.hazard_type = HazardType.fire
    room.hazard.severity = 0.95
    env._resolve_hazard_casualties(ep)
    assert ep.civilians_lost.total > 0
    env._assert_population(ep)

    ep.civilians_saved.mobile += 1
    with pytest.raises(RuntimeError, match=r"seed=42 family=fire round=0.* saved=1"):
        env._assert_population(ep)
