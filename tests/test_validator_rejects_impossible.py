from __future__ import annotations

import pytest

from evacos_ma.models import Corridor, EdgeRef, Occupancy
from procgen.generator import GeneratedInstance, GeneratorConfig, generate_instance
from procgen.validator import validate
from tests.procgen_helpers import make_five_floor_building, scheduled_room_block


def _instance(building, events=None, *, config: GeneratorConfig | None = None) -> GeneratedInstance:
    return GeneratedInstance(
        building=building,
        scheduled_events=events or [],
        generator_config_hash="fixture",
        config=config or GeneratorConfig(tier="easy", disaster_family="fire"),
        seed=0,
    )


def test_rejects_floor_disconnected_from_inter_floor_sink_graph() -> None:
    building = make_five_floor_building(stairwell_floors=(0, 1, 2, 3), exits_on_floors=(0,))
    report = validate(_instance(building))
    assert report.valid is False
    assert any("Floor 4 is disconnected" in reason for reason in report.reasons)


def test_rejects_when_only_exit_floor_is_unreachable_from_upper_floors() -> None:
    building = make_five_floor_building(stairwell_floors=(2, 3, 4), exits_on_floors=(0,))
    report = validate(_instance(building))
    assert report.valid is False
    assert any("Floor 2 is disconnected" in reason for reason in report.reasons)


def test_rejects_when_room_has_no_path_to_exit() -> None:
    building = make_five_floor_building(stairwell_floors=(), exits_on_floors=(0,))
    report = validate(_instance(building))
    assert report.valid is False
    assert any("Room F1_R0 on floor 1 has no path to exit" in reason for reason in report.reasons)


@pytest.mark.parametrize("sealed_by", ["accessibility", "hazard"])
def test_rejects_initially_sealed_occupied_room(sealed_by: str) -> None:
    building = make_five_floor_building()
    room = building.floors[4].rooms[0]
    room.occupancy = Occupancy(mobile=1)
    if sealed_by == "accessibility":
        room.accessible = False
    else:
        room.hazard.passable = False

    report = validate(_instance(building))

    assert not report.valid
    assert any("Occupied room F4_R0 on floor 4 is inaccessible" in reason for reason in report.reasons)
    assert report.min_path_length_per_floor[4] == -1


def test_rejects_archived_fire_seed_with_sealed_civilian_room() -> None:
    instance = generate_instance(9101, "easy", "fire")
    assert validate(instance).valid
    room = next(room for room in instance.building.floors[0].rooms if room.room_id == "F0_R1")
    assert room.occupancy.total == 2
    room.accessible = False

    report = validate(instance)

    assert not report.valid
    assert any("Occupied room F0_R1 on floor 0 is inaccessible" in reason for reason in report.reasons)


@pytest.mark.parametrize("door", ["usable", "closed", "missing"])
def test_connectivity_requires_a_usable_physical_corridor(door: str) -> None:
    building = make_five_floor_building()
    floor = building.floors[0]
    offshoot = floor.rooms[0].model_copy(deep=True)
    offshoot.room_id = "F0_R1"
    offshoot.adjacent_node_ids = ["F0_R0"]
    floor.rooms.append(offshoot)
    building.graph_edges.append(EdgeRef(from_id="F0_R1", to_id="F0_R0", edge_type="corridor"))
    if door != "missing":
        corridor = Corridor(corridor_id="C0", from_node_id="F0_R1", to_node_id="F0_R0")
        corridor.hazard.passable = door == "usable"
        floor.corridors.append(corridor)

    report = validate(_instance(building))

    assert report.valid is (door == "usable")
    reasons = [reason for reason in report.reasons if "Room F0_R1 on floor 0 has no path" in reason]
    assert bool(reasons) is (door != "usable")


@pytest.mark.parametrize("resource", ["stairwell", "elevator", "exit"])
def test_drops_stale_graph_links_for_closed_resources(resource: str) -> None:
    building = make_five_floor_building(
        stairwell_floors=() if resource == "elevator" else (0, 1, 2, 3, 4),
        with_elevator=resource == "elevator",
    )
    for floor in building.floors:
        if resource == "stairwell":
            floor.stairwells[0].blocked = True
        elif resource == "elevator":
            floor.elevators[0].operational = False
    if resource == "exit":
        building.floors[0].exits[0].blocked = True

    report = validate(_instance(building))

    assert not report.valid
    assert report.min_path_length_per_floor[4] == -1
    assert any("Floor 4 is disconnected" in reason for reason in report.reasons)


def test_named_layout_requires_stair_free_routes_for_impaired_cohort() -> None:
    building = make_five_floor_building(impaired_on_top=1)
    building.floors[0].rooms[0].occupancy.mobile = 4
    config = GeneratorConfig(tier="easy", disaster_family="fire", layout_profile="shared_stair")

    default_report = validate(_instance(building))
    named_report = validate(_instance(building, config=config))

    assert default_report.valid
    assert not named_report.valid
    assert named_report.oracle_save_rate == default_report.oracle_save_rate
    assert any("F4_R0" in reason and "no stair-free path" in reason for reason in named_report.reasons)


def test_named_layout_can_use_elevator_on_same_graph_link_as_stairs() -> None:
    building = make_five_floor_building(with_elevator=True, impaired_on_top=1)
    config = GeneratorConfig(tier="easy", disaster_family="fire", layout_profile="independent_egress")

    assert validate(_instance(building, config=config)).valid


def test_reports_earliest_blockage_round_for_collapse_schedule() -> None:
    building = make_five_floor_building(stairwell_floors=(0, 1, 2, 3, 4), exits_on_floors=(0,))
    report = validate(
        _instance(
            building,
            [
                scheduled_room_block(1, "F1_R0"),
                scheduled_room_block(1, "F2_R0"),
                scheduled_room_block(1, "F3_R0"),
                scheduled_room_block(1, "F4_R0"),
            ],
        )
    )
    assert report.earliest_blockage_round == 1
    assert report.valid is False
    assert any(
        "impossible" in reason.lower() or "blockage" in reason.lower()
        for reason in report.reasons
    )


def test_min_playable_blockage_round_config_default_passes_later_blockage() -> None:
    building = make_five_floor_building(stairwell_floors=(0, 1, 2, 3, 4), exits_on_floors=(0,))
    report = validate(
        _instance(
            building,
            [
                scheduled_room_block(3, "F1_R0"),
                scheduled_room_block(3, "F2_R0"),
                scheduled_room_block(3, "F3_R0"),
                scheduled_room_block(3, "F4_R0"),
            ],
        )
    )

    assert report.earliest_blockage_round == 3
    assert report.valid is True


def test_min_playable_blockage_round_config_override_rejects_later_blockage() -> None:
    building = make_five_floor_building(stairwell_floors=(0, 1, 2, 3, 4), exits_on_floors=(0,))
    config = GeneratorConfig(
        tier="easy",
        disaster_family="fire",
        min_playable_blockage_round=5,
    )
    report = validate(
        _instance(
            building,
            [
                scheduled_room_block(3, "F1_R0"),
                scheduled_room_block(3, "F2_R0"),
                scheduled_room_block(3, "F3_R0"),
                scheduled_room_block(3, "F4_R0"),
            ],
            config=config,
        )
    )

    assert report.earliest_blockage_round == 3
    assert report.valid is False
    assert any("min_playable_blockage_round=5" in reason for reason in report.reasons)


def test_generator_config_hash_changes_when_min_playable_blockage_round_changes() -> None:
    default_instance = generate_instance(42, "easy", "fire")
    stricter_instance = generate_instance(42, "easy", "fire", min_playable_blockage_round=5)

    assert default_instance.generator_config_hash != stricter_instance.generator_config_hash
