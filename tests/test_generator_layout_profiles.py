from hashlib import sha256

import pytest

from procgen import LAYOUT_PROFILES, generate_instance, validate


@pytest.mark.parametrize("profile", LAYOUT_PROFILES)
def test_profile_is_part_of_layout_identity(profile):
    default = generate_instance(42, "easy", "fire")
    first = generate_instance(42, "easy", "fire", layout_profile=profile)
    same = generate_instance(42, "easy", "fire", layout_profile=profile)
    other_seed = generate_instance(43, "easy", "fire", layout_profile=profile)

    assert first.config.layout_profile == profile
    assert first.building.model_dump_json() == same.building.model_dump_json()
    assert first.scheduled_events == same.scheduled_events
    assert first.generator_config_hash == other_seed.generator_config_hash
    assert len({first.generator_config_hash, default.generator_config_hash}) == 2
    assert first.building.building_id != default.building.building_id


def test_unprofiled_geometry_and_hash_preserve_prior_generation():
    instance = generate_instance(42, "easy", "fire")
    explicit_default = generate_instance(42, "easy", "fire", layout_profile=None)
    assert instance == explicit_default
    assert instance.generator_config_hash == "0b42a915fda68911"
    assert sha256(instance.building.model_dump_json().encode()).hexdigest() == (
        "157ad193234dc9e9faec82e73bf4d2b34b08d49ef218712762b4470decad2c89"
    )


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match="Unknown layout profile"):
        generate_instance(42, "easy", "fire", layout_profile="new-layout")


def test_shared_stair_is_the_only_upper_egress_and_can_be_contested():
    building = generate_instance(101, "hard", "fire", layout_profile="shared_stair").building
    ground, *upper_floors = building.floors
    stair = ground.stairwells[0]
    assert ground.exits
    assert not any(floor.elevators for floor in building.floors)
    assert stair.capacity_per_step < len(upper_floors)
    assert stair.floor_ids == [floor.floor_id for floor in building.floors]
    for floor in building.floors:
        assert floor.stairwells == [stair]
    for floor in upper_floors:
        assert not floor.exits
        assert sum(room.occupancy.total for room in floor.rooms) > 0
        assert not any(room.occupancy.mobility_impaired for room in floor.rooms)


def test_independent_egress_has_two_disjoint_stair_to_exit_paths():
    building = generate_instance(101, "hard", "gas", layout_profile="independent_egress").building
    ground = building.floors[0]
    assert len(ground.stairwells) == len(ground.exits) == 2
    stairs = []
    for stair, exit_obj in zip(ground.stairwells, ground.exits, strict=True):
        assert not stair.blocked
        assert not exit_obj.blocked
        assert stair.entry_room_ids[0] == exit_obj.adjacent_room_id
        assert all(floor.stairwells == ground.stairwells for floor in building.floors)
        stairs.append(set(stair.entry_room_ids.values()))
    assert stairs[0].isdisjoint(stairs[1])


@pytest.mark.parametrize("profile", LAYOUT_PROFILES)
@pytest.mark.parametrize("family", ["fire", "flood", "gas"])
def test_profile_has_workable_egress_and_reachable_mobility_impaired_civilians(profile, family):
    instance = generate_instance(9110, "hard", family, layout_profile=profile)
    assert validate(instance).valid
    floors = instance.building.floors
    for floor in floors:
        if any(room.occupancy.mobility_impaired for room in floor.rooms):
            assert any(not exit_obj.blocked for exit_obj in floor.exits)
    if profile == "crowded_upper":
        total = sum(room.occupancy.total for floor in floors for room in floor.rooms)
        upper = floors[-1]
        assert sum(room.occupancy.total for room in upper.rooms) > total / 2
        assert upper.exits and upper.stairwells
