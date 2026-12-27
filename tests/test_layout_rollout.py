"""Exercise named layouts through the trainer and the public action contract."""

import json

import pytest
from pydantic import ValidationError

from evacos_ma.env import EvacEnvironment
from evacos_ma.models import DisasterType, Occupancy
from evacos_ma.schemas.multi_agent import ActionBundleMA
from evaluation.fixed_suite import PROCEDURAL_SUITE, FixedTierCurriculum, run_fixed_suite
from training.config_schema import RolloutConfig
from training.policy_adapter import StubPolicy, parse_completion_to_action
from training.prompts import build_orchestrator_prompt
from training.rollout import collect_batch


def test_layout_config_rejects_unknown_and_duplicate_profiles():
    with pytest.raises(ValidationError, match="unique choices"):
        RolloutConfig(layout_profiles=["wrong"])
    with pytest.raises(ValidationError, match="unique choices"):
        RolloutConfig(layout_profiles=["shared_stair", "shared_stair"])


def test_training_layout_sampling_is_repeatable_and_traced(tmp_path):
    profiles = ("shared_stair", "independent_egress", "crowded_upper")

    def collect(log_dir):
        seeds = iter(range(9101, 9113))
        collect_batch(
            EvacEnvironment(validate_population=True), StubPolicy(), FixedTierCurriculum("easy"),
            num_episodes=12, seed_generator=lambda: next(seeds), disaster_families=[DisasterType.fire],
            max_rounds=1, layout_profiles=profiles, jsonl_dir=log_dir,
        )
        summaries = (log_dir / "episode_summary.jsonl").read_text(encoding="utf-8").splitlines()
        return [(row["seed"], row["layout_profile"], row["layout_seed"]) for row in map(json.loads, summaries)]

    original = collect(tmp_path / "original")
    assert original == collect(tmp_path / "repeat")
    assert {profile for _, profile, _ in original} == set(profiles)


def test_training_reserves_configured_holdout_retry_window(tmp_path):
    seeds = iter([9101, 9110, 9121])
    rollout = collect_batch(
        EvacEnvironment(validate_population=True), StubPolicy(), FixedTierCurriculum("easy"),
        num_episodes=1, seed_generator=lambda: next(seeds), disaster_families=[DisasterType.fire],
        max_rounds=1, heldout_seeds=(9101,), layout_profiles=("shared_stair",), jsonl_dir=tmp_path,
    )[0]

    assert rollout.seed == 9121


def test_named_suite_and_model_can_choose_second_stair(tmp_path):
    suite = run_fixed_suite(
        StubPolicy, tiers=("easy",), seeds=(9101,), disaster_families=("fire",), max_rounds=2,
        scenario_suite=PROCEDURAL_SUITE, layout_profile="independent_egress", output_dir=tmp_path,
    )
    assert suite.layout_profile == suite.episodes[0].layout_profile == "independent_egress"
    assert suite.episodes[0].layout_seed == 9101

    env = EvacEnvironment(validate_population=True)
    ident, observations = env.reset_multi_agent(
        "procgen_easy_fire", seed=9101, procgen_tier="easy",
        procgen_disaster_family=DisasterType.fire, procgen_layout="independent_egress",
    )
    state = env.get_internal_state(ident)
    stairs = env._stairwell_lookup(state.building)
    rooms = env._room_lookup(state.building)
    first = rooms[stairs["SW0"].entry_room_ids[1]]
    second = rooms[stairs["SW1"].entry_room_ids[1]]
    first.occupancy = Occupancy(mobile=3)
    second.occupancy = Occupancy(mobile=3)
    state.total_civilians = env._count_total_civilians(state.building)
    env._sync_room_incident_outcomes(state)

    user_prompt = build_orchestrator_prompt(observations.orchestrator)[1]["content"]
    assert '"stairwell_id": "SW1"' in user_prompt
    action, status = parse_completion_to_action(json.dumps({
        "action_type": "route_between_floors",
        "arguments": {"source_floor_id": "floor_1", "target_floor_id": "floor_0",
                      "stairwell_id": "SW1", "civilian_group_count": 1},
    }), "orchestrator", "orchestrator", ident, 0)
    assert status == "ok"
    assert action is not None
    result = env.step_multi_agent(ActionBundleMA(
        episode_id=ident, round_id=0, orchestrator_action=action, floor_actions={},
    ))
    assert not any(row["agent_id"] == "orchestrator" for row in result.invalid_actions)
    assert any(row["resource_id"] == "SW1" for row in result.info.reservation_trace)
    assert first.occupancy.mobile == 3
    assert second.occupancy.mobile == 2
