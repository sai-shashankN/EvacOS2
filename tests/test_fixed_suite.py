import json
import math
import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.policy_adapter import StubPolicy

from evaluation.fixed_suite import (
    EpisodeResult,
    FixedSuiteResult,
    PROCEDURAL_SUITE,
    _build_episode_result,
    _count_actions,
    _is_floor_route_missing_target,
    _seed_eval_normalizer,
    run_fixed_suite,
)


def _tmp_dir() -> Path:
    path = Path(".phase19_test_tmp") / f"fixed_suite_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_run_fixed_suite_returns_single_episode():
    tmp_dir = _tmp_dir()
    try:
        result = run_fixed_suite(
            lambda: StubPolicy(seed=0),
            tiers=("easy",),
            seeds=(42,),
            disaster_families=("fire",),
            max_rounds=50,
            label="test",
            output_dir=tmp_dir,
        )
        assert isinstance(result, FixedSuiteResult)
        assert len(result.episodes) == 1
        assert result.env_side_rationale_wired is True
        assert result.episodes[0].scope_policy_key == "fire_specialist"
        assert result.episodes[0].scope_route_reason == "single_family_fire"
        assert 0.0 <= result.episodes[0].eval_score_pct <= 100.0
        assert 0.0 <= result.aggregate.eval_score_pct.mean <= 100.0
        assert result.episodes[0].total_civilians >= result.episodes[0].civilians_saved
        assert result.episodes[0].civilians_remaining >= 0
        assert result.episodes[0].action_type_counts
        assert "floor_agent" in result.episodes[0].action_type_counts_by_role
        assert 0.0 <= result.episodes[0].wait_rate <= 1.0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_run_fixed_suite_rejects_non_easy_tiers():
    with pytest.raises(ValueError, match="controlled .*tier='easy' benchmark slice"):
        run_fixed_suite(
            lambda: StubPolicy(seed=0),
            tiers=("medium",),
            seeds=(42,),
            disaster_families=("fire",),
            max_rounds=1,
        )


def test_action_diagnostics_count_current_and_legacy_action_names():
    from collections import Counter

    counts = Counter(
        {
            "scout": 2,
            "scout_status": 1,
            "evacuate_floor_priority": 3,
            "evacuate_room": 1,
        }
    )

    assert _count_actions(counts, ("scout", "scout_status")) == 3
    assert _count_actions(
        counts,
        ("evacuate_floor_priority", "evacuate_floor", "evacuate_room"),
    ) == 4


def test_action_diagnostics_detect_floor_route_missing_target_from_completion_text():
    row = {
        "agent_id": "floor_1_agent",
        "action_type": "wait",
        "arguments": {},
        "valid": False,
        "rejection_reason": "parse_error",
        "parse_status": "arguments_invalid",
        "completion_text": (
            '{"action_type":"route_within_floor",'
            '"arguments":{"from_room_id":"F1_R2"}}'
        ),
    }

    assert _is_floor_route_missing_target(row) is True


def test_action_diagnostics_accept_floor_route_with_target():
    row = {
        "agent_id": "floor_1_agent",
        "action_type": "route_within_floor",
        "arguments": {"from_room_id": "F1_R2", "exit_id": "EX1"},
        "valid": True,
        "parse_status": "ok",
        "completion_text": "",
    }

    assert _is_floor_route_missing_target(row) is False


def test_salvaged_action_rejected_by_simulator_is_counted_as_rejection():
    tmp_dir = _tmp_dir()
    try:
        actions = [
            {"agent_id": "orchestrator", "parse_status": "salvaged_invalid_json", "rejection_reason": "env_rejected"},
            {"agent_id": "floor_0_agent", "parse_status": "invalid_json", "rejection_reason": "parse_error"},
        ]
        (tmp_dir / "action_trace.jsonl").write_text(
            "\n".join(json.dumps({"episode_id": "example", "valid": False, **action}) for action in actions),
            encoding="utf-8",
        )
        state = SimpleNamespace(
            total_civilians=SimpleNamespace(total=10),
            civilians_saved=SimpleNamespace(total=2),
            civilians_lost=SimpleNamespace(total=3),
        )
        episode = _build_episode_result(
            label="test", rationale_mode="linear_capped", tier="easy", seed=42,
            family="fire", log_dir=tmp_dir,
            batch_result=SimpleNamespace(
                episode_id="example", num_rounds=1, wall_clock_seconds=0.1, done_reason=None,
                total_raw_reward_by_role={}, total_normalized_reward_by_role={},
            ),
            env=SimpleNamespace(get_internal_state=lambda _: state),
            scope_decision=SimpleNamespace(policy_key="fire_specialist", reason="single_family_fire"),
        )
        assert episode.parse_failure_counts_by_role == {"floor_agent": 1}
        assert episode.simulator_rejection_counts_by_role == {"orchestrator": 1}
        assert episode.invalid_action_rate == 1.0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_versioned_procedural_suite_reports_raw_population_outcomes():
    tmp_dir = _tmp_dir()
    try:
        suite = run_fixed_suite(
            StubPolicy, tiers=("medium",), seeds=(42,), disaster_families=("fire",),
            max_rounds=2, scenario_suite=PROCEDURAL_SUITE, output_dir=tmp_dir,
        )
        episode = suite.episodes[0]
        assert suite.max_rounds == 2
        assert episode.scenario_suite == PROCEDURAL_SUITE
        assert episode.civilians_saved + episode.civilians_lost + episode.civilians_remaining == episode.total_civilians
        assert episode.save_rate + episode.loss_rate + episode.unresolved_rate == pytest.approx(1.0)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_fixed_suite_json_round_trip():
    tmp_dir = _tmp_dir()
    try:
        result = run_fixed_suite(
            lambda: StubPolicy(seed=0),
            tiers=("easy",),
            seeds=(42,),
            disaster_families=("fire",),
            max_rounds=50,
            label="roundtrip",
            output_dir=tmp_dir,
        )
        payload = (tmp_dir / "fixed_suite_roundtrip_linear_capped.json").read_text(encoding="utf-8")
        restored = FixedSuiteResult.model_validate_json(payload)
        assert restored == result
        assert "eval_score_pct" in payload
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_fixed_suite_eval_does_not_mutate_normalizer(monkeypatch):
    update_calls = []

    def fail_update(self, role, tier, raw):
        update_calls.append((role, tier, raw))
        raise AssertionError("RewardNormalizer.update should not be called in eval mode")

    monkeypatch.setattr("training.reward.RewardNormalizer.update", fail_update)
    tmp_dir = _tmp_dir()
    try:
        run_fixed_suite(
            lambda: StubPolicy(seed=0),
            tiers=("easy",),
            seeds=(42,),
            disaster_families=("fire",),
            max_rounds=20,
            output_dir=tmp_dir,
        )
        assert update_calls == []
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_fixed_suite_cold_normalizer_marks_z_scored_false():
    tmp_dir = _tmp_dir()
    try:
        result = run_fixed_suite(
            lambda: StubPolicy(seed=0),
            tiers=("easy",),
            seeds=(42,),
            disaster_families=("fire",),
            max_rounds=1,
            output_dir=tmp_dir,
        )
        assert result.normalizer_z_scored is False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_fixed_suite_warm_normalizer_marks_z_scored_true():
    snapshot = {
        "orchestrator:easy": {"count": 100, "mean": 0.5, "m2": 25.0},
        "floor_agent:easy": {"count": 100, "mean": 0.5, "m2": 25.0},
    }
    tmp_dir = _tmp_dir()
    try:
        result = run_fixed_suite(
            lambda: StubPolicy(seed=0),
            tiers=("easy",),
            seeds=(42,),
            disaster_families=("fire",),
            max_rounds=1,
            output_dir=tmp_dir,
            normalizer_snapshot=snapshot,
        )
        assert result.normalizer_z_scored is True
        episode = result.episodes[0]
        assert not math.isclose(
            episode.normalized_reward_by_role["orchestrator"],
            math.tanh(episode.raw_reward_by_role["orchestrator"]),
            rel_tol=1e-6,
            abs_tol=1e-6,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_seed_eval_normalizer_round_trips_snapshot():
    snapshot = {
        "orchestrator:easy": {"count": 100, "mean": 0.5, "m2": 25.0},
        "floor_agent:easy": {"count": 100, "mean": 0.5, "m2": 25.0},
    }
    normalizer = _seed_eval_normalizer("easy", snapshot=snapshot)
    assert normalizer.snapshot() == snapshot


def test_fixed_suite_traces_honor_output_dir(monkeypatch):
    recorded: dict[str, Path] = {}
    tmp_dir = _tmp_dir()

    def fake_collect_batch(*args, **kwargs):
        del args
        jsonl_dir = kwargs["jsonl_dir"]
        recorded["jsonl_dir"] = jsonl_dir
        recorded["reward_config"] = kwargs["reward_config"]
        (jsonl_dir / "round_trace.jsonl").write_text(
            '{"episode_id":"ep1","round_id":0}\n',
            encoding="utf-8",
        )
        return [
            SimpleNamespace(
                episode_id="ep1",
                num_rounds=1,
                wall_clock_seconds=0.1,
                done_reason="done",
                total_raw_reward_by_role={"orchestrator": 1.0, "floor_0_agent": 0.5},
                total_normalized_reward_by_role={"orchestrator": 0.9, "floor_0_agent": 0.4},
            )
        ]

    def fake_build_episode_result(**kwargs):
        assert kwargs["log_dir"] == tmp_dir / "logs"
        return EpisodeResult(
            episode_id="episode-result",
            label=kwargs["label"],
            tier=kwargs["tier"],
            seed=kwargs["seed"],
            disaster_family=kwargs["family"],
            rationale_mode=kwargs["rationale_mode"],
            checkpoint_tag=kwargs["label"],
            model_name="StubPolicy",
            trace_schema_version="v1",
            generator_config_hash="",
            reward_schema_version="v1",
            prompt_template_version="2026.04.20",
            total_rounds=1,
            wall_clock_s=0.1,
        )

    monkeypatch.setattr("evaluation.fixed_suite.collect_batch", fake_collect_batch)
    monkeypatch.setattr("evaluation.fixed_suite._build_episode_result", fake_build_episode_result)

    try:
        result = run_fixed_suite(
            lambda: StubPolicy(seed=0),
            tiers=("easy",),
            seeds=(42,),
            disaster_families=("fire",),
            max_rounds=5,
            label="trace_dir",
            output_dir=tmp_dir,
        )

        assert result.episodes
        assert result.env_side_rationale_wired is True
        assert recorded["jsonl_dir"] == tmp_dir / "logs"
        assert recorded["reward_config"]["rationale_scaling"] == "linear_capped"
        assert (tmp_dir / "logs").exists()
        assert any((tmp_dir / "logs" / name).exists() for name in ("round_trace.jsonl", "action_trace.jsonl", "episode_summary.jsonl"))
        assert recorded["jsonl_dir"] != Path("outputs/logs")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_fixed_suite_can_use_scope_aware_policy_factory():
    class ScopeAwareFactory:
        def __init__(self) -> None:
            self.decisions = []

        def for_scope(self, decision):
            self.decisions.append(decision)
            return StubPolicy(seed=0)

    factory = ScopeAwareFactory()
    tmp_dir = _tmp_dir()
    try:
        result = run_fixed_suite(
            factory,
            tiers=("easy",),
            seeds=(42, 43),
            disaster_families=("fire", "gas"),
            max_rounds=1,
            label="scope",
            output_dir=tmp_dir,
        )

        assert [decision.policy_key for decision in factory.decisions] == [
            "fire_specialist",
            "gas_specialist",
        ]
        assert len(result.episodes) == 4
        assert {episode.scope_policy_key for episode in result.episodes} == {
            "fire_specialist",
            "gas_specialist",
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_fixed_suite_reuses_default_policy_factory_across_episodes():
    factory_calls = 0

    def policy_factory():
        nonlocal factory_calls
        factory_calls += 1
        return StubPolicy(seed=0)

    tmp_dir = _tmp_dir()
    try:
        result = run_fixed_suite(
            policy_factory,
            tiers=("easy",),
            seeds=(42, 43),
            disaster_families=("fire", "gas"),
            max_rounds=1,
            label="cached",
            output_dir=tmp_dir,
        )

        assert len(result.episodes) == 4
        assert factory_calls == 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
