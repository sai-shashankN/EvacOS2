from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from evaluation import coordinator_comparison as comparison
from evacos_ma.models import DisasterType


class FakeModel:
    def __init__(self, *, issues_priority: bool) -> None:
        self.issues_priority = issues_priority
        self.prompts_seen = 0

    def act(self, prompt, agent_id, role):
        del agent_id, role
        assert "Episode: paired_eval_episode" in prompt[0]["content"]
        self.prompts_seen += 1
        payload = {"action_type": "wait"}
        if self.issues_priority:
            payload = {
                "action_type": "evacuate_floor_priority",
                "arguments": {"ordered_floor_ids": ["floor_0", "floor_1"]},
            }
        return json.dumps(payload), []


@pytest.mark.parametrize("layout_profile", [None, "shared_stair"])
def test_four_arm_comparison_and_snapshot_intervention(monkeypatch, layout_profile):
    loads = Counter()
    models = {}

    def model_factory(name, *, lora_adapter_path=None, **generation):
        assert generation["do_sample"] is False
        key = (name, lora_adapter_path)
        loads[key] += 1
        model = FakeModel(issues_priority=name == "test-7B" and lora_adapter_path is not None)
        models[key] = model
        return model

    monkeypatch.setattr(comparison, "hf_policy_factory", model_factory)
    with TemporaryDirectory(dir=Path.cwd() / "outputs") as directory:
        root = Path(directory)
        checkpoint = root / "checkpoint"
        orchestrator = checkpoint / "lora_adapter" / "orchestrator"
        floor = checkpoint / "lora_adapter" / "floor_agent" / "specialists" / "fire"
        for adapter in (orchestrator, floor):
            adapter.mkdir(parents=True)
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"dummy checkpoint")
        config = root / "model.yaml"
        config.write_text("model:\n  orchestrator_base: test-7B\n  floor_base: test-3B\n", encoding="utf-8")
        output = root / "report"
        summary = comparison.run_coordinator_comparison(
            checkpoint=checkpoint, config_path=config, output_dir=output,
            seeds=(9101,), families=("fire",), tiers=("easy", "hard"), max_rounds=3,
            min_save_gain_pp=1.0, max_latency_ratio=2.0,
            intervention_cases=frozenset({("fire", "hard", 9101)}),
            layout_profile=layout_profile,
        )
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        report = json.loads(summary.read_text(encoding="utf-8"))
        interventions = json.loads((output / "interventions.json").read_text(encoding="utf-8"))
        with (output / "episodes.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        assert loads == Counter({("test-3B", str(floor)): 1, ("test-7B", str(orchestrator)): 1, ("test-7B", None): 1})
        assert models[("test-3B", str(floor))].prompts_seen >= 2 * 4 * 5
        assert len(rows) == 8
        for tier in ("easy", "hard"):
            assert len({row["initial_layout_sha256"] for row in rows if row["tier"] == tier}) == 1
        expected_strata = {layout_profile} if layout_profile else set(comparison.STRATA.values())
        assert {row["stratum"] for row in rows} == expected_strata
        assert {row["stratum"] for row in report} == expected_strata
        assert manifest["layout_profile"] == layout_profile
        assert len(report) == 2 * 3 * len(comparison.METRICS)
        assert all(row["bootstrap_95_ci"] is None for row in report)
        assert len(interventions) == 1
        intervention = interventions[0]
        assert intervention["status"] == "completed"
        assert intervention["layout_profile"] == layout_profile
        assert intervention["round"] == 0
        assert intervention["directive_action"] == "evacuate_floor_priority"
        assert intervention["factual"]["directive_round_rate"] > intervention["directive_as_wait"]["directive_round_rate"]
        traced_actions = (
            output / "interventions" / "fire-hard-9101" / "action_trace.jsonl"
        ).read_text(encoding="utf-8")
        assert min(json.loads(line)["round_id"] for line in traced_actions.splitlines()) == 1


def test_pairing_rejects_different_layouts():
    rows = [
        {"family": "fire", "tier": "easy", "seed": 42, "arm": arm, "initial_layout_sha256": arm}
        for arm in comparison.ARMS
    ]
    with pytest.raises(ValueError, match="Scenario changed across arms"):
        comparison._paired_summary(rows, min_save_gain_pp=1.0, max_latency_ratio=2.0)


def test_scripted_coordinator_can_route_and_prioritize_from_visible_floors():
    floor_summaries = [
        {"floor_id": "floor_1", "hazard": 0.5, "queue_pressure": 0.8, "civilians": 6, "exit_cap": 0},
        {"floor_id": "floor_0", "hazard": 0.1, "queue_pressure": 0.6, "civilians": 3, "exit_cap": 2},
    ]
    allowed = ["wait", "route_between_floors", "evacuate_floor_priority"]
    policy = comparison.ScriptedCoordinator()
    actions = []
    stairwells = [
        {"stairwell_id": "SW0", "floor_ids": ["floor_0", "floor_1"], "capacity": 6, "blocked": True},
        {"stairwell_id": "SW1", "floor_ids": ["floor_0", "floor_1"], "capacity": 3, "blocked": False},
    ]
    for round_id in (0, 1):
        prompt = [
            {"role": "system", "content": f"Round: {round_id}\nAllowed actions: {json.dumps(allowed)}"},
            {
                "role": "user",
                "content": f"Floor summaries: {json.dumps(floor_summaries)}\nStairwells: {json.dumps(stairwells)}",
            },
        ]
        completion, _ = policy.act(prompt, "orchestrator", "orchestrator")
        actions.append(json.loads(completion))
    assert actions[0] == {
        "action_type": "route_between_floors",
        "arguments": {"source_floor_id": "floor_1", "target_floor_id": "floor_0", "stairwell_id": "SW1"},
    }
    assert actions[1] == {
        "action_type": "evacuate_floor_priority",
        "arguments": {"ordered_floor_ids": ["floor_1", "floor_0"]},
    }


@pytest.mark.parametrize(("layout_profile", "expected_capacity"), [(None, 1), ("shared_stair", 3)])
def test_hard_tier_preserves_capacity_of_explicit_layout_profile(layout_profile, expected_capacity):
    env = comparison.ComparisonEnvironment(frozenset())
    _, observations = env.reset_multi_agent(
        task_id="procgen_hard_fire", seed=9101, procgen_tier="hard",
        procgen_disaster_family=DisasterType.fire, procgen_layout=layout_profile,
    )
    assert {stair.capacity for stair in observations.orchestrator.inter_floor.stairwells} == {expected_capacity}
