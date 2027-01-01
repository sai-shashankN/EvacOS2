"""Paired coordinator evaluation with a frozen floor policy per family."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass, field
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import re
from statistics import mean
from typing import Callable, Sequence

from evacos_ma.env import EvacEnvironment
from evacos_ma.models import DisasterType
from evacos_ma.schemas.multi_agent import ActionBundleMA, ActionEnvelopeMA, ActionTypeMA, StepResultMA
from procgen import LAYOUT_PROFILES
from ._training_contract import Policy, RoleRoutedPolicy, ScopeRoutedFloorPolicy, collect_episode, hf_policy_factory
from .baseline_vs_trained import (
    _adapter_root,
    _checkpoint_floor_specialist_paths,
    _hf_policy_kwargs,
    _load_model_config,
    _load_model_config_from_checkpoint,
)
from .fixed_suite import DEFAULT_DISASTER_FAMILIES, PROCEDURAL_SUITE, EpisodeResult, run_fixed_suite

SUITE = "evacos2-coordinator-v1"
STRATA = {"easy": "routine_proxy", "hard": "shared_egress_proxy"}
ARMS = ("trained_7b", "base_7b", "scripted", "wait")
DIRECTIVE_ACTIONS = frozenset({
    ActionTypeMA.broadcast_directive,
    ActionTypeMA.evacuate_floor_priority,
})
METRICS = (
    "save_rate",
    "loss_rate",
    "unresolved_rate",
    "invalid_action_rate",
    "directive_round_rate",
    "mean_floor_pressure",
    "capacity_contention_round_rate",
    "wall_clock_s",
)
_EPISODE_ID = re.compile(r"^Episode: (\S+)$", flags=re.MULTILINE)


class MatchedRolePolicy(RoleRoutedPolicy):
    """Keep the randomly assigned episode ID out of paired model prompts."""

    def act_batch(self, prompts, agent_ids, roles):
        matched_prompts = []
        for prompt in prompts:
            system = next(message["content"] for message in prompt if message["role"] == "system")
            match = _EPISODE_ID.search(system)
            if match is None:
                raise ValueError("The evaluation prompt is missing its episode ID")
            matched_prompts.append([
                {**message, "content": message["content"].replace(match[1], "paired_eval_episode")}
                for message in prompt
            ])
        return super().act_batch(matched_prompts, agent_ids, roles)


@dataclass(frozen=True)
class ScriptedCoordinator:
    """Route floors with no local exit and prioritize pressured floors from public observations."""

    always_wait: bool = False

    def act(self, prompt: list[dict[str, str]], agent_id: str, role: str) -> tuple[str, list[int]]:
        del agent_id, role
        action = {"action_type": "wait", "arguments": {}}
        if not self.always_wait:
            fields = {}
            for message in prompt:
                for line in message["content"].splitlines():
                    name, _, value = line.partition(": ")
                    if name in {"Floor summaries", "Round", "Allowed actions", "Stairwells"}:
                        fields[name] = value
            summaries = json.loads(fields["Floor summaries"])
            allowed = json.loads(fields["Allowed actions"])
            stairwells = json.loads(fields["Stairwells"]) if "Stairwells" in fields else None
            action = self._choose_action(summaries, allowed, int(fields["Round"]), stairwells) or action
        return json.dumps(action), []

    def _choose_action(
        self, summaries: list[dict], allowed: list[str], round_id: int,
        stairwells: list[dict] | None,
    ) -> dict | None:
        ranked = sorted(summaries, key=lambda row: (
            -row["hazard"], -row["queue_pressure"], -row["civilians"], row["floor_id"]
        ))
        source_floors = [row for row in ranked if row["civilians"] > 0 and row["exit_cap"] == 0]
        pressured = [row for row in ranked if row["queue_pressure"] >= 0.5]
        target_floors = sorted(
            (row for row in ranked if row["exit_cap"] > 0),
            key=lambda row: (row["hazard"], row["queue_pressure"], -row["exit_cap"], row["floor_id"]),
        )
        routes = []
        if ActionTypeMA.route_between_floors.value in allowed:
            for source in source_floors:
                for target in target_floors:
                    floor_ids = {source["floor_id"], target["floor_id"]}
                    open_stairs = sorted(
                        (stair for stair in stairwells or ()
                         if not stair["blocked"] and floor_ids.issubset(stair["floor_ids"])),
                        key=lambda stair: (-stair["capacity"], stair["stairwell_id"]),
                    )
                    if open_stairs or stairwells is None:
                        routes.append((source, target, open_stairs))
                        break
        can_prioritize = len(pressured) >= 2 and ActionTypeMA.evacuate_floor_priority.value in allowed
        if routes and (round_id % 2 == 0 or not can_prioritize):
            visit = round_id // 2 if can_prioritize else round_id
            source, target, stairs = routes[visit % len(routes)]
            arguments = {"source_floor_id": source["floor_id"], "target_floor_id": target["floor_id"]}
            if stairs:
                arguments["stairwell_id"] = stairs[(visit // len(routes)) % len(stairs)]["stairwell_id"]
            return {
                "action_type": ActionTypeMA.route_between_floors.value,
                "arguments": arguments,
            }
        if can_prioritize:
            return {
                "action_type": ActionTypeMA.evacuate_floor_priority.value,
                "arguments": {"ordered_floor_ids": [row["floor_id"] for row in pressured]},
            }
        return None


@dataclass
class EpisodeDiagnostics:
    directive_rounds: int = 0
    capacity_contention_rounds: int = 0
    initial_layout_sha256: str = ""
    floor_pressure: list[float] = field(default_factory=list)

    def metrics(self) -> dict[str, float]:
        return {
            "directive_round_rate": self.directive_rounds / max(1, len(self.floor_pressure)),
            "mean_floor_pressure": mean(self.floor_pressure) if self.floor_pressure else 0.0,
            "capacity_contention_round_rate": self.capacity_contention_rounds / max(1, len(self.floor_pressure)),
        }


Case = tuple[str, str, int]


class ComparisonEnvironment(EvacEnvironment):
    """Record evaluation diagnostics and an opt-in pre-directive snapshot."""

    def __init__(
        self, intervention_cases: frozenset[Case],
        record_case: Callable[[ComparisonEnvironment], None] | None = None,
    ) -> None:
        super().__init__(validate_population=True)
        self.intervention_cases = intervention_cases
        self.record_case = record_case
        self.case: Case | None = None
        self.diagnostics = EpisodeDiagnostics()
        self.snapshot: tuple[ComparisonEnvironment, ActionBundleMA] | None = None

    def reset_multi_agent(self, *args, **kwargs):
        episode_id, observations = super().reset_multi_agent(*args, **kwargs)
        obs = observations.orchestrator
        self.case = (obs.disaster_family, obs.tier, obs.seed)
        state = self.get_internal_state(episode_id)
        building = state.building
        if obs.tier == "hard" and "layout_profile" not in state.rollout_metadata:
            for floor in building.floors:
                for stair in floor.stairwells:
                    if len(stair.floor_ids) > 1:
                        stair.capacity_per_step = 1
            observations = self._build_observations_by_role(state)
        initial_layout = json.dumps(building.model_dump(mode="json"), sort_keys=True)
        self.diagnostics.initial_layout_sha256 = sha256(initial_layout.encode()).hexdigest()
        if self.record_case is not None:
            self.record_case(self)
        return episode_id, observations

    def step_multi_agent(self, bundle: ActionBundleMA) -> StepResultMA:
        action = bundle.orchestrator_action
        issues_directive = action is not None and action.action_type in DIRECTIVE_ACTIONS
        snapshot = None
        if issues_directive and self.case in self.intervention_cases and self.snapshot is None:
            snapshot = deepcopy(self), bundle.model_copy(deep=True)
        result = super().step_multi_agent(bundle)
        if issues_directive and not any(
            row.get("action_id") == action.action_id for row in result.invalid_actions
        ):
            self.diagnostics.directive_rounds += 1
            if snapshot is not None:
                self.snapshot = snapshot
        self.diagnostics.capacity_contention_rounds += any(
            row.get("claim_count", 0) > row.get("capacity", 0)
            for row in result.info.reservation_trace if "capacity" in row
        )
        floors = result.observations_by_role.orchestrator.floor_summaries
        self.diagnostics.floor_pressure.append(mean(row.queue_pressure for row in floors) if floors else 0.0)
        return result


def _episode_row(
    episode: EpisodeResult, arm: str, diagnostics: EpisodeDiagnostics
) -> dict[str, str | int | float | None]:
    return {
        "family": episode.disaster_family,
        "tier": episode.tier,
        "seed": episode.seed,
        "stratum": episode.layout_profile or STRATA[episode.tier],
        "layout_profile": episode.layout_profile,
        "layout_seed": episode.layout_seed,
        "arm": arm,
        "generator_config_hash": episode.generator_config_hash,
        "initial_layout_sha256": diagnostics.initial_layout_sha256,
        "total_rounds": episode.total_rounds,
        "total_civilians": episode.total_civilians,
        "civilians_saved": episode.civilians_saved,
        "civilians_lost": episode.civilians_lost,
        "civilians_unresolved": episode.civilians_remaining,
        "save_rate": episode.save_rate,
        "loss_rate": episode.loss_rate,
        "unresolved_rate": episode.unresolved_rate,
        "invalid_action_rate": episode.invalid_action_rate,
        "invalid_orchestrator_actions": episode.invalid_action_counts_by_role.get("orchestrator", 0),
        "invalid_floor_actions": episode.invalid_action_counts_by_role.get("floor_agent", 0),
        **diagnostics.metrics(),
        "wall_clock_s": episode.wall_clock_s,
    }


def _intervention(
    env: ComparisonEnvironment,
    factual: EpisodeResult,
    policy: Policy,
    max_rounds: int,
    output_dir: Path,
) -> dict:
    case = {
        "family": factual.disaster_family, "tier": factual.tier, "seed": factual.seed,
        "layout_profile": factual.layout_profile, "layout_seed": factual.layout_seed,
    }
    if env.snapshot is None:
        return {**case, "status": "no_accepted_directive"}
    branch, bundle = env.snapshot
    original = bundle.orchestrator_action
    assert original is not None
    branch.intervention_cases = frozenset()
    branch.record_case = None
    wait_action = ActionEnvelopeMA(
        episode_id=original.episode_id,
        round_id=original.round_id,
        agent_id=original.agent_id,
        action_id=original.action_id,
        action_type=ActionTypeMA.wait,
    )
    result = branch.step_multi_agent(bundle.model_copy(update={"orchestrator_action": wait_action}))
    collect_episode(
        branch, policy,
        seed=factual.seed,
        tier=factual.tier,
        disaster_family=DisasterType(factual.disaster_family),
        max_rounds=max_rounds,
        checkpoint_tag="trained_7b_first_directive_as_wait",
        update_normalizer=False,
        jsonl_dir=output_dir / "interventions" / f"{factual.disaster_family}-{factual.tier}-{factual.seed}",
        resume_after=result,
    )
    state = branch.get_internal_state(bundle.episode_id)
    factual_metrics = {
        "saved": factual.civilians_saved,
        "lost": factual.civilians_lost,
        "unresolved": factual.civilians_remaining,
        **env.diagnostics.metrics(),
    }
    wait_metrics = {
        "saved": state.civilians_saved.total,
        "lost": state.civilians_lost.total,
        "unresolved": state.total_civilians.total - state.civilians_saved.total - state.civilians_lost.total,
        **branch.diagnostics.metrics(),
    }
    return {
        **case,
        "status": "completed",
        "round": bundle.round_id,
        "directive_action": original.action_type.value,
        "directive_arguments": original.arguments,
        "factual": factual_metrics,
        "directive_as_wait": wait_metrics,
    }


def _paired_summary(
    rows: list[dict], *, min_save_gain_pp: float, max_latency_ratio: float
) -> list[dict]:
    cases: dict[tuple[str, str, int], dict[str, dict]] = {}
    for row in rows:
        key = (row["family"], row["tier"], row["seed"])
        arm_rows = cases.setdefault(key, {})
        if row["arm"] in arm_rows:
            raise ValueError(f"Repeated evaluation arm for case {key}: {row['arm']}")
        arm_rows[row["arm"]] = row
    groups: dict[tuple[str, str], list[dict]] = {}
    for (family, tier, seed), arm_rows in cases.items():
        if set(arm_rows) != set(ARMS):
            raise ValueError(f"Missing matched arms for {family}/{tier}/{seed}")
        if len({row["initial_layout_sha256"] for row in arm_rows.values()}) != 1:
            raise ValueError(f"Scenario changed across arms for {family}/{tier}/{seed}")
        groups.setdefault((family, tier), []).append(arm_rows)
    rng = random.Random(0)
    reports: list[dict] = []
    for (family, tier), pairs in sorted(groups.items()):
        for baseline in ARMS[1:]:
            save_gain_pp = 100 * mean(pair["trained_7b"]["save_rate"] - pair[baseline]["save_rate"] for pair in pairs)
            clock_ratio = (
                mean(pair["trained_7b"]["wall_clock_s"] for pair in pairs)
                / mean(pair[baseline]["wall_clock_s"] for pair in pairs)
            )
            meets_thresholds = save_gain_pp >= min_save_gain_pp and clock_ratio <= max_latency_ratio
            for metric in METRICS:
                differences = [pair["trained_7b"][metric] - pair[baseline][metric] for pair in pairs]
                bounds = None
                if len(pairs) > 1:
                    bootstrap = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(2000))
                    bounds = [bootstrap[50], bootstrap[1949]]
                reports.append({
                    "family": family, "tier": tier, "stratum": pairs[0]["trained_7b"]["stratum"], "baseline": baseline,
                    "metric": metric, "paired_seeds": len(pairs), "trained_minus_baseline": mean(differences),
                    "bootstrap_95_ci": bounds,
                    "wall_clock_ratio": clock_ratio,
                    "meets_predeclared_point_estimate_thresholds": meets_thresholds,
                })
    return reports


def _adapter_fingerprint(path: Path) -> dict[str, str]:
    config = path / "adapter_config.json"
    weights = sorted(
        file for file in path.glob("adapter_model*")
        if file.is_file() and file.suffix in {".safetensors", ".bin"}
    )
    if not config.is_file() or not weights:
        raise FileNotFoundError(f"Missing adapter configuration or weights at {path}")
    hashes = {}
    for file in (config, *weights):
        with file.open("rb") as stream:
            hashes[file.name] = file_digest(stream, "sha256").hexdigest()
    return hashes


def run_coordinator_comparison(
    *,
    checkpoint: Path,
    config_path: Path,
    output_dir: Path,
    seeds: Sequence[int],
    families: Sequence[str] = tuple(family.value for family in DEFAULT_DISASTER_FAMILIES),
    tiers: Sequence[str] = tuple(STRATA),
    max_rounds: int = 50,
    min_save_gain_pp: float,
    max_latency_ratio: float,
    intervention_cases: frozenset[Case] = frozenset(),
    layout_profile: str | None = None,
) -> Path:
    if layout_profile is not None and layout_profile not in LAYOUT_PROFILES:
        raise ValueError(f"Unknown layout profile {layout_profile!r}; expected one of {LAYOUT_PROFILES}")
    allowed_tiers = set(STRATA) if layout_profile is None else {"easy", "medium", "hard"}
    if (
        not seeds or len(set(seeds)) != len(seeds) or not families or len(set(families)) != len(families)
        or not tiers or len(set(tiers)) != len(tiers) or set(tiers) - allowed_tiers
        or not 0 < max_rounds or not 0 <= min_save_gain_pp <= 100 or not 0 < max_latency_ratio < float("inf")
    ):
        raise ValueError("Provide unique seeds, tiers and families, a positive budget and valid cost/outcome thresholds")
    planned_cases = {(family, tier, seed) for family in families for tier in tiers for seed in seeds}
    if intervention_cases - planned_cases:
        raise ValueError("Every intervention must match a family, tier and seed in the planned suite")
    config = _load_model_config(config_path)
    checkpoint_config = _load_model_config_from_checkpoint(checkpoint)
    if checkpoint_config and any(config[role] != checkpoint_config[role] for role in ("orchestrator", "floor_agent")):
        raise ValueError("The evaluation config model names disagree with checkpoint metadata")
    if config["orchestrator_policy"] != "model":
        raise ValueError("The coordinator comparison requires a model-orchestrator config")
    generation = {**_hf_policy_kwargs(config), "do_sample": False}
    orchestrator_adapter = _adapter_root(checkpoint) / "orchestrator"
    floor_adapters = _checkpoint_floor_specialist_paths(checkpoint)
    for family in families:
        if family not in floor_adapters:
            raise FileNotFoundError(f"Missing frozen {family} floor adapter in checkpoint {checkpoint}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "suite": SUITE, "scenario_suite": PROCEDURAL_SUITE,
        "layout_profile": layout_profile,
        "strata": {tier: layout_profile or STRATA[tier] for tier in tiers},
        "strata_note": (
            "Each tier uses the selected generator layout profile." if layout_profile is not None
            else "Easy uses the standard generator. Hard caps shared stairway capacity at one reservation per round."
        ),
        "max_rounds": max_rounds, "seeds": list(seeds), "families": list(families), "arms": list(ARMS),
        "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
        "coordinator_model": config["orchestrator"], "floor_model": config["floor_agent"],
        "orchestrator_adapter": {
            "path": str(orchestrator_adapter.resolve()), "sha256": _adapter_fingerprint(orchestrator_adapter),
        },
        "floor_adapters": {
            family: {"path": str(floor_adapters[family].resolve()), "sha256": _adapter_fingerprint(floor_adapters[family])}
            for family in families
        },
        "generation": generation, "intervention_cases": sorted(intervention_cases),
        "intervention_note": "Selected cases are rerun separately with snapshots so timing excludes the intervention instrumentation.",
        "minimum_save_gain_pp": min_save_gain_pp, "maximum_wall_clock_ratio": max_latency_ratio,
        "latency_note": "Episode wall-clock time includes policy calls, simulation and logging. Model loading is excluded.",
        "pressure_note": "Mean of observed post-round floor queue-pressure proxies. Exit queue depth is unavailable.",
        "contention_note": "Reservation contention captures trace claims over capacity on explicitly selected resources.",
    }
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    rows = []
    interventions = []
    for family in families:
        floor = ScopeRoutedFloorPolicy(specialist_policies={
            family: hf_policy_factory(str(config["floor_agent"]), lora_adapter_path=str(floor_adapters[family]), **generation)
        })
        for arm in ARMS:
            if arm == "trained_7b":
                coordinator = hf_policy_factory(str(config["orchestrator"]), lora_adapter_path=str(orchestrator_adapter), **generation)
            elif arm == "base_7b":
                coordinator = hf_policy_factory(str(config["orchestrator"]), **generation)
            else:
                coordinator = ScriptedCoordinator(always_wait=arm == "wait")
            policy = MatchedRolePolicy(orchestrator_policy=coordinator, floor_policy=floor)
            diagnostics_by_case: dict[Case, EpisodeDiagnostics] = {}

            def record_case(env: ComparisonEnvironment) -> None:
                assert env.case is not None
                diagnostics_by_case[env.case] = env.diagnostics

            suite = run_fixed_suite(
                lambda: policy, tiers=tiers, seeds=seeds, disaster_families=(family,), max_rounds=max_rounds,
                scenario_suite=PROCEDURAL_SUITE, layout_profile=layout_profile,
                environment_factory=lambda: ComparisonEnvironment(frozenset(), record_case),
                label=arm, output_dir=output_dir / family / arm,
            )
            for episode in suite.episodes:
                key = (episode.disaster_family, episode.tier, episode.seed)
                rows.append(_episode_row(episode, arm, diagnostics_by_case[key]))
                if arm == "trained_7b" and key in intervention_cases:
                    env = ComparisonEnvironment(frozenset({key}))
                    factual = run_fixed_suite(
                        lambda: policy, tiers=(episode.tier,), seeds=(episode.seed,),
                        disaster_families=(family,), max_rounds=max_rounds,
                        scenario_suite=PROCEDURAL_SUITE, layout_profile=layout_profile,
                        environment_factory=lambda: env, label="trained_7b_with_snapshot",
                        output_dir=output_dir / "interventions" / f"{family}-{episode.tier}-{episode.seed}" / "factual",
                    ).episodes[0]
                    interventions.append(_intervention(env, factual, policy, max_rounds, output_dir))
            del policy, coordinator
        del floor

    with (output_dir / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = output_dir / "paired_summary.json"
    summary_path.write_text(json.dumps(_paired_summary(
        rows, min_save_gain_pp=min_save_gain_pp, max_latency_ratio=max_latency_ratio,
    ), indent=2), encoding="utf-8")
    (output_dir / "interventions.json").write_text(json.dumps(interventions, indent=2), encoding="utf-8")
    return summary_path


def _parse_case(value: str) -> Case:
    try:
        family, tier, seed = value.split(":")
        return family, tier, int(seed)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use FAMILY:TIER:SEED") from exc


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--trained-checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seeds", required=True, help="Comma-separated seeds reserved before evaluation")
    parser.add_argument("--families", default="fire,flood,gas")
    parser.add_argument("--tiers", default="easy,hard")
    parser.add_argument("--layout-profile", choices=LAYOUT_PROFILES)
    parser.add_argument("--max-rounds", default=50, type=int)
    parser.add_argument("--min-save-gain-pp", required=True, type=float)
    parser.add_argument("--max-latency-ratio", required=True, type=float)
    parser.add_argument("--intervention", action="append", type=_parse_case, default=[], metavar="FAMILY:TIER:SEED")
    args = parser.parse_args(argv)
    path = run_coordinator_comparison(
        checkpoint=args.checkpoint, config_path=args.config, output_dir=args.output_dir,
        seeds=tuple(int(seed) for seed in args.seeds.split(",")),
        families=tuple(args.families.split(",")), tiers=tuple(args.tiers.split(",")),
        max_rounds=args.max_rounds, min_save_gain_pp=args.min_save_gain_pp,
        max_latency_ratio=args.max_latency_ratio, intervention_cases=frozenset(args.intervention),
        layout_profile=args.layout_profile,
    )
    print(f"Paired coordinator results written to {path}")


if __name__ == "__main__":
    main()
