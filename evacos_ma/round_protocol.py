"""Fixed-round multi-agent protocol.

Implements BLUEPRINT §"Round Protocol" steps 1–9. Each round:
1. Freeze world snapshot (determinism anchor).
2. Process orchestrator directives (issue / supersede / expire).
3. Validate role permissions.
4. Apply orchestrator override (replaces floor action).
5. Build per-agent observations from snapshot (Phase 4 helpers).
6. Default missing floor actions to wait.
7. Intent validation + arbitration.
8. Apply accepted actions atomically.
9. Emit events, reward breakdowns, RoundTrace.

`step_multi_agent` in `env.py` delegates here.
"""

from __future__ import annotations

import copy
import hashlib
import random
import uuid
from typing import Any, Optional

from evacos_ma.arbitration import Arbitrator
from evacos_ma.directives import DirectiveStore
from evacos_ma.permissions import validate_action_for_role
from evacos_ma.schemas.multi_agent import (
    ACTION_TYPE_TO_ARGS,
    ActionEnvelopeMA,
    ActionTypeMA,
    AgentId,
    AgentRole,
    Directive,
    DirectivePriority,
    FloorAgentObservationMA,
    OrchestratorObservationMA,
    OverrideFloorAgentArgs,
    RationaleAuditRow,
    RewardBreakdown,
    RoleReward,
    RewardsByRole,
    StepResultInfo,
    StepResultMA,
    WaitArgs,
)


class RoundResult:
    """Output of a single round."""

    __slots__ = (
        "accepted_actions",
        "rejected_actions",
        "reservation_trace",
        "arbitration_trace",
        "round_events",
        "override_applied",
        "counterfactual_deltas",
        "directive_issued_count",
        "directive_addressed_count",
        "priority_directive_issued_count",
        "priority_order_submitted",
        "priority_order_used",
        "priority_unknown_floor_ids",
        "priority_duplicate_floor_ids",
        "priority_order_repeated",
        "priority_top_floor",
        "priority_directive_id",
        "priority_rejection_reason",
    )

    def __init__(
        self,
        accepted_actions: list[ActionEnvelopeMA],
        rejected_actions: list[dict[str, Any]],
        reservation_trace: list[dict[str, Any]],
        arbitration_trace: list[dict[str, Any]],
        round_events: list[dict[str, Any]],
        override_applied: dict[str, str] | None = None,
        counterfactual_deltas: dict[str, float] | None = None,
        directive_issued_count: int = 0,
        directive_addressed_count: int = 0,
        priority_directive_issued_count: int = 0,
        priority_order_submitted: list[str] | None = None,
        priority_order_used: list[str] | None = None,
        priority_unknown_floor_ids: list[str] | None = None,
        priority_duplicate_floor_ids: list[str] | None = None,
        priority_order_repeated: bool = False,
        priority_top_floor: str | None = None,
        priority_directive_id: str | None = None,
        priority_rejection_reason: str | None = None,
    ) -> None:
        self.accepted_actions = accepted_actions
        self.rejected_actions = rejected_actions
        self.reservation_trace = reservation_trace
        self.arbitration_trace = arbitration_trace
        self.round_events = round_events
        self.override_applied = override_applied or {}
        self.counterfactual_deltas = counterfactual_deltas or {}
        self.directive_issued_count = directive_issued_count
        self.directive_addressed_count = directive_addressed_count
        self.priority_directive_issued_count = priority_directive_issued_count
        self.priority_order_submitted = priority_order_submitted or []
        self.priority_order_used = priority_order_used or []
        self.priority_unknown_floor_ids = priority_unknown_floor_ids or []
        self.priority_duplicate_floor_ids = priority_duplicate_floor_ids or []
        self.priority_order_repeated = priority_order_repeated
        self.priority_top_floor = priority_top_floor
        self.priority_directive_id = priority_directive_id
        self.priority_rejection_reason = priority_rejection_reason


# ---------------------------------------------------------------------------
# Snapshot helpers
# ---------------------------------------------------------------------------

def _freeze_snapshot(env: Any, ep: Any) -> dict[str, Any]:
    """Create an immutable-ish snapshot of world state for this round.

    Uses deep-copy of building + occupancy counts.  The snapshot is the
    determinism anchor — all intent validation reads from this, not live
    state.

    We chose ``copy.deepcopy`` over a frozen view because the episode state
    contains Pydantic models that are cheap to deep-copy and this avoids
    inventing a separate immutable layer.
    """
    building = ep.building
    stairwell_capacities: dict[str, int] = {}
    for floor in building.floors:
        for sw in floor.stairwells:
            stairwell_capacities.setdefault(sw.stairwell_id, sw.capacity_per_step)

    exit_throughputs: dict[str, int] = {}
    for floor in building.floors:
        for ex in floor.exits:
            # Default throughput per round
            exit_throughputs.setdefault(ex.exit_id, 10)

    return {
        "step": ep.step,
        "building_copy": copy.deepcopy(building),
        "civilians_saved": (
            ep.civilians_saved.mobile
            + ep.civilians_saved.injured
            + ep.civilians_saved.mobility_impaired
        ),
        "civilians_lost": (
            ep.civilians_lost.mobile
            + ep.civilians_lost.injured
            + ep.civilians_lost.mobility_impaired
        ),
        "stairwell_capacities": stairwell_capacities,
        "exit_throughputs": exit_throughputs,
    }


def _compute_team_progress(snapshot: dict[str, Any]) -> float:
    """Compute a scalar team-progress metric from a snapshot.

    Uses civilians_saved minus civilians_lost as a simple metric.
    """
    return float(snapshot["civilians_saved"] - snapshot["civilians_lost"])


def _counterfactual_seed(episode_id: str, round_id: int, agent_id: str) -> int:
    material = f"{episode_id}:{round_id}:{agent_id}".encode("utf-8")
    return int(hashlib.sha256(material).hexdigest()[:16], 16)


def _sample_occupancy_bucket(source: Any, rng: random.Random) -> str | None:
    buckets = [
        ("mobile", getattr(source, "mobile", 0)),
        ("injured", getattr(source, "injured", 0)),
        ("mobility_impaired", getattr(source, "mobility_impaired", 0)),
    ]
    total = sum(count for _, count in buckets)
    if total <= 0:
        return None
    pick = rng.randrange(total)
    running = 0
    for name, count in buckets:
        running += count
        if pick < running:
            return name
    return buckets[0][0]


def _increment_counter(source: Any, field_name: str) -> None:
    setattr(source, field_name, getattr(source, field_name, 0) + 1)


def _room_risk(room: Any) -> float:
    hazard = room.hazard
    structural_penalty = max(0.0, 1.0 - getattr(hazard, "structural_integrity", 1.0))
    return (
        float(getattr(hazard, "severity", 0.0))
        + float(getattr(hazard, "smoke", 0.0))
        + float(getattr(hazard, "water_level", 0.0))
        + structural_penalty
    )


def _lookup_stairwell_for_action(stairwell_lookup: dict[str, Any], action: ActionEnvelopeMA) -> Any | None:
    stairwell_id = action.arguments.get("stairwell_id", "")
    if stairwell_id:
        return stairwell_lookup.get(stairwell_id)

    source_floor = action.arguments.get("source_floor_id")
    target_floor = action.arguments.get("target_floor_id")
    if source_floor is None or target_floor is None:
        return None

    for stairwell in stairwell_lookup.values():
        floor_ids = set(getattr(stairwell, "floor_ids", []))
        if source_floor in floor_ids and target_floor in floor_ids:
            return stairwell
    return None


def _route_exit_id(action: ActionEnvelopeMA, exit_lookup: dict[str, Any]) -> str:
    exit_id = action.arguments.get("exit_id", "")
    if exit_id:
        return str(exit_id)
    to_room_id = action.arguments.get("to_room_id", "")
    return str(to_room_id) if to_room_id in exit_lookup else ""


def _route_stairwell_id(action: ActionEnvelopeMA, stairwell_lookup: dict[str, Any]) -> str:
    stairwell_id = action.arguments.get("stairwell_id", "")
    if stairwell_id:
        return str(stairwell_id)
    to_room_id = action.arguments.get("to_room_id", "")
    return str(to_room_id) if to_room_id in stairwell_lookup else ""


def _validate_known_action_targets(env: Any, ep: Any, action: ActionEnvelopeMA) -> str | None:
    """Reject syntactically valid actions that point at non-existent resources."""
    room_lookup = env._room_lookup(ep.building)
    exit_lookup = env._exit_lookup(ep.building)
    stairwell_lookup = env._stairwell_lookup(ep.building)

    if action.action_type == ActionTypeMA.route_within_floor:
        exit_id = str(action.arguments.get("exit_id") or "")
        stairwell_id = str(action.arguments.get("stairwell_id") or "")
        to_room_id = str(action.arguments.get("to_room_id") or "")

        if exit_id and exit_id not in exit_lookup:
            return f"unknown_exit_id: {exit_id}"
        if stairwell_id and stairwell_id not in stairwell_lookup:
            return f"unknown_stairwell_id: {stairwell_id}"
        if to_room_id and (
            to_room_id not in room_lookup
            and to_room_id not in exit_lookup
            and to_room_id not in stairwell_lookup
        ):
            return f"unknown_route_target_id: {to_room_id}"
        if not (exit_id or stairwell_id or to_room_id):
            return "route_within_floor_missing_target"
        return None

    if action.action_type in {ActionTypeMA.prioritize_room, ActionTypeMA.lockdown_room}:
        room_id = str(action.arguments.get("room_id") or "")
        if not room_id:
            return f"{action.action_type.value}_missing_room_id"
        if room_id not in room_lookup:
            return f"unknown_room_id: {room_id}"
        return None

    if action.action_type == ActionTypeMA.open_exit:
        exit_id = str(action.arguments.get("exit_id") or "")
        if not exit_id:
            return "open_exit_missing_exit_id"
        if exit_id not in exit_lookup:
            return f"unknown_exit_id: {exit_id}"
        return None

    if action.action_type == ActionTypeMA.route_between_floors:
        stairwell_id = str(action.arguments.get("stairwell_id") or "")
        if stairwell_id and stairwell_id not in stairwell_lookup:
            return f"unknown_stairwell_id: {stairwell_id}"
        return None

    return None


def _floor_public_id_from_value(floor_id: Any) -> str:
    text = str(floor_id)
    return text if text.startswith("floor_") else f"floor_{text}"


def _normalize_priority_floor_order(
    ep: Any,
    raw_order: Any,
) -> tuple[list[str], list[str], list[str], list[str], str | None]:
    """Return submitted, valid, unknown, duplicate floor ids and rejection reason."""
    if not isinstance(raw_order, list):
        return [], [], [], [], "priority_order_must_be_list"

    public_by_public: dict[str, str] = {}
    public_by_internal: dict[str, str] = {}
    for floor in ep.building.floors:
        public = _floor_public_id_from_value(getattr(floor, "floor_id", ""))
        public_by_public[public] = public
        public_by_internal[str(getattr(floor, "floor_id", ""))] = public

    submitted: list[str] = []
    used: list[str] = []
    unknown: list[str] = []
    duplicates: list[str] = []
    seen: set[str] = set()
    for item in raw_order:
        if not isinstance(item, str) or not item.strip():
            unknown.append(str(item))
            continue
        raw = item.strip()
        submitted.append(raw)
        canonical = public_by_public.get(raw) or public_by_internal.get(raw)
        if canonical is None:
            unknown.append(raw)
            continue
        if canonical in seen:
            duplicates.append(canonical)
            continue
        seen.add(canonical)
        used.append(canonical)

    if not submitted:
        return submitted, used, unknown, duplicates, "priority_order_empty"
    if not used:
        return submitted, used, unknown, duplicates, "priority_order_has_no_known_floors"
    return submitted, used, unknown, duplicates, None


def _has_repeated_priority_order(
    directive_store: DirectiveStore,
    priority_top_floor: str,
    round_id: int,
    priority_order_used: list[str],
) -> bool:
    """Return True when an active priority directive already has this exact order."""
    for directive in directive_store.matching_directives(priority_top_floor, round_id):
        if directive.directive_type != "prioritize_floor_egress":
            continue
        previous_order = directive.params.get("ordered_floor_ids", [])
        if list(previous_order) == list(priority_order_used):
            return True
    return False


def _lookup_elevator_for_action(env: Any, ep_copy: Any, action: ActionEnvelopeMA) -> Any | None:
    elevator_lookup = env._elevator_lookup(ep_copy.building)
    elevator_id = action.arguments.get("elevator_id", "")
    if elevator_id:
        return elevator_lookup.get(elevator_id)

    target_floor = action.arguments.get("target_floor_id")
    for elevator in elevator_lookup.values():
        if target_floor is None or target_floor in getattr(elevator, "floor_ids", []):
            return elevator
    return None


def _apply_counterfactual_action(
    env: Any,
    ep_copy: Any,
    action: ActionEnvelopeMA,
    rng: random.Random,
) -> None:
    room_lookup = env._room_lookup(ep_copy.building)
    exit_lookup = env._exit_lookup(ep_copy.building)
    stairwell_lookup = env._stairwell_lookup(ep_copy.building)

    if action.action_type == ActionTypeMA.wait:
        return

    if action.action_type == ActionTypeMA.evacuate_floor_priority:
        # The real effect is the high-priority directive issued in run_round.
        # Keep this explicit so priority actions never rely on accidental fallthrough.
        return

    if action.action_type == ActionTypeMA.prioritize_room:
        room = room_lookup.get(action.arguments.get("room_id", ""))
        if room is None or room.occupancy.total <= 0:
            return
        bucket = _sample_occupancy_bucket(room.occupancy, rng)
        if bucket is None:
            return
        if _room_risk(room) >= 1.0 or not room.accessible or not room.hazard.passable:
            _increment_counter(ep_copy.civilians_lost, bucket)
        else:
            _increment_counter(ep_copy.civilians_saved, bucket)
        return

    if action.action_type == ActionTypeMA.route_within_floor:
        exit_id = _route_exit_id(action, exit_lookup)
        if exit_id:
            exit_obj = exit_lookup.get(exit_id)
            if exit_obj is not None and not exit_obj.blocked:
                _increment_counter(ep_copy.civilians_saved, "mobile")
            return

        stairwell_id = _route_stairwell_id(action, stairwell_lookup)
        if stairwell_id:
            stairwell = stairwell_lookup.get(stairwell_id)
            if stairwell is not None and not getattr(stairwell, "blocked", False):
                _increment_counter(ep_copy.civilians_saved, "mobile")
            else:
                _increment_counter(ep_copy.civilians_lost, "mobile")
            return

        room = room_lookup.get(action.arguments.get("to_room_id", ""))
        if room is None:
            return
        if _room_risk(room) >= 1.0 or not room.hazard.passable:
            _increment_counter(ep_copy.civilians_lost, "mobile")
        else:
            _increment_counter(ep_copy.civilians_saved, "mobile")
        return

    if action.action_type == ActionTypeMA.open_exit:
        exit_obj = exit_lookup.get(action.arguments.get("exit_id", ""))
        if exit_obj is not None:
            exit_obj.blocked = False
            _increment_counter(ep_copy.civilians_saved, "mobile")
        return

    if action.action_type == ActionTypeMA.route_between_floors:
        stairwell = _lookup_stairwell_for_action(stairwell_lookup, action)
        if stairwell is None or getattr(stairwell, "blocked", False):
            _increment_counter(ep_copy.civilians_lost, "mobile")
        else:
            _increment_counter(ep_copy.civilians_saved, "mobile")
        return

    if action.action_type == ActionTypeMA.call_elevator:
        elevator = _lookup_elevator_for_action(env, ep_copy, action)
        if (
            elevator is not None
            and getattr(elevator, "operational", True)
            and not getattr(elevator, "blocked", False)
            and not getattr(elevator, "disabled", False)
        ):
            _increment_counter(ep_copy.civilians_saved, "mobile")
        return

    if action.action_type == ActionTypeMA.lockdown_room:
        room = room_lookup.get(action.arguments.get("room_id", ""))
        if room is not None:
            room.accessible = False
            if _room_risk(room) >= 1.0 and room.occupancy.total > 0:
                _increment_counter(ep_copy.civilians_saved, "mobile")
        return


# ---------------------------------------------------------------------------
# Counterfactual simulation
# ---------------------------------------------------------------------------

def _run_counterfactual(
    env: Any,
    ep: Any,
    action: ActionEnvelopeMA,
    horizon: int = 3,
    seed: int = 0,
) -> float:
    """Simulate *action* for *horizon* rounds (wait-only for other agents).

    Returns the team progress after the simulation.
    Does NOT mutate real episode state — works on a deep copy.
    """
    ep_copy = copy.deepcopy(ep)
    rng = random.Random(seed)

    for h in range(horizon):
        if h == 0:
            _apply_counterfactual_action(env, ep_copy, action, rng)
        ep_copy.step += 1

    return _compute_team_progress(_freeze_snapshot(env, ep_copy))


def _compute_counterfactual_delta(
    env: Any,
    ep: Any,
    original_action: ActionEnvelopeMA,
    replacement_action: ActionEnvelopeMA,
    horizon: int = 3,
) -> float:
    """Compute counterfactual_delta = override_progress - original_progress.

    Both simulations use identical RNG seed derived from episode state.
    """
    base_seed = _counterfactual_seed(
        ep.episode_id,
        replacement_action.round_id,
        replacement_action.agent_id,
    )
    override_progress = _run_counterfactual(
        env, ep, replacement_action, horizon=horizon, seed=base_seed,
    )
    original_progress = _run_counterfactual(
        env, ep, original_action, horizon=horizon, seed=base_seed,
    )
    return override_progress - original_progress


# ---------------------------------------------------------------------------
# Round protocol
# ---------------------------------------------------------------------------

class RoundProtocol:
    """Orchestrates one fixed round of the multi-agent protocol."""

    def __init__(self) -> None:
        self._arbitrator = Arbitrator()

    def run_round(
        self,
        env: Any,
        ep: Any,
        orchestrator_action: Optional[ActionEnvelopeMA],
        floor_actions: dict[AgentId, ActionEnvelopeMA],
        round_id: int,
        directive_store: DirectiveStore,
        handoff_store: list[dict[str, Any]],
    ) -> RoundResult:
        """Execute one round of the protocol. Returns RoundResult.

        *env* and *ep* are the live EvacEnvironment and EpisodeStateInternal.
        """
        # --- Step 1: freeze snapshot ---
        snapshot = _freeze_snapshot(env, ep)

        # --- Step 2: process directives ---
        rejections: list[dict[str, Any]] = []
        round_events: list[dict[str, Any]] = []
        directive_issued_count = 0
        directive_addressed_count = 0
        priority_directive_issued_count = 0
        priority_order_submitted: list[str] = []
        priority_order_used: list[str] = []
        priority_unknown_floor_ids: list[str] = []
        priority_duplicate_floor_ids: list[str] = []
        priority_order_repeated = False
        priority_top_floor: str | None = None
        priority_directive_id: str | None = None
        priority_rejection_reason: str | None = None

        if orchestrator_action is not None and orchestrator_action.action_type == ActionTypeMA.broadcast_directive:
            directive_data = orchestrator_action.arguments.get("directive")
            if directive_data is not None:
                try:
                    directive = Directive.model_validate(directive_data)
                except Exception as exc:
                    rejections.append({
                        "agent_id": orchestrator_action.agent_id,
                        "action_id": orchestrator_action.action_id,
                        "action_type": orchestrator_action.action_type.value,
                        "reason": f"invalid_directive_payload: {exc}",
                    })
                    orchestrator_action = None
                else:
                    directive_store.issue(directive)
                    directive_issued_count += 1
                    directive_addressed_count += self._mark_addressed_handoffs_for_directive(
                        handoff_store, directive,
                    )

        # Tick directives for expiration
        directive_store.tick(round_id)

        # --- Step 3: role permission validation ---
        if orchestrator_action is not None:
            vr = validate_action_for_role(orchestrator_action, AgentRole.orchestrator)
            if not vr.valid:
                rejections.append({
                    "agent_id": orchestrator_action.agent_id,
                    "action_id": orchestrator_action.action_id,
                    "action_type": orchestrator_action.action_type.value,
                    "reason": vr.reason,
                })

        validated_floor_actions: dict[AgentId, ActionEnvelopeMA] = {}
        for agent_id, action in floor_actions.items():
            vr = validate_action_for_role(action, AgentRole.floor_agent)
            if not vr.valid:
                rejections.append({
                    "agent_id": agent_id,
                    "action_id": action.action_id,
                    "action_type": action.action_type.value,
                    "reason": vr.reason,
                })
            elif target_reason := _validate_known_action_targets(env, ep, action):
                rejections.append({
                    "agent_id": agent_id,
                    "action_id": action.action_id,
                    "action_type": action.action_type.value,
                    "reason": target_reason,
                })
            else:
                validated_floor_actions[agent_id] = action

        # If orchestrator was rejected, null it out
        if orchestrator_action is not None and any(
            r["action_id"] == orchestrator_action.action_id for r in rejections
        ):
            orchestrator_action = None

        if orchestrator_action is not None and orchestrator_action.action_type == ActionTypeMA.evacuate_floor_priority:
            (
                priority_order_submitted,
                priority_order_used,
                priority_unknown_floor_ids,
                priority_duplicate_floor_ids,
                priority_rejection_reason,
            ) = _normalize_priority_floor_order(
                ep,
                orchestrator_action.arguments.get("ordered_floor_ids"),
            )
            if priority_rejection_reason is not None:
                rejections.append(
                    {
                        "agent_id": orchestrator_action.agent_id,
                        "action_id": orchestrator_action.action_id,
                        "action_type": orchestrator_action.action_type.value,
                        "reason": priority_rejection_reason,
                    }
                )
                round_events.append(
                    {
                        "event_type": "evacuate_floor_priority_rejected",
                        "action_id": orchestrator_action.action_id,
                        "priority_order_submitted": priority_order_submitted,
                        "unknown_floor_ids": priority_unknown_floor_ids,
                        "duplicate_floor_ids": priority_duplicate_floor_ids,
                        "reason": priority_rejection_reason,
                    }
                )
                orchestrator_action = None
            else:
                priority_top_floor = priority_order_used[0]
                priority_order_repeated = _has_repeated_priority_order(
                    directive_store,
                    priority_top_floor,
                    round_id,
                    priority_order_used,
                )
                priority_directive_id = (
                    "priority_"
                    + uuid.uuid5(
                        uuid.NAMESPACE_OID,
                        f"{ep.episode_id}:{round_id}:{orchestrator_action.action_id}:evacuate_floor_priority",
                    ).hex[:12]
                )
                directive = Directive(
                    directive_id=priority_directive_id,
                    target=priority_top_floor,
                    directive_type="prioritize_floor_egress",
                    params={
                        "ordered_floor_ids": list(priority_order_used),
                        "top_floor_id": priority_top_floor,
                        "source_action_id": orchestrator_action.action_id,
                    },
                    priority=DirectivePriority.high,
                    issued_round=round_id,
                    ttl_rounds=3,
                    human_readable_note="Orchestrator priority floor order.",
                )
                directive_store.issue(directive)
                priority_directive_issued_count = 1
                round_events.append(
                    {
                        "event_type": "evacuate_floor_priority_issued",
                        "action_id": orchestrator_action.action_id,
                        "directive_id": priority_directive_id,
                        "priority_order_submitted": priority_order_submitted,
                        "priority_order_used": priority_order_used,
                        "priority_order_repeated": priority_order_repeated,
                        "priority_top_floor": priority_top_floor,
                        "unknown_floor_ids": priority_unknown_floor_ids,
                        "duplicate_floor_ids": priority_duplicate_floor_ids,
                    }
                )

        # --- Step 4: apply orchestrator override ---
        override_targets: dict[str, ActionEnvelopeMA] = {}
        counterfactual_deltas: dict[str, float] = {}
        override_applied: dict[str, str] = {}

        if orchestrator_action is not None and orchestrator_action.action_type == ActionTypeMA.override_floor_agent:
            target_agent = orchestrator_action.arguments.get("target_floor_agent_id", "")
            replacement_type_str = orchestrator_action.arguments.get("replacement_action_type", "wait")
            replacement_args = orchestrator_action.arguments.get("replacement_arguments", {})

            try:
                replacement_type = ActionTypeMA(replacement_type_str)
            except ValueError:
                rejections.append({
                    "agent_id": orchestrator_action.agent_id,
                    "action_id": orchestrator_action.action_id,
                    "action_type": orchestrator_action.action_type.value,
                    "reason": f"invalid_override_replacement_type: {replacement_type_str!r}",
                })
            else:
                if target_agent not in validated_floor_actions:
                    rejections.append({
                        "agent_id": orchestrator_action.agent_id,
                        "action_id": orchestrator_action.action_id,
                        "action_type": orchestrator_action.action_type.value,
                        "reason": f"invalid_override_target: {target_agent}",
                    })
                else:
                    replacement_action = ActionEnvelopeMA(
                        episode_id=ep.episode_id,
                        round_id=round_id,
                        agent_id=target_agent,
                        action_id=f"override_{orchestrator_action.action_id}",
                        action_type=replacement_type,
                        arguments=replacement_args if isinstance(replacement_args, dict) else {},
                    )
                    role_check = validate_action_for_role(replacement_action, AgentRole.floor_agent)
                    try:
                        if not isinstance(replacement_args, dict):
                            raise ValueError("replacement arguments must be an object")
                        ACTION_TYPE_TO_ARGS[replacement_type].model_validate(replacement_args)
                    except ValueError:
                        replacement_error = "invalid_override_replacement_arguments"
                    else:
                        replacement_error = (
                            _validate_known_action_targets(env, ep, replacement_action)
                            if role_check.valid else role_check.reason
                        )
                    if replacement_error is not None:
                        rejections.append({
                            "agent_id": orchestrator_action.agent_id,
                            "action_id": orchestrator_action.action_id,
                            "action_type": orchestrator_action.action_type.value,
                            "reason": replacement_error,
                        })
                    else:
                        original_action = validated_floor_actions[target_agent]
                        counterfactual_deltas[target_agent] = _compute_counterfactual_delta(
                            env, ep, original_action, replacement_action, horizon=3,
                        )
                        validated_floor_actions[target_agent] = replacement_action
                        override_targets[target_agent] = replacement_action
                        override_applied[target_agent] = orchestrator_action.arguments.get("rationale", "orchestrator_override")

        # --- Step 5: record handoff escalations ---
        for agent_id, action in list(validated_floor_actions.items()):
            if action.action_type == ActionTypeMA.handoff_to_orchestrator:
                handoff_store.append({
                    "agent_id": agent_id,
                    "floor_id": action.arguments.get("floor_id", ""),
                    "category": action.arguments.get("category", "resource_contention"),
                    "urgency": action.arguments.get("urgency", "normal"),
                    "note": action.arguments.get("note", ""),
                    "round_id": round_id,
                    "addressed": False,
                })

        # --- Step 6: default missing floor actions to wait ---
        for floor in ep.building.floors:
            agent_id = f"floor_{floor.floor_id}_agent"
            if agent_id not in validated_floor_actions:
                validated_floor_actions[agent_id] = ActionEnvelopeMA(
                    episode_id=ep.episode_id,
                    round_id=round_id,
                    agent_id=agent_id,
                    action_id=f"wait_{agent_id}_{round_id}",
                    action_type=ActionTypeMA.wait,
                    arguments={},
                )

        # --- Step 7: intent validation + arbitration ---
        arb_result = self._arbitrator.arbitrate(
            snapshot=snapshot,
            orchestrator_action=orchestrator_action,
            floor_actions=validated_floor_actions,
            directive_store=directive_store,
            round_id=round_id,
            override_targets=override_targets,
        )

        # Merge role rejections with arbitration rejections
        all_rejections = rejections + arb_result.rejections

        # --- Step 8: apply accepted actions atomically ---
        applied, apply_rejections = self._apply(env, ep, arb_result.accepted)
        all_rejections.extend(apply_rejections)
        if orchestrator_action is not None and override_targets:
            applied_ids = {action.action_id for action in applied}
            for target_agent, replacement in override_targets.items():
                if replacement.action_id in applied_ids:
                    self._mark_addressed_handoffs_for_floor(handoff_store, target_agent)
                    continue
                override_applied.pop(target_agent, None)
                counterfactual_deltas.pop(target_agent, None)
                for rejection in all_rejections:
                    if rejection["action_id"] == replacement.action_id:
                        rejection["agent_id"] = orchestrator_action.agent_id
                        rejection["action_id"] = orchestrator_action.action_id
                        rejection["action_type"] = orchestrator_action.action_type.value
                        rejection["reason"] = f"override_replacement_rejected: {rejection['reason']}"
        rejected_ids = {(rejection["agent_id"], rejection["action_id"]) for rejection in all_rejections}

        # --- Step 9: emit ---
        return RoundResult(
            accepted_actions=[
                action for action in applied if (action.agent_id, action.action_id) not in rejected_ids
            ],
            rejected_actions=all_rejections,
            reservation_trace=arb_result.reservation_trace,
            arbitration_trace=arb_result.arbitration_trace,
            round_events=round_events,
            override_applied=override_applied,
            counterfactual_deltas=counterfactual_deltas,
            directive_issued_count=directive_issued_count,
            directive_addressed_count=directive_addressed_count,
            priority_directive_issued_count=priority_directive_issued_count,
            priority_order_submitted=priority_order_submitted,
            priority_order_used=priority_order_used,
            priority_unknown_floor_ids=priority_unknown_floor_ids,
            priority_duplicate_floor_ids=priority_duplicate_floor_ids,
            priority_order_repeated=priority_order_repeated,
            priority_top_floor=priority_top_floor,
            priority_directive_id=priority_directive_id,
            priority_rejection_reason=priority_rejection_reason,
        )

    def _apply(
        self, env: Any, ep: Any, accepted: list[ActionEnvelopeMA],
    ) -> tuple[list[ActionEnvelopeMA], list[dict[str, Any]]]:
        """Apply physical actions in arbitration order against the live state."""
        applied = []
        rejections = []
        for action in accepted:
            reason = env._apply_multi_agent_action(ep, action)
            if reason is None:
                applied.append(action)
            else:
                rejections.append({
                    "agent_id": action.agent_id,
                    "action_id": action.action_id,
                    "action_type": action.action_type.value,
                    "reason": reason,
                })
        return applied, rejections

    def _mark_addressed_handoffs_for_directive(
        self,
        handoff_store: list[dict[str, Any]],
        directive: Directive,
    ) -> int:
        addressed = 0
        for handoff in handoff_store:
            if handoff.get("addressed"):
                continue
            if directive.target == "all":
                handoff["addressed"] = True
                addressed += 1
                continue
            floor_id = handoff.get("floor_id", "")
            agent_id = handoff.get("agent_id", "")
            if directive.target in {floor_id, agent_id}:
                handoff["addressed"] = True
                addressed += 1
        return addressed

    def _mark_addressed_handoffs_for_floor(
        self,
        handoff_store: list[dict[str, Any]],
        target_agent: str,
    ) -> None:
        floor_id = target_agent.rsplit("_agent", 1)[0] if target_agent.endswith("_agent") else target_agent
        for handoff in handoff_store:
            if handoff.get("addressed"):
                continue
            if handoff.get("agent_id") == target_agent or handoff.get("floor_id") == floor_id:
                handoff["addressed"] = True
