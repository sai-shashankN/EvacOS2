"""Feasibility validator for procedurally generated instances."""

from __future__ import annotations

import json
import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Collection

from evacos_ma.models import Building, Exit, Room, ScheduledEvent

from procgen._oracle import build_adjacency, min_path_per_floor, run_oracle
from procgen.generator import GeneratedInstance, Tier, generate_instance

logger = logging.getLogger(__name__)
PROCGEN_MAX_ATTEMPTS = 20


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    oracle_save_rate: float
    min_path_length_per_floor: dict[int, int]
    earliest_blockage_round: int | None
    reasons: list[str]


def _collect_exits(building: Building) -> dict[str, Exit]:
    exits: dict[str, Exit] = {}
    for floor in building.floors:
        for exit_obj in floor.exits:
            exits.setdefault(exit_obj.exit_id, exit_obj)
    return exits


def _collect_rooms(building: Building) -> dict[str, Room]:
    return {room.room_id: room for floor in building.floors for room in floor.rooms}


def _room_has_t0_path(adj: dict[str, set[str]], exit_ids: set[str], room_id: str) -> bool:
    visited = {room_id}
    queue = deque([room_id])
    while queue:
        node = queue.popleft()
        if node in exit_ids:
            return True
        for neighbor in adj.get(node, set()):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return False


def _check_connectivity(building: Building, adj: dict[str, set[str]]) -> list[str]:
    reasons: list[str] = []
    exit_ids = {exit_id for exit_id, exit_obj in _collect_exits(building).items() if not exit_obj.blocked}
    for floor in building.floors:
        for room in floor.rooms:
            if not room.accessible or not room.hazard.passable:
                if room.occupancy.total > 0:
                    reasons.append(
                        f"Occupied room {room.room_id} on floor {floor.floor_id} is inaccessible at t=0"
                    )
                continue
            if not _room_has_t0_path(adj, exit_ids, room.room_id):
                reasons.append(
                    f"Room {room.room_id} on floor {floor.floor_id} has no path to exit at t=0"
                )
    return reasons


def _check_stair_free_routes(building: Building) -> list[str]:
    adj = build_adjacency(building, allow_stairs=False)
    exit_ids = {exit_id for exit_id, exit_obj in _collect_exits(building).items() if not exit_obj.blocked}
    return [
        f"Mobility-impaired civilians in room {room.room_id} on floor {room.floor_id} "
        "have no stair-free path to exit at t=0"
        for room in _collect_rooms(building).values()
        if room.occupancy.mobility_impaired > 0 and room.accessible and room.hazard.passable
        and not _room_has_t0_path(adj, exit_ids, room.room_id)
    ]


def _check_inter_floor_connectivity(building: Building, adj: dict[str, set[str]]) -> list[str]:
    reasons: list[str] = []
    room_floors = {room_id: room.floor_id for room_id, room in _collect_rooms(building).items()}
    sink_floors = {
        exit_obj.floor_id
        for exit_obj in _collect_exits(building).values()
        if exit_obj.exit_id in adj.get(exit_obj.adjacent_room_id, set())
    }
    floor_graph: dict[int, set[int]] = {floor.floor_id: set() for floor in building.floors}
    for source, targets in adj.items():
        source_floor = room_floors[source]
        for target in targets:
            if target in room_floors and room_floors[target] != source_floor:
                floor_graph[source_floor].add(room_floors[target])

    for floor in sorted(floor_graph):
        visited = {floor}
        queue = deque([floor])
        connected = floor in sink_floors
        while queue and not connected:
            node = queue.popleft()
            if node in sink_floors:
                connected = True
                break
            for neighbor in sorted(floor_graph[node]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        if not connected:
            reasons.append(
                f"Floor {floor} is disconnected from all safe sink floors in the inter-floor graph at t=0"
            )

    return reasons


def _find_earliest_blockage(
    building: Building, scheduled_events: list[ScheduledEvent], adj: dict[str, set[str]],
) -> int | None:
    if not scheduled_events:
        return None

    exit_ids = {exit_id for exit_id, exit_obj in _collect_exits(building).items() if not exit_obj.blocked}
    rooms = _collect_rooms(building)
    blocked_rooms = {
        room_id
        for room_id, room in rooms.items()
        if not room.hazard.passable or not room.accessible
    }
    trigger_map: dict[int, list[ScheduledEvent]] = defaultdict(list)
    for event in scheduled_events:
        trigger_map[event.trigger_step].append(event)

    max_step = max(event.trigger_step for event in scheduled_events)
    for step in range(1, max_step + 1):
        for event in trigger_map.get(step, []):
            if event.target_id in rooms and float(event.payload.get("severity", 0.5)) >= 0.3:
                blocked_rooms.add(event.target_id)

        for floor in building.floors:
            floor_reachable = False
            for room in floor.rooms:
                if room.room_id in blocked_rooms:
                    continue
                visited = {room.room_id}
                queue = deque([room.room_id])
                while queue:
                    node = queue.popleft()
                    if node in exit_ids:
                        floor_reachable = True
                        break
                    for neighbor in adj.get(node, set()):
                        if neighbor in blocked_rooms or neighbor in visited:
                            continue
                        visited.add(neighbor)
                        queue.append(neighbor)
                if floor_reachable:
                    break
            if not floor_reachable and floor.rooms:
                return step

    return None


def validate(instance: GeneratedInstance) -> ValidationReport:
    building = instance.building
    events = instance.scheduled_events
    reasons: list[str] = []

    adj = build_adjacency(building)
    reasons.extend(_check_connectivity(building, adj))
    reasons.extend(_check_inter_floor_connectivity(building, adj))
    if instance.config.layout_profile is not None:
        reasons.extend(_check_stair_free_routes(building))

    oracle_rate = run_oracle(building, events)
    if oracle_rate < 0.60:
        reasons.append(f"Oracle save rate {oracle_rate:.2%} is below 60% threshold")

    earliest_blockage_round = _find_earliest_blockage(building, events, adj)
    threshold = instance.config.min_playable_blockage_round
    if earliest_blockage_round is not None and earliest_blockage_round <= threshold:
        reasons.append(
            f"Earliest blockage round {earliest_blockage_round} is at or below "
            f"min_playable_blockage_round={threshold} "
            "(instance is impossible before the policy can act)"
        )
    paths = min_path_per_floor(building, adjacency=adj)

    return ValidationReport(
        valid=not reasons,
        oracle_save_rate=oracle_rate,
        min_path_length_per_floor=paths,
        earliest_blockage_round=earliest_blockage_round,
        reasons=reasons,
    )


def mark_seed_invalid(seed: int, tier: Tier, disaster_family: str) -> None:
    log_dir = Path("outputs/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "invalid_seeds.jsonl"
    record = {"seed": seed, "tier": tier, "disaster_family": str(disaster_family)}
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def regenerate_until_valid(
    seed: int,
    tier: Tier,
    disaster_family: str,
    max_attempts: int = PROCGEN_MAX_ATTEMPTS,
    *,
    layout_profile: str | None = None,
    excluded_seeds: Collection[int] = (),
) -> tuple[GeneratedInstance, ValidationReport] | None:
    family = disaster_family if isinstance(disaster_family, str) else disaster_family.value

    layout_args = {} if layout_profile is None else {"layout_profile": layout_profile}
    for attempt in range(max_attempts):
        attempt_seed = seed + attempt
        if attempt_seed in excluded_seeds:
            continue
        instance = generate_instance(attempt_seed, tier, family, **layout_args)
        report = validate(instance)
        if report.valid:
            return instance, report
        logger.info(
            "Attempt %d seed=%d invalid: %s",
            attempt + 1,
            attempt_seed,
            "; ".join(report.reasons),
        )

    mark_seed_invalid(seed, tier, family)
    return None
