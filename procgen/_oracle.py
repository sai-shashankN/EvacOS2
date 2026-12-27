"""Capacity-aware oracle simulator for feasibility validation."""

from __future__ import annotations

from collections import defaultdict, deque

from evacos_ma.models import (
    Building,
    Elevator,
    Exit,
    Occupancy,
    Room,
    ScheduledEvent,
    Stairwell,
)


def build_adjacency(building: Building, *, allow_stairs: bool = True) -> dict[str, set[str]]:
    """Return the initial room graph using only physically usable links."""
    adj, metadata = _build_edge_metadata(building)
    if not allow_stairs:
        return {
            source: {
                target for target in targets
                if any(kind != "stairwell" for kind, _ in metadata[source, target])
            }
            for source, targets in adj.items()
        }
    return adj


def _collect_exits(building: Building) -> dict[str, Exit]:
    exits: dict[str, Exit] = {}
    for floor in building.floors:
        for exit_obj in floor.exits:
            exits.setdefault(exit_obj.exit_id, exit_obj)
    return exits


def _collect_stairwells(building: Building) -> dict[str, Stairwell]:
    stairwells: dict[str, Stairwell] = {}
    for floor in building.floors:
        for stairwell in floor.stairwells:
            stairwells.setdefault(stairwell.stairwell_id, stairwell)
    return stairwells


def _collect_elevators(building: Building) -> dict[str, Elevator]:
    elevators: dict[str, Elevator] = {}
    for floor in building.floors:
        for elevator in floor.elevators:
            elevators.setdefault(elevator.elevator_id, elevator)
    return elevators


def _collect_rooms(building: Building) -> dict[str, Room]:
    return {room.room_id: room for floor in building.floors for room in floor.rooms}


def _room_floor_lookup(building: Building) -> dict[str, int]:
    return {room.room_id: room.floor_id for floor in building.floors for room in floor.rooms}


EdgeMode = tuple[str, str | None]


def _build_edge_metadata(
    building: Building,
) -> tuple[dict[str, set[str]], dict[tuple[str, str], list[EdgeMode]]]:
    adj: dict[str, set[str]] = defaultdict(set)
    metadata: dict[tuple[str, str], list[EdgeMode]] = defaultdict(list)
    open_rooms = {
        room_id: room
        for room_id, room in _collect_rooms(building).items()
        if room.accessible and room.hazard.passable
    }
    graph_edges = {(edge.from_id, edge.to_id, edge.edge_type) for edge in building.graph_edges}

    def add_link(source: str, target: str, kind: str, resource: str | None = None) -> None:
        if source in open_rooms and target in open_rooms and (source, target, kind) in graph_edges:
            adj[source].add(target)
            metadata[source, target].append((kind, resource))

    for floor in building.floors:
        for corridor in floor.corridors:
            if corridor.hazard.passable:
                add_link(corridor.from_node_id, corridor.to_node_id, "corridor")
                add_link(corridor.to_node_id, corridor.from_node_id, "corridor")

    for stairwell in sorted(_collect_stairwells(building).values(), key=lambda item: item.stairwell_id):
        if stairwell.blocked or stairwell.capacity_per_step <= 0:
            continue
        ordered = sorted(stairwell.floor_ids)
        for lo, hi in zip(ordered, ordered[1:]):
            lo_room = open_rooms.get(stairwell.entry_room_ids.get(lo, ""))
            hi_room = open_rooms.get(stairwell.entry_room_ids.get(hi, ""))
            if lo_room is not None and hi_room is not None and lo_room.floor_id == lo and hi_room.floor_id == hi:
                add_link(lo_room.room_id, hi_room.room_id, "stairwell", stairwell.stairwell_id)
                add_link(hi_room.room_id, lo_room.room_id, "stairwell", stairwell.stairwell_id)

    for elevator in sorted(_collect_elevators(building).values(), key=lambda item: item.elevator_id):
        if not elevator.operational or elevator.capacity <= 0:
            continue
        rooms_sorted = sorted(
            (room.floor_id, room.room_id)
            for floor in building.floors
            for room in floor.rooms
            if room.floor_id in elevator.floor_ids and elevator.elevator_id in room.adjacent_node_ids
        )
        for (lo, lo_room), (hi, hi_room) in zip(rooms_sorted, rooms_sorted[1:]):
            if lo != hi:
                add_link(lo_room, hi_room, "elevator", elevator.elevator_id)
                add_link(hi_room, lo_room, "elevator", elevator.elevator_id)

    for exit_obj in _collect_exits(building).values():
        room = open_rooms.get(exit_obj.adjacent_room_id)
        if not exit_obj.blocked and room is not None and room.floor_id == exit_obj.floor_id:
            adj[room.room_id].add(exit_obj.exit_id)
            metadata[room.room_id, exit_obj.exit_id].append(("corridor", None))

    return adj, metadata


def _distances_to_exits(
    building: Building, adjacency: dict[str, set[str]],
) -> dict[str, int]:
    predecessors: dict[str, set[str]] = defaultdict(set)
    for source, destinations in adjacency.items():
        for target in destinations:
            predecessors[target].add(source)
    exit_ids = {exit_id for exit_id, exit_obj in _collect_exits(building).items() if not exit_obj.blocked}
    distances = dict.fromkeys(exit_ids, 0)
    queue = deque(exit_ids)
    while queue:
        node = queue.popleft()
        for neighbor in predecessors[node]:
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return distances


def shortest_path_to_exit(building: Building, start_room_id: str) -> int | None:
    return _distances_to_exits(building, build_adjacency(building)).get(start_room_id)


def min_path_per_floor(
    building: Building, *, adjacency: dict[str, set[str]] | None = None,
) -> dict[int, int]:
    distances = _distances_to_exits(building, build_adjacency(building) if adjacency is None else adjacency)
    return {
        floor.floor_id: min(
            (distances[room.room_id] for room in floor.rooms if room.room_id in distances), default=-1,
        )
        for floor in building.floors
    }


def _cohort_count(occupancy: Occupancy, cohort: str) -> int:
    return int(getattr(occupancy, cohort))


def _add_to_occupancy(occupancy: Occupancy, cohort: str, count: int) -> None:
    setattr(occupancy, cohort, _cohort_count(occupancy, cohort) + count)


def _subtract_from_occupancy(occupancy: Occupancy, cohort: str, count: int) -> None:
    setattr(occupancy, cohort, max(0, _cohort_count(occupancy, cohort) - count))


def _bfs_next_hop(
    adj: dict[str, set[str]],
    edge_meta: dict[tuple[str, str], list[EdgeMode]],
    start: str,
    targets: set[str],
    blocked_rooms: set[str],
    cohort: str,
    blocked_resources: set[str],
) -> tuple[str, str, str | None] | None:
    if start in targets:
        return start, "corridor", None
    queue: deque[tuple[str, tuple[str, str, str | None] | None]] = deque([(start, None)])
    visited = {start}
    while queue:
        node, first_edge = queue.popleft()
        for neighbor in sorted(adj.get(node, [])):
            if neighbor in visited:
                continue
            if neighbor in blocked_rooms and neighbor not in targets:
                continue
            mode = next((
                (kind, resource) for kind, resource in edge_meta[node, neighbor]
                if resource not in blocked_resources and (cohort != "mobility_impaired" or kind != "stairwell")
            ), None)
            if mode is None:
                continue
            path_kind, resource_id = mode
            next_first = first_edge or (neighbor, path_kind, resource_id)
            if neighbor in targets:
                return next_first
            visited.add(neighbor)
            queue.append((neighbor, next_first))
    return None


def run_oracle(building: Building, scheduled_events: list[ScheduledEvent]) -> float:
    rooms = _collect_rooms(building)
    exits = _collect_exits(building)
    stairwells = _collect_stairwells(building)
    elevators = _collect_elevators(building)
    room_floors = _room_floor_lookup(building)
    adj, edge_meta = _build_edge_metadata(building)
    exit_ids = {exit_id for exit_id, exit_obj in exits.items() if not exit_obj.blocked}

    total_pop = sum(room.occupancy.total for room in rooms.values())
    if total_pop == 0:
        return 1.0

    room_occ = {
        room_id: room.occupancy.model_copy(deep=True)
        for room_id, room in rooms.items()
    }
    blocked_rooms = {
        room_id
        for room_id, room in rooms.items()
        if not room.hazard.passable or not room.accessible
    }
    blocked_stairwells = {
        stairwell_id
        for stairwell_id, stairwell in stairwells.items()
        if stairwell.blocked
    }
    down_elevators = {
        elevator_id
        for elevator_id, elevator in elevators.items()
        if not elevator.operational
    }

    trigger_map: dict[int, list[ScheduledEvent]] = defaultdict(list)
    for event in scheduled_events:
        trigger_map[event.trigger_step].append(event)

    max_trigger = max((event.trigger_step for event in scheduled_events), default=0)
    horizon = min(max_trigger + 10, 100)
    cohorts = ("mobile", "injured", "mobility_impaired")
    in_transit: list[dict[str, int | str]] = []
    saved = 0

    for step in range(1, horizon + 1):
        remaining_transit: list[dict[str, int | str]] = []
        for transit in in_transit:
            if int(transit["arrival_step"]) > step:
                remaining_transit.append(transit)
                continue
            target_id = str(transit["target_id"])
            cohort = str(transit["cohort"])
            count = int(transit["count"])
            if target_id in exit_ids:
                saved += count
            else:
                _add_to_occupancy(room_occ[target_id], cohort, count)
        in_transit = remaining_transit

        for event in trigger_map.get(step, []):
            target_id = str(event.target_id)
            severity = float(event.payload.get("severity", 0.5))
            if target_id in rooms and severity >= 0.3:
                blocked_rooms.add(target_id)
            if target_id in stairwells and event.event_type.value == "stairwell_collapse":
                blocked_stairwells.add(target_id)
            if target_id in elevators and event.event_type.value == "power_outage":
                down_elevators.add(target_id)

        stair_budget = {
            stairwell_id: stairwell.capacity_per_step
            for stairwell_id, stairwell in stairwells.items()
            if stairwell_id not in blocked_stairwells
        }
        elev_budget = {
            elevator_id: elevator.capacity
            for elevator_id, elevator in elevators.items()
            if elevator_id not in down_elevators
        }
        exit_budget = {exit_id: 10 for exit_id in exit_ids}
        blocked_resources = blocked_stairwells | down_elevators

        for room_id in sorted(room_occ):
            if room_id in blocked_rooms:
                continue
            for cohort in cohorts:
                count = _cohort_count(room_occ[room_id], cohort)
                if count <= 0:
                    continue

                next_hop = _bfs_next_hop(
                    adj, edge_meta, room_id, exit_ids, blocked_rooms, cohort, blocked_resources,
                )
                if next_hop is None:
                    continue

                target_id, path_kind, resource_id = next_hop
                movable = count
                if path_kind == "stairwell":
                    if resource_id not in stair_budget:
                        continue
                    movable = min(movable, stair_budget[resource_id])
                    stair_budget[resource_id] -= movable
                elif path_kind == "elevator":
                    if resource_id not in elev_budget:
                        continue
                    movable = min(movable, elev_budget[resource_id])
                    elev_budget[resource_id] -= movable

                if target_id in exit_ids:
                    movable = min(movable, exit_budget.get(target_id, 0))
                    exit_budget[target_id] -= movable

                if movable <= 0:
                    continue

                travel_time = 2 if cohort == "injured" else 1
                if path_kind == "elevator" and resource_id is not None:
                    elevator = elevators[resource_id]
                    source_floor = room_floors[room_id]
                    target_floor = room_floors.get(target_id, source_floor)
                    floor_distance = abs(target_floor - source_floor)
                    elevator_time = max(1, floor_distance) * elevator.travel_time_per_floor
                    travel_time = max(travel_time, elevator_time)

                _subtract_from_occupancy(room_occ[room_id], cohort, movable)
                in_transit.append(
                    {
                        "arrival_step": step + travel_time,
                        "target_id": target_id,
                        "cohort": cohort,
                        "count": movable,
                    }
                )

    for transit in in_transit:
        if str(transit["target_id"]) in exit_ids and int(transit["arrival_step"]) <= horizon:
            saved += int(transit["count"])

    return saved / total_pop if total_pop > 0 else 1.0
