"""Public hazard parameters and conditional futures."""
from functools import lru_cache
from heapq import heapify, heappop, heappush
from math import inf

import numpy as np

from .parameters import (
    FIRE_SPREAD, FIRE_UP_SPREAD, FLOOD_GAP, FLOOD_START, HALLWAY_BLOCK_PROBABILITY, STAIR_BLOCK_PROBABILITY,
    WET_ROUNDS,
)
from .world import HazardTimeline, Layout, Observation


def _fire_deadlines(layout: Layout, burning: tuple[int, ...], now: int,
                    rng: np.random.Generator) -> tuple[float, ...]:
    # Starting from the present burning set, each unseen transmission has a fresh
    # geometric waiting time. A node first attempts to spread the round after ignition.
    deadlines = [inf] * len(layout.floors)
    pending = [(now, node) for node in burning]
    heapify(pending)
    for node in burning:
        deadlines[node] = now
    while pending:
        time, node = heappop(pending)
        if time != deadlines[node]:
            continue
        neighbors = tuple((x, FIRE_SPREAD) for x in layout.adjacency[node])
        for direction in ("up", "down"):
            move = layout.stair_moves.get((node, direction))
            if move:
                other, _ = move
                probability = FIRE_UP_SPREAD if direction == "up" else FIRE_SPREAD
                neighbors += ((other, probability),)
        for other, probability in neighbors:
            if deadlines[other] <= time + 1:
                continue
            candidate = time + int(rng.geometric(probability))
            if candidate < deadlines[other]:
                deadlines[other] = candidate
                heappush(pending, (candidate, other))
    return tuple(deadlines)


def _flood_condition(deadline: int, now: int) -> str:
    if deadline <= now:
        return "flooded"
    return "wet" if deadline <= now + WET_ROUNDS else "clear"


@lru_cache(maxsize=512)
def _flood_counts(statuses: tuple[str, ...], now: int) -> tuple[dict[int, int], ...]:
    """Count consistent suffixes for each possible deadline on each floor."""
    tables = [{} for _ in statuses]
    for floor in reversed(range(len(statuses))):
        lower = FLOOD_START[0] + floor * FLOOD_GAP[0]
        upper = FLOOD_START[1] + floor * FLOOD_GAP[1]
        for deadline in range(lower, upper + 1):
            if _flood_condition(deadline, now) != statuses[floor]:
                continue
            count = 1
            if floor + 1 < len(statuses):
                count = sum(tables[floor + 1].get(deadline + gap, 0)
                            for gap in range(FLOOD_GAP[0], FLOOD_GAP[1] + 1))
            if count:
                tables[floor][deadline] = count
    return tuple(tables)


def _flood_future(statuses: tuple[str, ...], now: int, rng: np.random.Generator) -> list[int]:
    deadlines = []
    for table in _flood_counts(statuses, now):
        choices = table.items()
        if deadlines:
            last = deadlines[-1]
            choices = [(d, weight) for d, weight in choices if FLOOD_GAP[0] <= d - last <= FLOOD_GAP[1]]
        index = int(rng.integers(sum(weight for _, weight in choices)))
        for deadline, weight in choices:
            if index < weight:
                deadlines.append(deadline)
                break
            index -= weight
    return deadlines


def generate_timeline(layout: Layout, hazard: str, seed: int | np.random.SeedSequence) -> HazardTimeline:
    sequence = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    rng = np.random.default_rng(sequence)
    injury_sequence = np.random.SeedSequence(
        sequence.entropy, spawn_key=(*sequence.spawn_key, 0), pool_size=sequence.pool_size,
    )
    injury_seed = int(injury_sequence.generate_state(1)[0])
    if hazard == "fire":
        rooms = [node for node, kind in enumerate(layout.kinds) if kind == "room"]
        ignition = int(rng.choice(rooms or tuple(range(len(layout.floors)))))
        deadlines = _fire_deadlines(layout, (ignition,), 0, rng)
    elif hazard == "flood":
        floors = [int(rng.integers(FLOOD_START[0], FLOOD_START[1] + 1))]
        for _ in layout.floor_nodes[1:]:
            floors.append(floors[-1] + int(rng.integers(FLOOD_GAP[0], FLOOD_GAP[1] + 1)))
        deadlines = tuple(floors[floor] for floor in layout.floors)
    else:
        raise ValueError(f"Unknown hazard {hazard!r}")
    blocks = tuple(int(wait) - 1 for wait in
                   rng.geometric(STAIR_BLOCK_PROBABILITY, size=len(layout.segments)))
    hallways = tuple(int(wait) - 1 for wait in
                     rng.geometric(HALLWAY_BLOCK_PROBABILITY, size=len(layout.hallways)))
    return HazardTimeline(hazard, deadlines, blocks, hallways, injury_seed)


def sample_future(visible_state: Observation, rng: np.random.Generator) -> HazardTimeline:
    layout, now, hazard = visible_state.layout, visible_state.round, visible_state.hazard
    if visible_state.floor is not None:
        raise ValueError("Sampling a building future requires an overseer observation")
    if hazard == "fire":
        burning = tuple(node for node, status in visible_state.conditions.items() if status == "burning")
        deadlines = _fire_deadlines(layout, burning, now, rng)
    else:
        statuses = tuple(visible_state.conditions[nodes[0]] for nodes in layout.floor_nodes)
        floors = _flood_future(statuses, now, rng)
        deadlines = tuple(floors[floor] for floor in layout.floors)
    def blocks(open_edges, probability, offset=0):
        waits = rng.geometric(probability, size=len(open_edges))
        return tuple(inf if offset + i in visible_state.cleared else now + int(wait) if opened else now
                     for (i, opened), wait in zip(sorted(open_edges.items()), waits))

    stairs = blocks(visible_state.stair_open, STAIR_BLOCK_PROBABILITY)
    hallways = blocks(visible_state.hallway_open, HALLWAY_BLOCK_PROBABILITY, len(layout.segments))
    return HazardTimeline(hazard, deadlines, stairs, hallways, int(rng.integers(2**32)))
