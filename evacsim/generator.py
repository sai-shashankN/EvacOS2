"""Seeded procedural buildings and policy-independent acceptance filters."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .ceiling import ceiling
from .hazards import generate_timeline
from .parameters import (
    CORRIDOR_NODES, EDGE_CAPACITY, EXIT_CAPACITY, EXIT_COUNT, LANDING_SPACE, LOOP_PERCENT,
    MIN_CEILING_PERCENT, ROOM_WEIGHT, STAIR_CAPACITY, TIERS,
)
from .world import Building, HazardTimeline, Layout

SPLITS = {"train": range(100_000), "dev": range(100_000, 110_000),
          "test": range(200_000, 210_000)}


@dataclass(frozen=True)
class Generated:
    building: Building
    timeline: HazardTimeline
    rejection_counts: dict[str, int]
    ceiling_saved: int


def _layout_and_people(seed: int, tier: str, rng: np.random.Generator) -> Building:
    def draw(bounds):
        return int(rng.integers(bounds[0], bounds[1] + 1))

    floor_range, stair_range, room_range, people_range, assisted_range, crew_count = TIERS[tier]
    floor_count, stair_count = draw(floor_range), draw(stair_range)
    floors, kinds, spaces, edges, rooms, exits, terrace = [], [], [], [], [], [], []
    stairs = [[] for _ in range(stair_count)]

    def node(floor, kind, space=0):
        result = len(floors)
        floors.append(floor)
        kinds.append(kind)
        spaces.append(space)
        return result

    def edge(a, b):
        edges.append((min(a, b), max(a, b), draw(EDGE_CAPACITY)))

    loop_count = (LOOP_PERCENT * floor_count + 99) // 100
    loop_floors = set(rng.choice(floor_count, size=loop_count, replace=False))
    for floor in range(floor_count):
        corridor = [node(floor, "corridor") for _ in range(draw(CORRIDOR_NODES))]
        for a, b in zip(corridor, corridor[1:]):
            edge(a, b)
        if floor in loop_floors:
            edge(corridor[0], corridor[-1])
        for _ in range(draw(room_range)):
            room = node(floor, "room")
            rooms.append(room)
            edge(room, int(rng.choice(corridor)))
        for stair, anchor in zip(stairs, rng.permutation(corridor).tolist() + corridor):
            landing = node(floor, "landing", draw(LANDING_SPACE))
            stair.append(landing)
            edge(landing, anchor)
        if floor == 0:
            for anchor in rng.choice(corridor, size=draw(EXIT_COUNT), replace=False):
                exit_node = node(floor, "exit")
                edge(int(anchor), exit_node)
                exits.append((exit_node, draw(EXIT_CAPACITY)))
    terrace_count = draw((1, stair_count - 1))
    for stair_id in sorted(rng.choice(stair_count, size=terrace_count, replace=False)):
        terrace.append((stairs[stair_id][-1], draw(EXIT_CAPACITY)))

    capacities = tuple(tuple(draw(STAIR_CAPACITY) for _ in stair[:-1]) for stair in stairs)
    layout = Layout(tuple(floors), tuple(kinds), tuple(sorted(edges)), tuple(map(tuple, stairs)),
                    capacities, tuple(spaces), tuple(exits), tuple(terrace), 8 * floor_count + 12)
    count = draw(people_range)
    assisted_count = round(count * draw(assisted_range) / 100)
    weights = rng.uniform(*ROOM_WEIGHT, size=len(rooms))
    locations = rng.choice(rooms, size=count, p=weights / weights.sum())
    assisted_ids = set(rng.choice(count, size=assisted_count, replace=False))
    people = tuple((int(location), i in assisted_ids) for i, location in enumerate(locations))
    return Building(layout, people, seed, (exits[0][0],) * crew_count)


def generate(seed: int, hazard: str, tier: str, *, skip_ceiling_filter: bool = False) -> Generated:
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    rejections = Counter({"disconnected": 0, "ceiling": 0})
    for attempt in range(1000):
        geometry_seed, hazard_seed = np.random.SeedSequence([seed, attempt]).spawn(2)
        building = _layout_and_people(seed, tier, np.random.default_rng(geometry_seed))
        dist = building.layout.safety_distances[hazard]
        if any(dist[node] == float("inf") for node, _ in building.people):
            rejections["disconnected"] += 1
            continue
        timeline = generate_timeline(building.layout, hazard, hazard_seed)
        upper = ceiling(building, timeline)
        if not skip_ceiling_filter and 100 * upper < MIN_CEILING_PERCENT * len(building.people):
            rejections["ceiling"] += 1
            continue
        return Generated(building, timeline, dict(rejections), upper)
    raise RuntimeError(f"Failed to produce a {hazard}/{tier} building for seed {seed}")
