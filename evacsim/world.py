"""Static maps, agent observations, and the round-by-round simulator."""
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from functools import cached_property
from hashlib import sha256
from heapq import heappop, heappush
import json
from math import inf

from .parameters import CLEAR_ROUNDS, FIRE_INJURY, FLOOD_INJURY, JOB_QUEUE_LIMIT, OVERSEER_PERIOD, WET_ROUNDS

HOLD = "hold"
FIRE_INJURY_THRESHOLD = int(FIRE_INJURY * 2**32)
FLOOD_INJURY_THRESHOLD = int(FLOOD_INJURY * 2**32)
Target = int | str


@dataclass(frozen=True)
class Layout:
    floors: tuple[int, ...]
    kinds: tuple[str, ...]
    edges: tuple[tuple[int, int, int], ...]
    stairs: tuple[tuple[int, ...], ...]
    stair_capacities: tuple[tuple[int, ...], ...]
    landing_space: tuple[int, ...]
    exits: tuple[tuple[int, int], ...]
    terrace: tuple[tuple[int, int], ...]
    horizon: int

    @cached_property
    def floor_nodes(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(i for i, f in enumerate(self.floors) if f == floor)
                     for floor in range(max(self.floors) + 1))

    @cached_property
    def adjacency(self) -> tuple[dict[int, int], ...]:
        neighbors = tuple({} for _ in self.floors)
        for a, b, capacity in self.edges:
            neighbors[a][b] = neighbors[b][a] = capacity
        return tuple(dict(sorted(row.items())) for row in neighbors)

    @cached_property
    def segments(self) -> tuple[tuple[int, int, int], ...]:
        return tuple((a, b, capacity)
                     for stair, capacities in zip(self.stairs, self.stair_capacities)
                     for a, b, capacity in zip(stair, stair[1:], capacities))

    @cached_property
    def hallways(self) -> tuple[tuple[int, int, int], ...]:
        return tuple(edge for edge in self.edges
                     if self.kinds[edge[0]] == self.kinds[edge[1]] == "corridor")

    @cached_property
    def blockable(self) -> tuple[tuple[int, int, int], ...]:
        return self.segments + self.hallways

    @cached_property
    def edge_ids(self) -> dict[tuple[int, int], int]:
        return {(min(a, b), max(a, b)): i for i, (a, b, _) in enumerate(self.blockable)}

    @cached_property
    def passages(self) -> tuple[tuple[tuple[int, int, int], ...], ...]:
        rows = [[] for _ in self.floors]
        for a, b, capacity in self.edges + self.segments:
            edge = self.edge_ids.get((min(a, b), max(a, b)), -1)
            rows[a].append((b, capacity, edge))
            rows[b].append((a, capacity, edge))
        return tuple(tuple(sorted(row)) for row in rows)

    @cached_property
    def floor_geometry(self):
        offset = len(self.segments)
        return tuple((frozenset(nodes), frozenset(offset + i for i, (a, _, _) in enumerate(self.hallways)
                                                 if self.floors[a] == floor))
                     for floor, nodes in enumerate(self.floor_nodes))

    @cached_property
    def stair_moves(self) -> dict[tuple[int, str], tuple[int, int]]:
        moves = {}
        for i, (a, b, _) in enumerate(self.segments):
            moves[a, "up"] = (b, i)
            moves[b, "down"] = (a, i)
        return moves

    @cached_property
    def landings(self) -> frozenset[int]:
        return frozenset(node for stair in self.stairs for node in stair)

    def sinks(self, hazard: str) -> tuple[tuple[int, int], ...]:
        return {"fire": self.exits, "flood": self.terrace, "gas": self.exits + self.terrace}[hazard]

    @cached_property
    def safety_distances(self) -> dict[str, tuple[float, ...]]:
        neighbors = [list(row) for row in self.adjacency]
        for a, b, _ in self.segments:
            neighbors[a].append(b)
            neighbors[b].append(a)
        distances = {}
        for hazard in ("fire", "flood", "gas"):
            dist = [inf] * len(self.floors)
            queue = deque()
            for node, _ in self.sinks(hazard):
                queue.append(node)
                dist[node] = 0
            while queue:
                node = queue.popleft()
                for other in neighbors[node]:
                    if dist[other] == inf:
                        dist[other] = dist[node] + 1
                        queue.append(other)
            distances[hazard] = tuple(dist)
        return distances

    @cached_property
    def targets_by_floor(self) -> tuple[frozenset[int], ...]:
        targets = self.landings | {node for node, _ in self.exits + self.terrace}
        return tuple(frozenset(nodes) & targets for nodes in self.floor_nodes)

    @cached_property
    def processing_order(self) -> dict[str, tuple[int, ...]]:
        return {hazard: tuple(sorted(range(len(self.floors)), key=dist.__getitem__))
                for hazard, dist in self.safety_distances.items()}


@dataclass(frozen=True)
class Building:
    layout: Layout
    people: tuple[tuple[int, bool], ...]
    seed: int = 0
    crew_starts: tuple[int, ...] = ()

    @cached_property
    def layout_hash(self) -> str:
        geometry = asdict(self.layout)
        del geometry["horizon"]
        return sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, data: str) -> "Building":
        def freeze(value):
            return tuple(map(freeze, value)) if isinstance(value, list) else value

        raw = json.loads(data)
        layout = Layout(**{key: freeze(value) for key, value in raw["layout"].items()})
        return cls(layout, freeze(raw["people"]), raw["seed"], freeze(raw.get("crew_starts", [])))


@dataclass(frozen=True)
class HazardTimeline:
    hazard: str
    deadlines: tuple[float, ...]
    block_rounds: tuple[float, ...]
    hallway_rounds: tuple[float, ...] = ()
    injury_seed: int = 0
    drift: str = ""  # gas only: "heavy" sinks, "light" rises. Never shown to any agent.

    def blockages(self, layout: Layout) -> tuple[float, ...]:
        return self.block_rounds + (self.hallway_rounds or (inf,) * len(layout.hallways))


@dataclass(frozen=True, order=True, slots=True)
class Person:
    arrival: int
    id: int
    assisted: bool
    injured: bool = False

    @property
    def casualty(self) -> bool:
        return self.assisted or self.injured


@dataclass(frozen=True, slots=True)
class Directive:
    use: tuple[int, ...] = ()
    avoid: tuple[int, ...] = ()
    weights: tuple[tuple[int, float], ...] = ()
    start: int = 0


@dataclass(frozen=True, slots=True)
class Job:
    kind: str
    target: int


@dataclass(frozen=True, slots=True)
class Crew:
    node: int
    cargo: Person | None = None
    jobs: tuple[Job, ...] = ()
    delivery_impossible: bool = False


@dataclass(frozen=True)
class Observation:
    layout: Layout
    hazard: str
    round: int
    people: dict[int, tuple[Person, ...]]
    conditions: dict[int, str]
    stair_open: dict[int, bool]
    directives: dict[int, Directive]
    floor: int | None = None
    priorities: dict[int, str] = field(default_factory=dict)
    history: tuple[tuple[int, tuple[tuple[int, Directive], ...]], ...] = ()

    hallway_open: dict[int, bool] = field(default_factory=dict)
    cleared: frozenset[int] = frozenset()
    crews: dict[int, Crew] = field(default_factory=dict)
    repairs: dict[int, int] = field(default_factory=dict)
    orders: dict[int, Target] = field(default_factory=dict)
    gas_seen: dict[int, int] = field(default_factory=dict)  # visible gassed places and their first round

    @property
    def blocked(self) -> frozenset[int]:
        offset = len(self.layout.segments)
        return frozenset([i for i, opened in self.stair_open.items() if not opened]
                         + [offset + i for i, opened in self.hallway_open.items() if not opened])


def floor_routes(layout: Layout, target: int, closed, blocked) -> dict[int, int]:
    if target in closed:
        return {}
    distance = {target: 0}
    queue = deque([target])
    segment_count = len(layout.segments)
    while queue:
        node = queue.popleft()
        steps = distance[node] + 1
        for other, _, edge in layout.passages[node]:
            if 0 <= edge < segment_count or edge in blocked or other in distance:
                continue
            distance[other] = steps
            if other not in closed:
                queue.append(other)
    return distance


def cached_floor_routes(layout, target, closed, blocked, cache):
    floor = layout.floors[target]
    floor_nodes, hallways = layout.floor_geometry[floor]
    key = (target, closed & floor_nodes, blocked & hallways)
    if key not in cache:
        if len(cache) >= 8192:
            cache.clear()
        cache[key] = floor_routes(layout, *key)
    return cache[key]


def crew_distances(layout, goals, closed, blocked, *, carrying=False):
    """Distances to open goals, including departures from a closed source."""
    distance = {node: 0 for node in goals if node not in closed and (
        not carrying or node not in layout.landings or layout.landing_space[node] >= 3)}
    queue = deque(distance)
    segments = len(layout.segments)
    while queue:
        node = queue.popleft()
        steps = distance[node] + 1
        for other, capacity, edge in layout.passages[node]:
            if edge in blocked or other in distance:
                continue
            if carrying and (capacity < (3 if 0 <= edge < segments else 2)
                             or other in layout.landings and layout.landing_space[other] < 3):
                continue
            distance[other] = steps
            if other not in closed:
                queue.append(other)
    return distance


def cached_crew_distances(layout, goals, closed, blocked, cache, *, carrying=False):
    key = (frozenset(goals), closed, blocked, carrying)
    if key not in cache:
        if len(cache) >= 8192:
            cache.clear()
        cache[key] = crew_distances(layout, goals, closed, blocked, carrying=carrying)
    return cache[key]


def injury_roll(seed: int, person: int, round_: int) -> int:
    """Uniform 32-bit draw keyed by the episode, person and round."""
    value = (seed + (person + 1) * 0x9e3779b9 + (round_ + 1) * 0x85ebca6b) & 0xffffffff
    value = ((value ^ (value >> 16)) * 0x7feb352d) & 0xffffffff
    value = ((value ^ (value >> 15)) * 0x846ca68b) & 0xffffffff
    return value ^ (value >> 16)


def shortest_hops(layout: Layout, target: int, closed: set[int]) -> dict[int, int]:
    """Return the first hop toward target, including legal departures on grace rounds."""
    hops = {}
    if target in closed:
        return hops
    hops[target] = target
    queue = deque([target])
    while queue:
        node = queue.popleft()
        for other in layout.adjacency[node]:
            if other not in hops:
                hops[other] = node
                if other not in closed:
                    queue.append(other)
    return hops


class Simulator:
    def __init__(self, building: Building, timeline: HazardTimeline):
        self.layout = building.layout
        self.timeline = timeline
        self.round = 0
        self.queues = [[] for _ in self.layout.floors]
        for person_id, (node, assisted) in enumerate(building.people):
            self.queues[node].append(Person(0, person_id, assisted))
        self.crews = {i: Crew(node) for i, node in enumerate(building.crew_starts)}
        self.repairs = {}
        self.reopened = {}
        self.crews_lost = self.impossible_jobs = 0
        self.assisted_saved = self.injured_saved = 0
        self.total = len(building.people)
        self.saved = self.lost = 0
        self.illegal = Counter()
        self.orders = {}
        self.directives = {}
        self.priorities = {}
        self.history = []
        self._last_overseer = -1
        self._sinks = dict(self.layout.sinks(self.timeline.hazard))
        self._block_rounds = timeline.blockages(self.layout)
        self._routes_cache = {}

    def clone(self) -> "Simulator":
        cloned = object.__new__(Simulator)
        cloned.__dict__ = self.__dict__.copy()
        cloned.queues = [queue.copy() for queue in self.queues]
        for name in ("illegal", "orders", "directives", "priorities", "history", "crews", "repairs", "reopened"):
            setattr(cloned, name, getattr(self, name).copy())
        return cloned

    @classmethod
    def from_observation(cls, observation: Observation, timeline: HazardTimeline) -> "Simulator":
        sim = cls(Building(observation.layout, ()), timeline)
        sim.round = observation.round
        sim.queues = [list(observation.people.get(node, ())) for node in range(len(sim.queues))]
        sim.crews = observation.crews.copy()
        sim.repairs = observation.repairs.copy()
        sim.reopened = dict.fromkeys(observation.cleared, observation.round)
        sim.orders = observation.orders.copy()
        sim.total = sum(map(len, sim.queues)) + sum(crew.cargo is not None for crew in sim.crews.values())
        sim.directives = observation.directives.copy()
        sim.priorities = observation.priorities.copy()
        sim.history = list(observation.history)
        return sim

    @property
    def done(self) -> bool:
        return self.round >= self.layout.horizon or self.saved + self.lost == self.total

    def _condition(self, node: int) -> str:
        deadline = self.timeline.deadlines[node]
        if deadline <= self.round:
            return {"fire": "burning", "flood": "flooded", "gas": "gas"}[self.timeline.hazard]
        if self.timeline.hazard == "flood" and deadline - self.round <= WET_ROUNDS:
            return "wet"
        return "clear"

    def _open(self, edge: int) -> bool:
        return self.round < self._block_rounds[edge] or self.reopened.get(edge, inf) <= self.round

    def _observe(self, floor: int | None) -> Observation:
        layout = self.layout
        nodes = layout.floor_nodes[floor] if floor is not None else range(len(self.queues))
        stairs = {i: self._open(i) for i, (a, b, _) in enumerate(layout.segments)
                  if floor is None or floor in (layout.floors[a], layout.floors[b])}
        offset = len(layout.segments)
        halls = {i: self._open(offset + i) for i, (a, _, _) in enumerate(layout.hallways)
                 if floor is None or floor == layout.floors[a]}
        visible_edges = stairs.keys() | {offset + i for i in halls}
        if floor is None:
            crews = self.crews.copy()
        else:
            crews = {
                i: Crew(crew.node, crew.cargo, tuple(job for job in crew.jobs if (
                    job.kind == "clear" and job.target in visible_edges
                    or job.kind == "carry" and layout.floors[job.target] == floor
                )))
                for i, crew in self.crews.items() if layout.floors[crew.node] == floor
            }
        directives = self.directives.copy() if floor is None else {
            floor: self.directives[floor]} if floor in self.directives else {}
        return Observation(
            layout, self.timeline.hazard, self.round,
            {node: tuple(self.queues[node]) for node in nodes if self.queues[node]},
            {node: self._condition(node) for node in nodes}, stairs, directives, floor,
            self.priorities.copy() if floor is None else {},
            tuple(self.history) if floor is None else (),
            halls, frozenset(i for i in visible_edges if self.reopened.get(i, inf) <= self.round),
            crews, {i: self.repairs[i] for i in self.repairs.keys() & visible_edges},
            {node: self.orders[node] for node in nodes if node in self.orders},
            {node: int(self.timeline.deadlines[node]) for node in nodes
             if self.timeline.deadlines[node] <= self.round} if self.timeline.hazard == "gas" else {},
        )

    def floor_observation(self, floor: int) -> Observation:
        return self._observe(floor)

    def overseer_observation(self) -> Observation:
        return self._observe(None)

    def assign_jobs(self, jobs: dict) -> None:
        for crew_id, queue in jobs.items():
            if crew_id not in self.crews or not isinstance(queue, (tuple, list)) or len(queue) > JOB_QUEUE_LIMIT:
                self.illegal["jobs"] += 1
                continue
            if any(not isinstance(job, Job) or type(job.target) is not int or not (
                job.kind == "carry" and 0 <= job.target < len(self.queues)
                or job.kind == "clear" and 0 <= job.target < len(self._block_rounds)
            ) for job in queue):
                self.illegal["jobs"] += 1
                continue
            crew = self.crews[crew_id]
            if crew.cargo is None:
                self.crews[crew_id] = Crew(crew.node, jobs=tuple(queue))

    def apply_overseer(self, action: dict | None) -> None:
        if action is None:
            return
        if self.round % OVERSEER_PERIOD or self._last_overseer == self.round:
            self.illegal["overseer_round"] += 1
            return
        self._last_overseer = self.round
        if not isinstance(action, dict):
            self.illegal["overseer_action"] += 1
            return
        updates = {}
        for kind, entries in action.items():
            if kind not in ("directives", "priority", "jobs") or not isinstance(entries, dict):
                self.illegal["overseer_entry"] += 1
                continue
            if kind == "jobs":
                self.assign_jobs(entries)
                continue
            for node, entry in entries.items():
                if kind == "priority":
                    if (type(node) is int and node in self.layout.landings
                            and type(entry) is str and entry in ("floor", "through")):
                        self.priorities[node] = entry
                    else:
                        self.illegal["priority"] += 1
                    continue
                if type(node) is not int or not 0 <= node < len(self.layout.floor_nodes):
                    self.illegal["directive_floor"] += 1
                    continue
                if isinstance(entry, dict) and set(entry) <= {"use", "avoid", "weights", "start"}:
                    entry = Directive(entry.get("use", ()), entry.get("avoid", ()),
                                      entry.get("weights", ()), entry.get("start", 0))
                allowed = self.layout.targets_by_floor[node]
                if not isinstance(entry, Directive) or any(
                    not isinstance(values, (list, tuple)) or any(
                        type(target) is not int or target not in allowed for target in values
                    ) for values in (entry.use, entry.avoid)
                ):
                    self.illegal["directive"] += 1
                    continue
                weights = entry.weights.items() if isinstance(entry.weights, dict) else entry.weights
                if (not isinstance(entry.weights, (dict, list, tuple))
                    or any(not isinstance(weight, (tuple, list)) or len(weight) != 2
                           or type(weight[0]) is not int or weight[0] not in allowed
                           or type(weight[1]) not in (int, float) or not 0 < weight[1] < inf
                           for weight in weights)
                    or type(entry.start) is not int or entry.start < 0):
                    self.illegal["directive"] += 1
                    continue
                updates[node] = Directive(tuple(entry.use), tuple(entry.avoid),
                                          tuple((target, weight) for target, weight in weights), entry.start)
        self.directives.update(updates)
        self.history.append((self.round, tuple(sorted(updates.items()))))

    def _update_orders(self, floor_actions: dict) -> None:
        if not isinstance(floor_actions, dict):
            self.illegal["floor_actions"] += 1
            return
        for floor, action in floor_actions.items():
            if type(floor) is not int or not 0 <= floor < len(self.layout.floor_nodes):
                self.illegal["floor"] += 1
                continue
            if not isinstance(action, dict):
                self.illegal["floor_action"] += 1
                continue
            for node, target in action.items():
                if type(node) is not int or not 0 <= node < len(self.queues) or self.layout.floors[node] != floor:
                    self.illegal["floor_node"] += 1
                elif not self.queues[node]:
                    self.illegal["empty_node"] += 1
                elif (type(target) is str and (target == HOLD or
                      (node in self.layout.landings and target in ("up", "down")))) or (
                      type(target) is int and target in self.layout.targets_by_floor[floor] and
                      (node != target or node in self._sinks or node not in self.layout.landings)):
                    self.orders[node] = target
                else:
                    self.illegal["floor_target"] += 1

    def round_conditions(self):
        closed = frozenset(node for node, deadline in enumerate(self.timeline.deadlines)
                           if self.round >= deadline)
        blocked = frozenset(i for i in range(len(self._block_rounds)) if not self._open(i))
        return closed, blocked

    def step(self, floor_actions: dict, overseer_action: dict | None = None, *, conditions=None) -> None:
        if self.done:
            return
        self.apply_overseer(overseer_action)
        self._update_orders(floor_actions)
        closed, blocked = self.round_conditions() if conditions is None else conditions
        space = {node: self.layout.landing_space[node] - len(self.queues[node])
                 for node in self.layout.landings}
        for crew in self.crews.values():
            if crew.node in space:
                space[crew.node] -= 3 if crew.cargo else 1
        used = {}
        self._move_crews(closed, blocked, space, used)
        self._move(closed, blocked, space, used)
        self._injuries(closed)
        for node in closed:
            self.lost += len(self.queues[node])
            self.queues[node].clear()
        for crew_id, crew in list(self.crews.items()):
            if crew.node in closed:
                self.crews_lost += 1
                self.lost += crew.cargo is not None
                self.impossible_jobs += len(crew.jobs) + (crew.cargo is not None and not crew.delivery_impossible)
                del self.crews[crew_id]
        self.round += 1
        assert (self.saved + self.lost + sum(map(len, self.queues))
                + sum(crew.cargo is not None for crew in self.crews.values()) == self.total)

    def _injuries(self, closed) -> None:
        if self.timeline.hazard != "flood":
            exposed = closed | {other for node in closed for other in self.layout.adjacency[node]}
            threshold = FIRE_INJURY_THRESHOLD
        else:
            exposed = (node for node, deadline in enumerate(self.timeline.deadlines)
                       if self.round < deadline <= self.round + WET_ROUNDS)
            threshold = FLOOD_INJURY_THRESHOLD
        for node in exposed:
            if node in closed:
                continue
            queue = self.queues[node]
            for i, person in enumerate(queue):
                if not person.casualty and injury_roll(self.timeline.injury_seed, person.id, self.round) < threshold:
                    queue[i] = Person(person.arrival, person.id, False, True)

    def cached_floor_routes(self, target, closed, blocked) -> dict[int, int]:
        return cached_floor_routes(self.layout, target, closed, blocked, self._routes_cache)

    def _save_cargo(self, person: Person) -> None:
        self.saved += 1
        self.assisted_saved += person.assisted
        self.injured_saved += person.injured

    def _move_crews(self, closed, blocked, space, used) -> None:
        if not self.crews:
            return
        layout = self.layout
        for crew_id, crew in self.crews.items():
            node, cargo, jobs = crew.node, crew.cargo, crew.jobs
            delivery_impossible = crew.delivery_impossible
            active = None
            while not cargo and jobs:
                job, jobs = jobs[0], jobs[1:]
                if job.kind == "clear":
                    if job.target in self.reopened:
                        if self.reopened[job.target] > self.round:
                            break  # Other crews working on it this round finish together.
                        continue
                    if job.target not in blocked:
                        self.impossible_jobs += 1
                        continue
                    goals = layout.blockable[job.target][:2]
                else:
                    if not any(p.casualty for p in self.queues[job.target]):
                        self.impossible_jobs += 1
                        continue
                    goals = (job.target,)
                distance = cached_crew_distances(layout, goals, closed, blocked, self._routes_cache)
                if node in distance:
                    active = job
                    jobs = (job,) + jobs
                    break
                self.impossible_jobs += 1
            if cargo:
                if node in self._sinks:
                    key = (node, None)
                    if self._sinks[node] - used.get(key, 0) >= 3:
                        used[key] = used.get(key, 0) + 3
                        self._save_cargo(cargo)
                        cargo = None
                        delivery_impossible = False
                        if node in space:
                            space[node] += 2
                    self.crews[crew_id] = Crew(node, cargo, jobs, delivery_impossible)
                    continue
                goals = tuple(node for node, cap in self._sinks.items() if cap >= 3)
                distance = cached_crew_distances(layout, goals, closed, blocked, self._routes_cache, carrying=True)
                if (node not in distance and not delivery_impossible
                        and node not in cached_crew_distances(layout, goals, closed, frozenset(), self._routes_cache, carrying=True)):
                    self.impossible_jobs += 1
                    delivery_impossible = True
            elif active is None:
                self.crews[crew_id] = Crew(node, jobs=jobs)
                continue
            elif node in goals and node not in closed:
                if job.kind == "clear":
                    progress = self.repairs.get(job.target, 0) + 1
                    if progress == CLEAR_ROUNDS:
                        self.reopened[job.target] = self.round + 1
                        self.repairs.pop(job.target, None)
                        jobs = jobs[1:]
                    else:
                        self.repairs[job.target] = progress
                elif (node not in space or space[node] >= 1):
                    # The waiting casualty already occupies one of the three carrying units.
                    queue = self.queues[node]
                    index = next(i for i, person in enumerate(queue) if person.casualty)
                    cargo = queue.pop(index)
                    if node in space:
                        space[node] -= 1
                    jobs = jobs[1:]
                self.crews[crew_id] = Crew(node, cargo, jobs, delivery_impossible)
                continue

            units = 3 if cargo else 1
            for other, capacity, edge in layout.passages[node]:
                if other in closed or edge in blocked or distance.get(other, inf) >= distance.get(node, inf):
                    continue
                stair = 0 <= edge < len(layout.segments)
                if cargo and stair and self.round % 2:
                    continue
                cost = units if stair else 2 if cargo else 1
                key = (min(node, other), max(node, other))
                if capacity - used.get(key, 0) < cost or space.get(other, units) < units:
                    continue
                used[key] = used.get(key, 0) + cost
                if node in space:
                    space[node] += units
                if other in space:
                    space[other] -= units
                node = other
                break
            self.crews[crew_id] = Crew(node, cargo, jobs, delivery_impossible)

    def _move(self, closed, blocked, space, used) -> None:
        layout = self.layout
        hazard = self.timeline.hazard
        # Each occupied node has a single outgoing queue, with a fixed destination for this round.
        moves = {}
        rank = {}
        segment_users = {}
        landing_users = {}
        for node in layout.processing_order[hazard]:
            target = self.orders.get(node, HOLD)
            if not self.queues[node] or target == HOLD or all(p.casualty for p in self.queues[node]):
                continue
            segment = None
            if isinstance(target, str):
                hop = layout.stair_moves.get((node, target))
                if hop is None:
                    continue
                other, segment = hop
                if other in closed or segment in blocked:
                    continue
                capacity = layout.segments[segment][2]
                # In gas both directions can be right, so they take turns on a shared stair.
                first = "down" if hazard == "fire" or hazard == "gas" and self.round % 2 else "up"
                safe_direction = target == first
                segment_users.setdefault(segment, {})[safe_direction] = node
            elif target == node and target in self._sinks:
                other, capacity = None, self._sinks[target]
            else:
                distance = self.cached_floor_routes(target, closed, blocked)
                if node == target or node not in distance:
                    continue
                for neighbor, capacity in layout.adjacency[node].items():
                    edge = layout.edge_ids.get((min(node, neighbor), max(node, neighbor)), -1)
                    if (neighbor not in closed and edge not in blocked
                            and distance.get(neighbor) == distance[node] - 1):
                        other = neighbor
                        break
                else:
                    continue
            if other in layout.landings:
                landing_users.setdefault(other, []).append(node)
            rank[node] = len(rank)
            moves[node] = (other, segment, capacity)
        if not moves:
            return

        dependencies = {node: set() for node in moves}
        successors = {node: [] for node in moves}
        for users in segment_users.values():
            if len(users) == 2:
                dependencies[users[False]].add(users[True])
        for landing, sources in landing_users.items():
            through_first = self.priorities.get(landing, "through") == "through"
            first = [node for node in sources if (moves[node][1] is not None) == through_first]
            for node in sources:
                if (moves[node][1] is not None) != through_first:
                    dependencies[node].update(first)
        ready = []
        for node, before in dependencies.items():
            for predecessor in before:
                successors[predecessor].append(node)
            if not before:
                heappush(ready, (rank[node], node))

        arrivals = {}
        while ready:
            _, node = heappop(ready)
            other, _, capacity = moves[node]
            key = (node, None) if other is None else (min(node, other), max(node, other))
            capacity -= used.get(key, 0)
            remaining = []
            queue = self.queues[node]
            moved = 0
            for i, person in enumerate(queue):
                if person.casualty:
                    remaining.append(person)
                    continue
                if capacity <= 0 or (other in space and space[other] <= 0):
                    remaining.extend(queue[i:])
                    break
                capacity -= 1
                moved += 1
                if other is None:
                    self.saved += 1
                else:
                    arrivals.setdefault(other, []).append(Person(self.round + 1, person.id, False))
                if other in space:
                    space[other] -= 1
            used[key] = used.get(key, 0) + moved
            if node in space:
                space[node] += moved
            self.queues[node] = remaining
            for successor in successors[node]:
                dependencies[successor].remove(node)
                if not dependencies[successor]:
                    heappush(ready, (rank[successor], successor))
        for node, people in arrivals.items():
            self.queues[node].extend(sorted(people))

    def result(self) -> dict:
        return dict(saved=self.saved, lost=self.lost, remaining=self.total - self.saved - self.lost,
                    total=self.total, illegal=dict(self.illegal), rounds=self.round,
                    assisted_saved=self.assisted_saved, injured_saved=self.injured_saved,
                    crews_lost=self.crews_lost, impossible_jobs=self.impossible_jobs)
