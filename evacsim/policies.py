"""Floor balancing, rescue dispatch, and full-episode overseer search."""
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from math import inf

import numpy as np

from .hazards import sample_future
from .parameters import CLEAR_ROUNDS, JOB_QUEUE_LIMIT, OVERSEER_PERIOD, SEARCH_CANDIDATES, SEARCH_FUTURES
from .world import (
    Directive, HOLD, Job, Layout, Observation, Simulator, cached_crew_distances, cached_floor_routes,
)

RULES = ("rule_nearest", "rule_urgent", "rule_clear", "rule_value")
SIMPLE = ("local", "broadcast") + RULES
SEARCH = ("fair", "fair_crews_only", "clairvoyant")
OVERSEERS = ("no_crews",) + SIMPLE + SEARCH
LETHAL = {"burning", "flooded", "gas"}


@dataclass(frozen=True)
class SearchBudget:
    candidates: int = SEARCH_CANDIDATES
    futures: int = SEARCH_FUTURES
    rounds: int | None = None

    def __post_init__(self):
        if self.candidates < len(SIMPLE) or self.futures < 1 or (self.rounds is not None and self.rounds < 1):
            raise ValueError("Search needs at least six candidates, one future and a positive legacy round limit")


def wait(observation: Observation) -> dict:
    return dict.fromkeys(observation.people, HOLD)


def random_legal(observation: Observation, rng: np.random.Generator) -> dict:
    layout, floor = observation.layout, observation.floor
    action = {}
    for node in observation.people:
        choices = [HOLD]
        choices.extend(sorted(layout.targets_by_floor[floor] - {node}))
        if node in dict(layout.sinks(observation.hazard)):
            choices.append(node)
        for direction in ("up", "down"):
            if (node, direction) in layout.stair_moves:
                choices.append(direction)
        action[node] = choices[int(rng.integers(len(choices)))]
    return action


@lru_cache(maxsize=256)
def _stair_options(layout: Layout, hazard: str, floor: int) -> tuple[tuple[int, int, int], ...]:
    if hazard == "gas":
        # Both ways can be right. Used by rescue crews, not by the one-direction balance rule.
        return tuple(dict.fromkeys(_stair_options(layout, "fire", floor) + _stair_options(layout, "flood", floor)))
    sinks = dict(layout.sinks(hazard))
    if (hazard == "fire" and floor == 0
            or hazard == "flood" and floor == len(layout.floor_nodes) - 1):
        return tuple((node, cap, -1) for node, cap in sinks.items())
    options = []
    direction = "down" if hazard == "fire" else "up"
    for stair, capacities in zip(layout.stairs, layout.stair_capacities):
        if hazard == "fire":
            route = capacities[:floor]
        elif stair[-1] in sinks:
            route = capacities[floor:] + (sinks[stair[-1]],)
        else:
            continue
        if route:
            target = stair[floor]
            options.append((target, min(route), layout.stair_moves[target, direction][1]))
    return tuple(options)


def _balance(floor, now, hazard, layout, people, closed, blocked, directive, cache):
    if hazard == "gas":
        raise ValueError("balance knows one safe direction; use the rules in evacsim.gas")
    direction = "down" if hazard == "fire" else "up"
    weights = dict(directive.weights)
    options = [(target, capacity * weights.get(target, 1),
                cached_floor_routes(layout, target, closed, blocked, cache))
               for target, capacity, edge in _stair_options(layout, hazard, floor)
               if edge not in blocked and target not in directive.avoid]
    loads = dict.fromkeys((target for target, _, _ in options), 0)
    sinks = dict(layout.sinks(hazard))
    counts = {node: sum(not person.casualty for person in queue) for node, queue in people.items()}
    counts = {node: count for node, count in counts.items() if count}
    if not options:
        return {node: node if node in sinks else HOLD for node in counts}
    actions = {}
    for node in sorted(counts, key=lambda node: (min(dist.get(node, inf) for _, _, dist in options), node)):
        count = counts[node]
        if node in sinks:
            actions[node] = node
            if node in loads:
                loads[node] += count
            continue
        if now < directive.start and node not in layout.landings:
            actions[node] = HOLD
            continue
        cost, target = min(((dist[node] + (loads[target] + count) / capacity, target)
                            for target, capacity, dist in options if node in dist), default=(inf, HOLD))
        if cost == inf:
            actions[node] = HOLD
        else:
            loads[target] += count
            actions[node] = direction if target == node else target
    return actions


DEFAULT_DIRECTIVE = Directive()


def balance(observation: Observation, cache: dict | None = None) -> dict:
    """Use local distances and projected queue time, applying weights and start advice."""
    closed = frozenset(node for node, status in observation.conditions.items() if status in LETHAL)
    return _balance(observation.floor, observation.round, observation.hazard, observation.layout,
                    observation.people, closed, observation.blocked,
                    observation.directives.get(observation.floor, DEFAULT_DIRECTIVE),
                    {} if cache is None else cache)


def _floor_actions(sim, policy, rng, closed, blocked):
    result = {}
    for floor, nodes in enumerate(sim.layout.floor_nodes):
        people = {node: sim.queues[node] for node in nodes if sim.queues[node]}
        if not people:
            continue
        if policy == "balance":
            # The shared fast path receives the same floor-local fields as balance(observation).
            local, _ = sim.layout.floor_geometry[floor]
            result[floor] = _balance(floor, sim.round, sim.timeline.hazard, sim.layout, people,
                                     closed & local, blocked, sim.directives.get(floor, DEFAULT_DIRECTIVE),
                                     sim._routes_cache)
        else:
            observation = sim.floor_observation(floor)
            if policy == "wait":
                result[floor] = wait(observation)
            elif policy == "random":
                result[floor] = random_legal(observation, rng)
            else:
                raise ValueError(f"Unknown floor policy {policy!r}")
    return result


class RescueBoard:
    """Job estimates shared by dispatch rules on one visible map."""

    def __init__(self, observation: Observation, cache: dict):
        self.observation = observation
        self.cache = cache
        self.layout = observation.layout
        self.blocked = observation.blocked
        self.closed = frozenset(n for n, c in observation.conditions.items() if c in LETHAL)
        self.casualties = {node: sum(p.casualty for p in queue)
                           for node, queue in observation.people.items()}
        self.casualties = {node: count for node, count in self.casualties.items() if count}
        self.waiting = sum(self.casualties.values())
        self.sinks = tuple(node for node, _ in self.layout.sinks(observation.hazard))
        self.carry_sinks = frozenset(node for node, cap in self.layout.sinks(observation.hazard) if cap >= 3)
        self.delivery = self.distances(self.carry_sinks, self.closed, self.blocked, carrying=True)
        self.jobs = (tuple(Job("carry", node) for node in self.casualties)
                     + tuple(Job("clear", edge) for edge in sorted(self.blocked)))
        self.routes = {}
        self.clearance = {}
        self.safety = None
        self.danger = None
        self.carry_times = {}

    def distances(self, goals, closed, blocked, *, carrying=False):
        return cached_crew_distances(self.layout, goals, closed, blocked, self.cache, carrying=carrying)

    def route(self, job):
        if job not in self.routes:
            goals = ((job.target,) if job.kind == "carry"
                     else self.layout.blockable[job.target][:JOB_QUEUE_LIMIT - 1])
            self.routes[job] = self.distances(goals, self.closed, self.blocked)
        return self.routes[job]

    def clear_value(self, edge):
        if edge not in self.clearance:
            if self.safety is None:
                self.safety = self.distances(self.sinks, self.closed, self.blocked)
            opened = self.distances(self.sinks, self.closed, self.blocked - {edge})
            stuck = 0
            value = 0.0
            for node, queue in self.observation.people.items():
                before, after = self.safety.get(node, inf), opened.get(node, inf)
                if after < before:
                    stuck += len(queue)
                    value += len(queue) * min(1, (before - after) / 10)
            self.clearance[edge] = stuck, value
        return self.clearance[edge]

    def urgency(self, node):
        if self.danger is None:
            threats = tuple(n for n, c in self.observation.conditions.items() if c != "clear")
            # Distance to hazard is measured from the hazardous side, ignoring its lethality.
            self.danger = self.distances(threats, frozenset(), self.blocked)
        return self.danger.get(node, inf)

    def carry_time(self, node, parity):
        key = node, parity
        if key not in self.carry_times:
            now, current = parity, node
            segment_count = len(self.layout.segments)
            while current not in self.carry_sinks:
                for other, capacity, edge in self.layout.passages[current]:
                    stair = 0 <= edge < segment_count
                    if (other not in self.closed and edge not in self.blocked
                            and self.delivery.get(other, inf) < self.delivery[current]
                            and capacity >= (3 if stair else 2) and not (stair and now % 2)):
                        current = other
                        break
                now += 1
            self.carry_times[key] = now - parity + 1, current
        return self.carry_times[key]

    def assess(self, policy, job, origin, now):
        dist = self.route(job)
        travel = dist.get(origin, inf)
        if travel == inf:
            return None
        if job.kind == "carry":
            if job.target not in self.delivery or job.target in self.closed:
                return None
            duration, end = self.carry_time(job.target, (now + travel + 1) % 2)
            duration += travel + 1
            if policy == "rule_value":
                rank = (-1 / duration, travel)
            elif policy == "rule_urgent":
                rank = (0, self.urgency(job.target), travel)
            elif policy == "rule_clear":
                rank = (1, travel)
            else:
                rank = (travel, 0)
        else:
            duration = travel + CLEAR_ROUNDS
            end = origin
            while dist[end]:
                end = next(other for other, _, edge in self.layout.passages[end]
                           if other not in self.closed and edge not in self.blocked
                           and dist.get(other) == dist[end] - 1)
            if policy == "rule_value":
                rank = (-self.clear_value(job.target)[1] / duration, travel)
            elif policy == "rule_urgent":
                rank = (1, travel)
            elif policy == "rule_clear":
                rank = (0 if self.clear_value(job.target)[0] > self.waiting else 2, travel)
            else:
                rank = (travel, 1)
        return rank, end, duration


def _rule_plan(name: str, board: RescueBoard) -> dict[int, tuple[Job, ...]]:
    crews = board.observation.crews
    reserved = {job for crew in crews.values() if crew.cargo for job in crew.jobs}
    queues = {i: [] for i, crew in crews.items() if not crew.cargo}
    positions = {i: (crews[i].node, board.observation.round) for i in queues}
    eligible = set(queues)
    # Assign each wave across all crews before handing out any second or third jobs.
    for _ in range(JOB_QUEUE_LIMIT):
        waiting = eligible.copy()
        while waiting:
            best = None
            for i in sorted(waiting):
                origin, now = positions[i]
                for job in board.jobs:
                    if job in reserved:
                        continue
                    estimate = board.assess(name, job, origin, now)
                    if estimate is not None:
                        rank, end, duration = estimate
                        key = (rank, i, job.kind, job.target)
                        if best is None or key < best[0]:
                            best = key, i, job, end, now + duration
            if best is None:
                eligible.difference_update(waiting)
                break
            _, i, job, end, then = best
            waiting.remove(i)
            queues[i].append(job)
            reserved.add(job)
            positions[i] = end, then
    return {i: tuple(queue) for i, queue in queues.items()}


def _paging_floors(board):
    """Pages contain only locally identified casualty nodes or obstructing edges."""
    layout, obs = board.layout, board.observation
    pages = {floor: [] for floor in range(len(layout.floor_nodes))}
    for node in board.casualties:
        pages[layout.floors[node]].append(Job("carry", node))
    if not board.blocked:
        return pages
    for floor, (nodes, hallways) in enumerate(layout.floor_geometry):
        occupied = nodes & obs.people.keys()
        if not occupied:
            continue
        closed = board.closed & nodes
        for target, _, stair in _stair_options(layout, obs.hazard, floor):
            before = cached_floor_routes(layout, target, closed, board.blocked, board.routes)
            if stair in board.blocked and occupied & before.keys():
                job = Job("clear", stair)
                if job not in pages[floor]:
                    pages[floor].append(job)
            for edge in sorted(board.blocked & hallways):
                after = cached_floor_routes(layout, target, closed, board.blocked - {edge}, board.routes)
                if any(after.get(n, inf) < before.get(n, inf) for n in occupied):
                    job = Job("clear", edge)
                    if job not in pages[floor]:
                        pages[floor].append(job)
    return pages


def _paging_routes(board, origin):
    """Find distance and first obstruction from a crew to each reachable node."""
    queue = [(0, -1, origin)]
    routes = {}
    floor_distance = {}
    while queue:
        distance, first_block, node = heappop(queue)
        if node in routes:
            continue
        routes[node] = distance, first_block
        floor_distance.setdefault(board.layout.floors[node], distance)
        for other, _, edge in board.layout.passages[node]:
            if other not in board.closed and other not in routes:
                blocked = edge in board.blocked
                first = edge if blocked and first_block < 0 else first_block
                heappush(queue, (distance + 1 + CLEAR_ROUNDS * blocked, first, other))
    return routes, floor_distance


def _idle_plan(name, board):
    idle = {i: crew for i, crew in board.observation.crews.items() if not crew.cargo and not crew.jobs}
    if not idle or not board.jobs:
        return {}
    assignments = {}
    pages = _paging_floors(board) if name == "local" else {}
    for i, crew in idle.items():
        choices = []
        if name == "local":
            routes, floor_distance = _paging_routes(board, crew.node)
            for floor, jobs in pages.items():
                if floor not in floor_distance:
                    continue
                for job in jobs:
                    goals = ((job.target,) if job.kind == "carry"
                             else board.layout.blockable[job.target][:2])
                    matches = [routes[node] for node in goals if node in routes and node not in board.closed]
                    if not matches:
                        continue
                    distance, first_block = min(matches)
                    next_job = Job("clear", first_block) if first_block >= 0 else job
                    if next_job.kind == "carry" and next_job.target not in board.delivery:
                        continue
                    if next_job.kind == "clear" and crew.node not in board.route(next_job):
                        continue
                    choices.append((floor_distance[floor], distance, floor, next_job.kind, next_job.target, next_job))
        else:
            for job in board.jobs:
                estimate = board.assess("rule_nearest", job, crew.node, board.observation.round)
                if estimate is not None:
                    choices.append((*estimate[0], job.kind, job.target, job))
        if choices:
            assignments[i] = (min(choices, key=lambda item: item[:-1])[-1],)
    return assignments


def _candidate_plans(board, rng, advice_rng, count, crews_only):
    obs = board.observation
    candidates = [{"jobs": _idle_plan(name, board) if name in ("local", "broadcast") else _rule_plan(name, board)}
                  for name in SIMPLE]
    bases = tuple(candidates)
    floors = sorted({obs.layout.floors[node] for node, queue in obs.people.items()
                     if any(not person.casualty for person in queue)})
    for index in range(count - len(bases)):
        queues = bases[index % len(bases)]["jobs"].copy()
        # Keep advice-only variants and try swaps, drops, or an alternate first job.
        if queues and index >= len(bases):
            ids = list(queues)
            crew_id = ids[int(rng.integers(len(ids)))]
            queue = queues[crew_id]
            tweak = (index // len(bases) + index) % 3
            if tweak == 0 and len(queue) >= 2:
                queues[crew_id] = (queue[1], queue[0], *queue[2:])
            elif tweak == 1 and len(ids) > 1:
                other = ids[(ids.index(crew_id) + 1) % len(ids)]
                queues[crew_id], queues[other] = queues[other], queue
            else:
                if board.jobs and index % 2:
                    job = board.jobs[int(rng.integers(len(board.jobs)))]
                    queues[crew_id] = (job, *tuple(existing for existing in queue if existing != job)[:JOB_QUEUE_LIMIT - 1])
                else:
                    queues[crew_id] = queue[1:]
        action = {"jobs": queues}
        if not crews_only and floors:
            advice = {}
            for _ in range(int(advice_rng.choice((1, 1, 2, 3)))):
                floor = int(advice_rng.choice(floors))
                old = advice.get(floor, obs.directives.get(floor, DEFAULT_DIRECTIVE))
                targets = _stair_options(obs.layout, obs.hazard, floor)
                if targets and advice_rng.random() < 0.65:
                    weights = dict(old.weights)
                    target = targets[int(advice_rng.integers(len(targets)))][0]
                    weights[target] = float(advice_rng.choice((0.1, 0.25, 0.5, 1, 2, 4, 10)))
                    advice[floor] = Directive(weights=tuple(sorted(weights.items())), start=old.start)
                else:
                    start = obs.round + int(advice_rng.choice((0, 0, 2, 4, 7, 11)))
                    advice[floor] = Directive(weights=old.weights, start=start)
            action["directives"] = advice
        candidates.append(action)
    return candidates


def _dispatch(sim, name, observation=None):
    if not sim.crews or all(crew.cargo for crew in sim.crews.values()):
        return None
    if name in RULES and sim.round % OVERSEER_PERIOD == 0:
        board = RescueBoard(observation or sim.overseer_observation(), sim._routes_cache)
        return {"jobs": _rule_plan(name, board)}
    if name in ("local", "broadcast") and any(not c.cargo and not c.jobs for c in sim.crews.values()):
        sim.assign_jobs(_idle_plan(name, RescueBoard(observation or sim.overseer_observation(), sim._routes_cache)))
    return None


def _play_round(sim, floor_policy, rng, plan=None):
    sim.apply_overseer(plan)
    conditions = sim.round_conditions()
    sim.step(_floor_actions(sim, floor_policy, rng, *conditions), conditions=conditions)


def _rollout_score(observation, action, timeline, continuation, floor_policy, seed, cache):
    sim = Simulator.from_observation(observation, timeline)
    sim._routes_cache = cache
    rng = np.random.default_rng(seed) if floor_policy == "random" else None
    _play_round(sim, floor_policy, rng, action)
    while not sim.done:
        _play_round(sim, floor_policy, rng, _dispatch(sim, continuation))
    return sim.saved


def search(observation: Observation, rng: np.random.Generator, budget: SearchBudget = SearchBudget(),
           timeline=None, *, crews_only=False, continuation="rule_value", floor_policy="balance",
           cache=None) -> dict:
    candidate_seed, advice_seed, forecast_seed, floor_seed = rng.integers(2**63, size=4)
    cache = {} if cache is None else cache
    board = RescueBoard(observation, cache)
    candidates = _candidate_plans(board, np.random.default_rng(candidate_seed),
                                  np.random.default_rng(advice_seed), budget.candidates, crews_only)
    forecast_rng = np.random.default_rng(forecast_seed)
    # Repeated true futures have identical scores, so simulate that future once.
    futures = [timeline] if timeline is not None else [
        sample_future(observation, forecast_rng) for _ in range(budget.futures)
    ]
    scores = {}
    best_action, best_score = candidates[0], -1
    for action in candidates:
        key = tuple(sorted(action["jobs"].items())), tuple(sorted(action.get("directives", {}).items()))
        if key not in scores:
            scores[key] = sum(_rollout_score(observation, action, future, continuation,
                                             floor_policy, floor_seed, cache) for future in futures)
        score = scores[key]
        if score > best_score:
            best_action, best_score = action, score
    return best_action


def rollout(sim: Simulator, overseer: str, rng: np.random.Generator,
            budget: SearchBudget = SearchBudget(), floor_policy: str = "balance",
            *, continuation: str = "rule_value") -> dict:
    if overseer not in OVERSEERS:
        raise ValueError(f"Unknown overseer {overseer!r}")
    if overseer == "no_crews":
        sim.crews.clear()
    while not sim.done:
        if overseer in SEARCH and sim.round % OVERSEER_PERIOD == 0:
            plan = search(sim.overseer_observation(), rng, budget,
                          sim.timeline if overseer == "clairvoyant" else None,
                          crews_only=overseer == "fair_crews_only", continuation=continuation,
                          floor_policy=floor_policy, cache=sim._routes_cache)
        else:
            plan = _dispatch(sim, overseer)
        _play_round(sim, floor_policy, rng, plan)
    return sim.result()
