"""Scripted rules and a planner for gas, where both the ground exits and the terrace can be the safe way out."""
from functools import lru_cache
from heapq import heapify, heappop, heappush
from math import inf

import numpy as np

from .hazards import gas_rates, heavy_probability, sample_future
from .policies import LETHAL, _dispatch
from .world import HOLD, Simulator, cached_floor_routes

DOWN, UP = "down", "up"
PLAN_EVERY = 3
FUTURES = 8
MARGIN = 2  # rounds of slack the arrival rule wants before gas gets there


@lru_cache(maxsize=512)
def floor_options(layout, floor):
    """(node, order given there, next node or None, people per round, edge id, way)"""
    out = [(n, n, None, cap, -1, DOWN) for n, cap in layout.exits if layout.floors[n] == floor]
    out += [(n, n, None, cap, -1, UP) for n, cap in layout.terrace if layout.floors[n] == floor]
    for stair in layout.stairs:
        for way in (DOWN, UP):
            move = layout.stair_moves.get((stair[floor], way))
            if move:
                out.append((stair[floor], way, move[0], layout.segments[move[1]][2], move[1], way))
    return tuple(out)


@lru_cache(maxsize=512)
def _backward(layout, way):
    """For each node, the nodes that can step to it when stairs are used in one direction only."""
    rows = []
    for node, row in enumerate(layout.passages):
        rows.append(tuple((other, edge) for other, _, edge in row if not 0 <= edge < len(layout.segments)
                          or (layout.floors[other] > layout.floors[node]) == (way == DOWN)))
    return rows


def ways_out(layout, closed, blocked, cache):
    """Steps to safety from every node, going only down or only up."""
    key = "ways", closed, blocked
    if key not in cache:
        maps = {}
        for way, sinks in ((DOWN, layout.exits), (UP, layout.terrace)):
            dist = {n: 0 for n, _ in sinks if n not in closed}
            queue = list(dist)
            for node in queue:
                for other, edge in _backward(layout, way)[node]:
                    if other not in dist and other not in closed and edge not in blocked:
                        dist[other] = dist[node] + 1
                        queue.append(other)
            maps[way] = dist
        if len(cache) >= 8192:
            cache.clear()
        cache[key] = maps
    return cache[key]


def latest_departure(layout, arrival, closed, blocked):
    """Latest round a person can stand at each node and still beat the expected gas to safety, per way."""
    maps = {}
    for way, sinks in ((DOWN, layout.exits), (UP, layout.terrace)):
        best = {}
        heap = [(-arrival[n], n) for n, _ in sinks if n not in closed]
        heapify(heap)
        while heap:
            value, node = heappop(heap)
            if node in best:
                continue
            best[node] = -value
            for other, edge in _backward(layout, way)[node]:
                if other not in best and other not in closed and edge not in blocked:
                    heappush(heap, (-min(arrival[other], -value - 1), other))
        maps[way] = best
    return maps


def expected_arrival(layout, seen, now, heavy):
    """Mean-delay shortest path from the gas seen so far, averaged over the two drifts."""
    total = np.zeros(len(layout.floors))
    for drift, weight in (("heavy", heavy), ("light", 1 - heavy)):
        flat, up, down = gas_rates(drift)
        time = {}
        heap = [(now, n) for n in seen]
        while heap:
            t, node = heappop(heap)
            if node in time:
                continue
            time[node] = t
            for other in layout.adjacency[node]:
                heappush(heap, (t + 1 / flat, other))
            for way, rate in ((UP, up), (DOWN, down)):
                move = layout.stair_moves.get((node, way))
                if move:
                    heappush(heap, (t + 1 / rate, move[0]))
        total += weight * np.array([time.get(n, inf) for n in range(len(layout.floors))])
    return total


def _choose(sim, floor, closed, blocked, maps, want, queues, latest=None, avoid=None):
    """Orders for one floor. `want` is the preferred way or None. The other way is used only when it is cut off."""
    layout = sim.layout
    cache = sim._routes_cache
    options = []
    for node, order, other, cap, edge, way in floor_options(layout, floor):
        rest = 0 if other is None else maps[way].get(other, inf) + 1
        if node in closed or edge in blocked and edge >= 0 or rest == inf:
            continue
        slack = inf if latest is None or other is None else latest[way].get(other, -inf)
        options.append((node, order, cap, way, rest, cached_floor_routes(layout, node, closed, blocked, cache), slack))
    counts = {n: sum(not p.casualty for p in sim.queues[n]) for n in layout.floor_nodes[floor] if sim.queues[n]}
    loads = {}
    out = {}
    order_by = lambda n: (min((o[5].get(n, inf) for o in options), default=inf), n)
    for n in sorted((n for n, c in counts.items() if c), key=order_by):
        best = None
        for node, order, cap, way, rest, dist, slack in options:
            if n not in dist:
                continue
            key = node, order
            wait = (loads.get(key, 0) + counts[n]) / cap if queues else 0
            cost = dist[n] + rest + wait
            late = 0
            if latest is not None:
                late = max(0, sim.round + dist[n] + 1 + wait + MARGIN - slack)
            rank = (node == avoid, want is not None and way != want, late, cost, node, order != node, str(order))
            if best is None or rank < best[0]:
                best = rank, key, order if n == node else node
        if best is None:
            out[n] = HOLD
        else:
            loads[best[1]] = loads.get(best[1], 0) + counts[n]
            out[n] = best[2]
    return out


OWN_FLOOR = ("nearest", "down", "up", "flee", "height")
TOLD = "told_drift"
WHOLE = ("open", "away", "against_drift", "arrival", "away_drift", "away_arrival")


def _preference(sim, rule, floor, seen, closed, layout, heavy):
    if rule in (DOWN, UP):
        return rule
    if rule == "height":
        return UP if floor > (len(layout.floor_nodes) - 1) / 2 else DOWN
    if rule == "flee" and closed:
        maps = ways_out(layout, frozenset(), frozenset(), sim._routes_cache)
        landing = [stair[floor] for stair in layout.stairs]
        down = min(maps[DOWN].get(n, inf) for n in landing)
        up = min(maps[UP].get(n, inf) for n in landing)
        return UP if down <= up else DOWN
    if rule == TOLD:
        return UP if sim.timeline.drift == "heavy" else DOWN
    if rule in ("away", "away_drift", "away_arrival") and seen:
        floors = [layout.floors[n] for n in seen]
        if floor > max(floors):
            return UP
        if floor < min(floors):
            return DOWN
    if rule in ("against_drift", "away_drift") and heavy is not None and abs(heavy - 0.5) > 0.25:
        return UP if heavy > 0.5 else DOWN
    return None


def rule_actions(sim, rule, queues=True, conditions=None):
    """Every floor's orders under one rule. Own-floor rules see gas and blockages on their own floor only."""
    layout = sim.layout
    closed, blocked = conditions or sim.round_conditions()
    own = rule in OWN_FLOOR or rule == TOLD
    seen = {n: int(sim.timeline.deadlines[n]) for n in closed}
    heavy = heavy_probability(layout, seen, sim.round) if rule in ("against_drift", "arrival", "away_drift", "away_arrival") else None
    latest = None
    if rule in ("arrival", "away_arrival"):
        latest = latest_departure(layout, expected_arrival(layout, seen, sim.round, heavy), closed, blocked)
    actions = {}
    for floor, nodes in enumerate(layout.floor_nodes):
        if not any(sim.queues[n] for n in nodes):
            continue
        shut, cut = closed, blocked
        if own:
            stairs = {i for i, (a, b, _) in enumerate(layout.segments) if floor in (layout.floors[a], layout.floors[b])}
            shut = closed & layout.floor_geometry[floor][0]
            cut = blocked & (stairs | layout.floor_geometry[floor][1])
        maps = ways_out(layout, shut, cut, sim._routes_cache)
        want = _preference(sim, rule, floor, seen, shut, layout, heavy)
        actions[floor] = _choose(sim, floor, shut, cut, maps, want, queues, latest)
    return actions


def plan_actions(sim, plan, conditions):
    """Follow a plan: per floor a preferred way (or None) and a stair landing to avoid (or None)."""
    closed, blocked = conditions
    maps = ways_out(sim.layout, closed, blocked, sim._routes_cache)
    return {floor: _choose(sim, floor, closed, blocked, maps, plan[floor][0], True, avoid=plan[floor][1])
            for floor, nodes in enumerate(sim.layout.floor_nodes) if any(sim.queues[n] for n in nodes)}


def play_plan(sim, plan, first=None):
    """Value of a plan: people saved, with a small bonus for saving them early. `first` replaces the first orders."""
    sim = sim.clone()
    start, early = sim.round, 0
    while not sim.done:
        if sim.round != start:
            _dispatch(sim, "local")
        conditions = sim.round_conditions()
        saved = sim.saved
        sim.step(first if first is not None and sim.round == start else plan_actions(sim, plan, conditions),
                 conditions=conditions)
        early += (sim.saved - saved) * (sim.layout.horizon - sim.round)
    return sim.saved + early / sim.layout.horizon


def make_plan(sim, last, rng, true_future=False, stairs=False):
    whole = sim.overseer_observation()
    timelines = [sim.timeline] if true_future else [sample_future(whole, rng) for _ in range(FUTURES)]
    worlds = [Simulator.from_observation(whole, t) for t in timelines]
    for w in worlds:
        w._routes_cache = sim._routes_cache
    floors = len(sim.layout.floor_nodes)
    known = {}

    def value(plan):
        if plan not in known:
            known[plan] = np.array([play_plan(w, plan) for w in worlds])
        return known[plan]

    split = [tuple((UP if f >= k else DOWN, None) for f in range(floors)) for k in range(floors + 1)]
    free = ((None, None),) * floors
    base = last or free
    best = max([base, free, *split], key=lambda p: value(p).mean())
    for _ in range(2 if stairs else 1):  # passes of single-floor changes
        for floor in range(floors):
            avoids = [None] + ([stair[floor] for stair in sim.layout.stairs] if stairs else [])
            for change in [(way, avoid) for way in (DOWN, UP, None) for avoid in avoids]:
                trial = best[:floor] + (change,) + best[floor + 1:]
                if value(trial).mean() > value(best).mean():
                    best = trial
    gain = value(best) - value(base)
    if len(worlds) > 1 and gain.mean() <= gain.std(ddof=1) / len(worlds) ** 0.5:
        return base
    return best


def play(case, arm):
    """Run one building. `arm` is a rule, a rule with '+q' for queue-aware, 'fair' or 'foresight' (with '+stairs' for the wider search)."""
    sim = Simulator(case.building, case.timeline)
    rng = np.random.default_rng([case.building.seed, 43])
    rule, _, tag = arm.partition("+")
    plan = None
    while not sim.done:
        _dispatch(sim, "local")
        conditions = sim.round_conditions()
        if rule in ("fair", "foresight"):
            if sim.round % PLAN_EVERY == 0:
                plan = make_plan(sim, plan, rng, rule == "foresight", tag == "stairs")
            actions = plan_actions(sim, plan, conditions)
        elif arm == "wait":
            actions = {}
        else:
            actions = rule_actions(sim, rule, tag == "q", conditions)
        sim.step(actions, conditions=conditions)
    result = sim.result()
    if result["illegal"] or result["saved"] > case.ceiling_saved:
        raise AssertionError((case.building.seed, arm, result))
    return result
