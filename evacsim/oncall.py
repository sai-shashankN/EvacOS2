"""On-call overseer: a visible-state alarm that hands a floor to a helper for a few rounds."""
from collections import deque
from math import inf

from .floor_agent import _nearest_choices
from .policies import LETHAL
from .world import HOLD

CONTROL_ROUNDS = 4
STALL_ROUNDS = 3
CROWD_ROUNDS = 4


def distance_to_safety(sim, closed, blocked):
    """Steps to an open exit or terrace from each node, never moving away from safety between floors."""
    layout, fire = sim.layout, sim.timeline.hazard == "fire"
    dist = {node: 0 for node, _ in layout.sinks(sim.timeline.hazard) if node not in closed}
    queue = deque(dist)
    while queue:
        node = queue.popleft()
        for other, _, edge in layout.passages[node]:
            a, b = layout.floors[other], layout.floors[node]
            if edge in blocked or other in closed or other in dist or (a < b if fire else a > b):
                continue
            dist[other] = dist[node] + 1
            queue.append(other)
    return dist


def onward(sim, prompt, dist):
    """Real remaining steps after taking each option that leads toward safety; inf means a dead end."""
    out = {}
    for label, option in prompt.options.items():
        if not option.toward_safety or option.blocked:
            continue
        if option.sink:
            out[label] = 0
        else:
            other, _ = sim.layout.stair_moves[option.node, option.direction]
            out[label] = 1 + dist.get(other, inf)
    return out


def facts_choices(prompt, remaining):
    """The one-line rule on true routes. Falls back to the plain rule when no route is open."""
    plain = _nearest_choices(prompt)
    out = {}
    for name, group in prompt.groups.items():
        routes = [(prompt.distances[prompt.options[k].node][group.node] + rest, k)
                  for k, rest in remaining.items()
                  if rest < inf and group.node in prompt.distances[prompt.options[k].node]]
        out[name] = min(routes)[1] if routes else plain[name]
    return out


class Alarm:
    """`use` limits which reasons may call the helper."""

    def __init__(self, use=("dead end", "stalled", "crowded")):
        self.use = frozenset(use)
        self.until = {}
        self.stood = {}
        self.reasons = {}
        self.last = {}

    def check(self, sim, prompts, orders):
        """`orders` maps floor to {group: option}. Returns the floors under helper control this round, with remaining steps."""
        closed, blocked = visible_map(sim)
        dist = distance_to_safety(sim, closed, blocked)
        called = {}
        for floor, _, prompt in prompts:
            remaining = onward(sim, prompt, dist)
            choices = orders[floor]
            why = set()
            if any(remaining.get(c) == inf for c in choices.values()):
                why.add("dead end")
            people = frozenset(p.id for n in sim.layout.floor_nodes[floor] for p in sim.queues[n] if not p.casualty)
            history = self.stood.setdefault(floor, deque(maxlen=STALL_ROUNDS + 1))
            history.append((sim.round, people))
            waiting = any(g.node in sim.layout.landings for g in prompt.groups.values())
            if (waiting and len(history) > STALL_ROUNDS and history[0][0] == sim.round - STALL_ROUNDS
                    and history[0][1] <= people):
                why.add("stalled")
            load = {}
            for g, c in choices.items():
                load[c] = load.get(c, 0) + prompt.groups[g].size
            if any(c != HOLD and c in prompt.options and n / prompt.options[c].capacity >= CROWD_ROUNDS for c, n in load.items()):
                why.add("crowded")
            why &= self.use
            if why:
                self.until[floor] = sim.round + CONTROL_ROUNDS
                self.last[floor] = sorted(why)
                for w in why:
                    self.reasons[w] = self.reasons.get(w, 0) + 1
            if sim.round < self.until.get(floor, -1):
                called[floor] = remaining, why
        return called


def visible_map(sim):
    whole = sim.overseer_observation()
    return frozenset(n for n, c in whole.conditions.items() if c in LETHAL), whole.blocked


OVERSEER_SYSTEM = (
    "You oversee a building evacuation. Each floor has its own agent that only sees its own floor. "
    "You see the whole building and are called only when a floor may be in trouble. "
    "Decide where every group on that floor should go now so that as many people as possible reach safety in time. "
    "An option that looks open on this floor can lead to a dead end further on. "
    "Each option only lets its listed number of people through per round, so a crowd sent to one option waits in line. "
    "Total steps is the walk on this floor plus the rest of the way to safety. "
    "Think about which routes really work and how long the lines are. You may keep the floor agent's orders if they are good. "
    "Reply with exactly one line per group and nothing else, using the format group -> option or group -> hold."
)
REASON_TEXT = {
    "dead end": "The floor agent is sending people to an option whose route is closed further on.",
    "stalled": "People are waiting at a stair and nobody has left this floor for several rounds.",
    "crowded": "The floor agent is sending many people to one option.",
}


def queued_ahead(sim, option, hazard):
    """Walking people already standing on the same stair on the floors this option leads through."""
    layout = sim.layout
    if option.sink:
        return 0
    stair = next(s for s in layout.stairs if option.node in s)
    k = stair.index(option.node)
    ahead = stair[:k] if hazard == "fire" else stair[k + 1:]
    return sum(not p.casualty for n in ahead for p in sim.queues[n])


def overseer_messages(sim, floor, prompt, choices, remaining, why):
    """Facts about the called floor and the routes beyond it. No suggested answer."""
    hazard = sim.timeline.hazard
    lines = [f"Hazard: {hazard}. Floor {floor}. Round {sim.round} of {sim.layout.horizon}.",
             "Why you were called: " + " ".join(REASON_TEXT[w] for w in why),
             "Options that lead toward safety:"]
    for label, option in prompt.options.items():
        if not option.toward_safety:
            continue
        if option.blocked:
            state = "blocked on this floor"
        elif remaining[label] == inf:
            state = "dead end, the route is closed further on"
        else:
            state = f"open all the way, {queued_ahead(sim, option, hazard)} people already waiting further along"
        lines.append(f"{label}: {option.capacity} people per round, {state}")
    lines.append("Groups, total steps to safety by each working option, and the floor agent's order:")
    for name, group in prompt.groups.items():
        steps = [f"{k}: {prompt.distances[prompt.options[k].node][group.node] + rest}" for k, rest in remaining.items()
                 if rest < inf and group.node in prompt.distances[prompt.options[k].node]]
        lines.append(f"{name} ({group.size} people): {', '.join(steps) or 'no working route'}; "
                     f"floor agent says {choices.get(name, 'nothing')}")
    ids = list(prompt.groups)
    lines.append(f"Now give one line for each group ({ids[0]} to {ids[-1]}), then stop.")
    return [{"role": "system", "content": OVERSEER_SYSTEM}, {"role": "user", "content": "\n".join(lines)}]
