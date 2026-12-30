"""Floor-local chat prompts, reply parsing, and prompt-based baselines."""
from dataclasses import dataclass
from random import Random
import re

from .policies import LETHAL, _stair_options
from .world import HOLD, Observation, Target, cached_floor_routes

SYSTEM = (
    "You direct the walking people on one floor of a building during an emergency. "
    "Send every group to safety as fast as possible. Anyone still inside when the hazard arrives, "
    "or when the last round ends, is lost. "
    "Distance is the number of rounds a group needs to walk to an option on this floor. "
    "Each option only lets its listed number of people through per round, so people sent to the same "
    "option queue there and may wait. A blocked option or one with no route cannot be used now. "
    "Hold means the group stays where it is this round. "
    "Reply with exactly one line per group and nothing else, using the format group -> option or group -> hold."
)


@dataclass(frozen=True)
class Group:
    node: int
    size: int


@dataclass(frozen=True)
class Option:
    node: int
    label: str
    capacity: int
    blocked: bool
    toward_safety: bool
    direction: str | None = None
    sink: bool = False

    def order(self, node: int) -> Target:
        if node != self.node or self.sink:
            return self.node
        return self.direction or HOLD


@dataclass(frozen=True)
class FloorPrompt:
    messages: list[dict[str, str]]
    groups: dict[str, Group]
    options: dict[str, Option]
    distances: dict[int, dict[int, int]]

    def orders(self, choices: dict[str, str]) -> dict[int, Target]:
        actions = {}
        for group_id, option_id in choices.items():
            node = self.groups[group_id].node
            actions[node] = HOLD if option_id == HOLD else self.options[option_id].order(node)
        return actions


def build_prompt(observation: Observation, order_seed: int, *, cache: dict | None = None) -> FloorPrompt:
    obs = observation
    layout, floor, hazard = obs.layout, obs.floor, obs.hazard
    if floor is None:
        raise ValueError("A floor observation is required")
    top = len(layout.floor_nodes) - 1
    sinks = dict(layout.sinks(hazard))
    safe_direction = "down" if hazard == "fire" else "up"
    safe_capacities = {node: cap for node, cap, edge in _stair_options(layout, hazard, floor) if edge != -1}
    closed = frozenset(node for node, status in obs.conditions.items() if status in LETHAL)
    blocked = obs.blocked
    terrace = dict(layout.terrace)
    terrace_stairs = [i for i, stair in enumerate(layout.stairs, 1) if stair[-1] in terrace]

    choices = []
    for index, stair in enumerate(layout.stairs, 1):
        node = stair[floor]
        for direction in ("up", "down"):
            move = layout.stair_moves.get((node, direction))
            if move is None:
                continue
            _, edge = move
            towards = direction == safe_direction and node in safe_capacities
            cap = safe_capacities[node] if towards else layout.segments[edge][2]
            choices.append(Option(node, f"stair{index}-{direction}",
                                  cap, edge in blocked, towards, direction))
    for label, points in (("exit", layout.exits), ("terrace", layout.terrace)):
        for index, (node, cap) in enumerate(points, 1):
            if layout.floors[node] == floor:
                if node in sinks:
                    choices.append(Option(node, f"{label}{index}", cap, node in closed, True, sink=True))
    Random(order_seed).shuffle(choices)
    options = {option.label: option for option in choices}

    cache = {} if cache is None else cache
    distances = {node: cached_floor_routes(layout, node, closed, blocked, cache)
                 for node in dict.fromkeys(option.node for option in choices)}
    walkers = []
    for node in layout.floor_nodes[floor]:
        count = sum(not person.casualty for person in obs.people.get(node, ()))
        if count:
            walkers.append(Group(node, count))
    groups = {f"g{i}": group for i, group in enumerate(walkers, 1)}

    if hazard == "fire":
        safety = "Safety is through the ground exits on floor 0. " + (
            "They are on this floor." if floor == 0 else "People on this floor must go down.")
    else:
        stairs = ", ".join(map(str, terrace_stairs)) or "none"
        safety = f"Safety is on the terrace on floor {top}. " + (
            "It is on this floor." if floor == top
            else f"People on this floor must go up. Only these stairs reach the terrace: {stairs}.")
    lines = [f"Hazard: {hazard}. Floor {floor}. Round {obs.round} of {layout.horizon}.", safety, "Options:"]
    for option_id, option in options.items():
        status = "blocked" if option.blocked else "open"
        lines.append(f"{option_id}: {option.capacity} people per round, {status}")
    lines.append("Groups and walking distances:")
    for group_id, group in groups.items():
        entries = ", ".join(f"{option_id}: {distances[option.node].get(group.node, 'no route')}"
                            for option_id, option in options.items())
        lines.append(f"{group_id} ({group.size} people): {entries}")
    ids = list(groups) or ["none"]
    lines += [f"Remember: {safety}", f"Now give one line for each group ({ids[0]} to {ids[-1]}), then stop."]
    return FloorPrompt([{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": "\n".join(lines)}], groups, options, distances)


LINE_STATS = ("valid", "unknown_group", "unknown_option", "unparseable", "missing_group", "duplicate_group")
PAIR = re.compile(r"([^\s:→]+?)\s*(?:->|→|:)\s*([^\s:→]+)")
PAIR_BREAK = re.compile(r"\s*[,;]\s*(?=g\d+\s*(?:->|→|:))", re.IGNORECASE)
LIST_MARKER = re.compile(r"^(?:\s*[-+*•>]\s+|\s*\d+[.)]\s+)+")


def _parse_choices(text: str, prompt: FloorPrompt) -> tuple[dict[str, str], dict[str, int]]:
    choices = {}
    stats = dict.fromkeys(LINE_STATS, 0)
    seen = set()
    lines = text.splitlines() if isinstance(text, str) else ()
    for line in (part for line in lines for part in PAIR_BREAK.split(line)):
        line = line.strip()
        if not line or line.startswith(("```", "~~~")):
            continue
        line = LIST_MARKER.sub("", line.replace("**", "").replace("__", "").replace("`", "")).strip()
        match = PAIR.fullmatch(line)
        if not match:
            stats["unparseable"] += 1
            continue
        group_id, option_id = (part.casefold().strip("*_.!") for part in match.groups())
        if group_id not in prompt.groups:
            stats["unknown_group"] += 1
        elif group_id in seen:
            stats["duplicate_group"] += 1
        else:
            seen.add(group_id)
            if option_id != HOLD and option_id not in prompt.options:
                stats["unknown_option"] += 1
            else:
                choices[group_id] = option_id
                stats["valid"] += 1
    stats["missing_group"] = len(prompt.groups) - len(choices)
    return choices, stats


def parse_reply(text: str, prompt: FloorPrompt) -> tuple[dict[int, Target], dict[str, int]]:
    choices, stats = _parse_choices(text, prompt)
    return prompt.orders(choices), stats


def first_option(prompt: FloorPrompt) -> dict[int, Target]:
    first = next(iter(prompt.options), HOLD)
    return prompt.orders(dict.fromkeys(prompt.groups, first))


def _nearest_choices(prompt: FloorPrompt) -> dict[str, str]:
    choices = {}
    for group_id, group in prompt.groups.items():
        routes = [(prompt.distances[option.node][group.node], option.node, option_id)
                  for option_id, option in prompt.options.items()
                  if option.toward_safety and not option.blocked and group.node in prompt.distances[option.node]]
        choices[group_id] = min(routes)[2] if routes else HOLD
    return choices


def nearest(prompt: FloorPrompt) -> dict[int, Target]:
    return prompt.orders(_nearest_choices(prompt))
