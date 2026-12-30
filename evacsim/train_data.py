"""Sample v3 floor prompts and save a trusted, gzip-compressed pickle."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gzip
from itertools import islice
from pathlib import Path
import pickle
from random import Random

from .evaluate_floors import _prompts
from .floor_agent import _nearest_choices, _parse_choices
from .generator import SPLITS, TIERS, generate
from .policies import _dispatch, balance
from .reward import rollout_value
from .world import HOLD, Simulator

CELLS = tuple((hazard, tier) for hazard in ("fire", "flood") for tier in TIERS)


@dataclass
class TrainingRow:
    seed: int
    hazard: str
    tier: str
    round: int
    floor: int
    messages: list[dict[str, str]]
    group_ids: tuple[str, ...]
    snapshot: Simulator
    baseline: float
    walking_people: int
    target: str


def require_train_seed(seed):
    if type(seed) is not int or seed not in SPLITS["train"]:
        raise ValueError(f"Seed {seed} is outside the train split")


def reply_text(choices):
    return "\n".join(f"{group} -> {choice}" for group, choice in choices.items())


def _balance_target(prompt, orders):
    # Away from a stair, both direction labels can represent the same walk.
    options = sorted(prompt.options.values(), key=lambda option: not option.toward_safety)
    choices = {}
    for group_id, group in prompt.groups.items():
        order = orders[group.node]
        choices[group_id] = (HOLD if order == HOLD else
                             next(option.label for option in options if option.order(group.node) == order))
    target = reply_text(choices)
    parsed, stats = _parse_choices(target, prompt)
    if stats["missing_group"] or prompt.orders(parsed) != orders:
        raise ValueError("Balance target did not round-trip through the floor parser")
    return target


def _sample_building(task):
    seed, hazard, tier, limit = task
    require_train_seed(seed)
    case = generate(seed, hazard, tier)
    sim = Simulator(case.building, case.timeline)
    policy_rng = Random(f"{seed}/{hazard}/{tier}/policy")
    sample_rng = Random(f"{seed}/{hazard}/{tier}/sample")
    states = []
    visited = 0
    while not sim.done:
        _dispatch(sim, "local")
        actions = {}
        for floor, observation, prompt in _prompts(sim, seed):
            # Reservoir sampling gives each visited floor-round equal weight.
            slot = visited if visited < limit else sample_rng.randrange(visited + 1)
            visited += 1
            if slot < limit:
                snapshot = sim.clone()
                snapshot._routes_cache = {}
                state = (snapshot, floor, prompt, balance(observation, sim._routes_cache))
                if slot == len(states):
                    states.append(state)
                else:
                    states[slot] = state
            draw = policy_rng.random()
            options = list(prompt.options)
            safe = [key for key, option in prompt.options.items() if option.toward_safety and not option.blocked]
            if draw < 0.60:
                choices = _nearest_choices(prompt)
            elif draw >= 0.85 and safe:
                choices = {group: policy_rng.choice(safe) for group in prompt.groups}
            else:
                choices = {group: options[i % len(options)] if options else HOLD
                           for i, group in enumerate(prompt.groups)}
            actions[floor] = prompt.orders(choices)
        sim.step(actions)

    rows = []
    for snapshot, floor, prompt, orders in states:
        target = _balance_target(prompt, orders)
        value = rollout_value(snapshot, floor, orders)
        snapshot._routes_cache = {}
        rows.append(TrainingRow(seed, hazard, tier, snapshot.round, floor, prompt.messages,
                                tuple(prompt.groups), snapshot, value,
                                sum(group.size for group in prompt.groups.values()), target))
    return rows


def _build_batches(prompts, per_building, start_seed, executor, batch_size):
    quotas = {cell: prompts // len(CELLS) + (index < prompts % len(CELLS))
              for index, cell in enumerate(CELLS)}
    rows = []
    for seed in range(start_seed, SPLITS["train"].stop):
        active = [(seed, *cell, min(per_building, quotas[cell])) for cell in CELLS if quotas[cell]]
        if not active:
            return rows
        tasks = iter(active)
        while batch := list(islice(tasks, batch_size)):
            results = executor.map(_sample_building, batch) if executor else map(_sample_building, batch)
            for (_, hazard, tier, _), building in zip(batch, results, strict=True):
                quotas[hazard, tier] -= len(building)
                rows.extend(building)
    if any(quotas.values()):
        raise ValueError("The train split ended before all prompt quotas were filled")
    return rows


def build_rows(prompts=6000, per_building=10, workers=5, start_seed=0):
    require_train_seed(start_seed)
    if prompts < 1 or not 1 <= per_building <= 10 or not 1 <= workers <= 5:
        raise ValueError("Need positive prompts, 1–10 per building and 1–5 total processes")
    if prompts > len(CELLS) * per_building * (SPLITS["train"].stop - start_seed):
        raise ValueError("The requested prompts would exceed the remaining train seeds")
    if workers == 1:
        rows = _build_batches(prompts, per_building, start_seed, None, 1)
    else:
        with ProcessPoolExecutor(max_workers=workers - 1) as executor:
            rows = _build_batches(prompts, per_building, start_seed, executor, workers - 1)
    Random(3407).shuffle(rows)
    return rows


def load_rows(path):
    """Read a dataset produced locally by this module. Pickle requires a trusted file."""
    with gzip.open(path, "rb") as source:
        rows = pickle.load(source)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of training rows")
    for row in rows:
        if not isinstance(row, TrainingRow):
            raise ValueError("Expected TrainingRow records")
        require_train_seed(row.seed)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=6000)
    parser.add_argument("--per-building", type=int, default=10)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--start-seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        rows = build_rows(args.prompts, args.per_building, args.workers, args.start_seed)
    except ValueError as error:
        parser.error(str(error))
    with gzip.open(args.out, "xb") as output:
        pickle.dump(rows, output, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Wrote {len(rows)} prompts to {args.out}")


if __name__ == "__main__":
    # Keep the pickle class importable when this entry point is run with -m.
    from .train_data import main

    main()
