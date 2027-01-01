"""Deterministic simulation reward for a floor reply."""

from .evaluate_floors import _order_seed
from .floor_agent import _parse_choices, build_prompt
from .policies import _dispatch, _floor_actions
from .world import HOLD

HOLD_ROUNDS = 4


def prompt_for(sim, seed, floor):
    return build_prompt(sim.floor_observation(floor), _order_seed(seed, sim.round, floor),
                        cache=sim._routes_cache)


def rollout_value(sim, floor, orders):
    """Evaluate post-dispatch state without mutating it.

    Value is final people saved plus the sum of 1 - exit_round / horizon
    for each new save (walking or assisted). Exit rounds count completed
    steps, so a save in the first step has exit_round 1. Prior saves
    contribute only to the final count, which cancels in the comparison.
    """
    sim = sim.clone()
    start = sim.round
    saved_rounds = 0
    while not sim.done:
        if sim.round != start:
            _dispatch(sim, "local")
        conditions = sim.round_conditions()
        actions = _floor_actions(sim, "balance", None, *conditions)
        if sim.round < start + HOLD_ROUNDS:
            actions.setdefault(floor, {}).update(
                (node, target) for node, target in orders.items() if sim.queues[node]
            )
        saved_before = sim.saved
        sim.step(actions, conditions=conditions)
        saved_rounds += (sim.saved - saved_before) * (sim.layout.horizon - sim.round)
    return sim.saved + saved_rounds / sim.layout.horizon


def score(row, reply):
    """Return normalized outcome reward and reply diagnostics."""
    sim = row.snapshot.clone()
    sim._routes_cache = {}
    prompt = prompt_for(sim, row.seed, row.floor)
    choices, stats = _parse_choices(reply, prompt)
    orders = prompt.orders(dict.fromkeys(prompt.groups, HOLD) | choices)
    value = rollout_value(sim, row.floor, orders)
    wrong_way = sum(choice != HOLD and not prompt.options[choice].toward_safety
                    for choice in choices.values())
    info = {
        "unanswered_groups": stats["missing_group"],
        "wrong_way_share": wrong_way / len(prompt.groups),
        "invalid_lines": sum(stats[key] for key in
                             ("unknown_group", "unknown_option", "unparseable", "duplicate_group")),
    }
    return 10 * (value - row.baseline) / row.walking_people, info
