"""Run the paired v2 floor-agent gate with local crew dispatch."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from .evaluate import BOOTSTRAPS, FIRE_TIERS, _run_tasks
from .floor_agent import LINE_STATS, _nearest_choices, _parse_choices, build_prompt, first_option, nearest
from .generator import SPLITS, TIERS, Generated, generate
from .policies import _dispatch, balance, rollout
from .world import HOLD, Simulator

SCRIPTED = ("wait", "random", "first_option", "nearest", "balance")
MODEL_ARMS = ("llm3b", "llm3b_repaired")
DEFAULT_ARMS = SCRIPTED + ("llm3b",)


def _generate_case(task):
    seed, hazard, tier = task
    return generate(seed, hazard, tier)


def _order_seed(seed, round_, floor):
    return (seed << 32) | (round_ << 16) | floor


def _prompts(sim, seed):
    for floor, nodes in enumerate(sim.layout.floor_nodes):
        if any(not person.casualty for node in nodes for person in sim.queues[node]):
            obs = sim.floor_observation(floor)
            yield floor, obs, build_prompt(obs, _order_seed(seed, sim.round, floor), cache=sim._routes_cache)


def _result(sim, case, counts=None):
    result = sim.result()
    if result["saved"] > case.ceiling_saved:
        raise AssertionError(f"{case.building.seed}: saved count exceeded the ceiling")
    result["saved_percent"] = 100 * result["saved"] / result["total"]
    result["casualties_saved"] = result["assisted_saved"] + result["injured_saved"]
    result["walkers_saved"] = result["saved"] - result["casualties_saved"]
    result["line_stats"] = dict.fromkeys(LINE_STATS, 0)
    if counts is not None:
        result["line_stats"].update({key: counts[key] for key in LINE_STATS})
        result["decisions"] = dict(counts)
    return result


def _scripted(task):
    case, arm = task
    seed = case.building.seed
    sim = Simulator(case.building, case.timeline)
    if arm in ("wait", "random", "balance"):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 17481]))
        rollout(sim, "local", rng, floor_policy=arm)
    else:
        policy = first_option if arm == "first_option" else nearest
        while not sim.done:
            _dispatch(sim, "local")
            sim.step({floor: policy(prompt) for floor, _, prompt in _prompts(sim, seed)})
    return _result(sim, case)


def _key(messages):
    return tuple((message["role"], message["content"]) for message in messages)


class FakeGenerator:
    """A CPU smoke-test generator that selects the first listed option for every group."""

    def generate(self, messages):
        return ["\n".join(f"{group} -> o1" for group in re.findall(r"^(g\d+) \(", chat[-1]["content"], re.M))
                for chat in messages]


class _Replies:
    def __init__(self, generator):
        self.generator = generator
        self.cache = {}
        self.seconds = 0.0
        self.decisions = 0
        self.max_prompt_characters = 0

    def answer(self, prompts):
        keys = [_key(prompt.messages) for prompt in prompts]
        pending = {key: prompt.messages for key, prompt in zip(keys, prompts) if key not in self.cache}
        self.decisions += len(keys)
        if pending:
            self.max_prompt_characters = max(self.max_prompt_characters,
                                             max(sum(len(content) for _, content in key) for key in pending))
            start = perf_counter()
            replies = self.generator.generate(list(pending.values()))
            self.seconds += perf_counter() - start
            if len(replies) != len(pending) or any(not isinstance(reply, str) for reply in replies):
                raise ValueError("Generator must return one text reply for each prompt")
            self.cache.update(zip(pending, replies))
        return [self.cache[key] for key in keys]

    def stats(self):
        return {
            "seconds": self.seconds,
            "decisions": self.decisions,
            "unique_prompts": len(self.cache),
            "prompts_per_second": len(self.cache) / self.seconds if self.seconds else None,
            "generator_seconds_per_decision": self.seconds / self.decisions if self.decisions else None,
            "max_prompt_characters": self.max_prompt_characters,
            "model": getattr(self.generator, "stats", None),
        }


def _decide(item, reply, arm, seed, counts, log):
    case_index, sim, floor, obs, prompt = item
    raw_choices, stats = _parse_choices(reply, prompt)
    counts.update(stats)
    choices = raw_choices
    if arm == "llm3b_repaired" and stats["missing_group"]:
        choices = _nearest_choices(prompt) | raw_choices
    action = prompt.orders(choices)
    expected = balance(obs, sim._routes_cache)
    first = next(iter(prompt.options), None)
    same = (len(raw_choices) == len(prompt.groups) and len(set(raw_choices.values())) == 1
            and HOLD not in raw_choices.values())
    first_count = sum(choice == first for choice in raw_choices.values())
    matches = sum(node in action and action[node] == order for node, order in expected.items())
    # Compare the actual executed choices in the repaired arm, where fallbacks are meaningful.
    counts.update(prompts=1, groups=len(prompt.groups), same_option=int(same),
                  multi_group_prompts=int(len(prompt.groups) > 1),
                  multi_group_same_option=int(same and len(prompt.groups) > 1),
                  first_option=first_count, balance_matches=matches)
    if log is not None:
        log.write(json.dumps({
            "case": case_index, "seed": seed, "hazard": obs.hazard, "arm": arm,
            "round": obs.round, "floor": floor,
            "groups": {key: asdict(value) for key, value in prompt.groups.items()},
            "options": {key: asdict(value) for key, value in prompt.options.items()},
            "prompt_characters": sum(len(message["content"]) for message in prompt.messages),
            "reply": reply, "line_stats": stats, "reply_choices": raw_choices, "applied_choices": choices,
            "actions": action, "all_same_option": same, "first_listed_option": first,
            "first_listed_share": first_count / len(prompt.groups),
            "balance_actions": expected, "balance_agreement": matches / len(prompt.groups),
        }, separators=(",", ":")) + "\n")
        log.flush()
    return action


def _model_rollouts(cases: list[Generated], arm, replies, log=None):
    sims = [Simulator(case.building, case.timeline) for case in cases]
    counts = [Counter() for _ in cases]
    active = list(enumerate(sims))
    while active:
        batch = []
        for index, sim in active:
            _dispatch(sim, "local")
            for floor, obs, prompt in _prompts(sim, cases[index].building.seed):
                batch.append((index, sim, floor, obs, prompt))
        actions = {index: {} for index, _ in active}
        for item, reply in zip(batch, replies.answer([item[-1] for item in batch])):
            index, _, floor, _, _ = item
            actions[index][floor] = _decide(item, reply, arm, cases[index].building.seed, counts[index], log)
        for index, sim in active:
            sim.step(actions[index])
        active = [(index, sim) for index, sim in active if not sim.done]
    return [_result(sim, case, count) for sim, case, count in zip(sims, cases, counts)]


def _rate(count, total):
    return count / total if total else None


def _decision_summary(runs):
    counts = Counter()
    for run in runs:
        counts.update(run.get("decisions", {}))
    invalid = sum(counts[key] for key in ("unknown_group", "unknown_option", "unparseable", "duplicate_group"))
    return {
        "line_stats": {key: counts[key] for key in LINE_STATS},
        "invalid_line_rate": _rate(invalid, invalid + counts["valid"]),
        "missing_group_rate": _rate(counts["missing_group"], counts["groups"]),
        "same_option_rate": _rate(counts["same_option"], counts["prompts"]),
        "multi_group_same_option_rate": _rate(counts["multi_group_same_option"], counts["multi_group_prompts"]),
        "first_listed_option_share": _rate(counts["first_option"], counts["groups"]),
        "balance_agreement": _rate(counts["balance_matches"], counts["groups"]),
    }


def _estimate(values, bootstrap):
    return {"mean_pp": float(np.mean(values)), "ci95_pp": np.quantile(bootstrap, [0.025, 0.975]).tolist()}


def _summarize(rows, arms):
    by_cell = {}
    for row in rows:
        by_cell.setdefault((row["hazard"], row["tier"]), []).append(row)
    rng = np.random.default_rng(1046)
    cells, fire = [], {}
    for (hazard, tier), buildings in by_cell.items():
        rates = {arm: np.array([b["runs"][arm]["saved_percent"] for b in buildings]) for arm in arms}
        draws = rng.integers(len(buildings), size=(BOOTSTRAPS, len(buildings)))
        gaps = {}
        for model_arm in (arm for arm in MODEL_ARMS if arm in arms):
            for baseline in (arm for arm in ("balance", "nearest", "first_option") if arm in arms):
                values = rates[baseline] - rates[model_arm]
                boot = values[draws].mean(axis=1)
                name = f"{baseline}-{model_arm}"
                gaps[name] = _estimate(values, boot)
                if hazard == "fire" and tier in FIRE_TIERS:
                    fire.setdefault(name, {})[tier] = (values.mean(), boot)
        cells.append({
            "hazard": hazard, "tier": tier, "buildings": len(buildings),
            "means_percent": {arm: float(values.mean()) for arm, values in rates.items()},
            "saved_counts": {arm: {key: sum(b["runs"][arm][key] for b in buildings)
                                   for key in ("saved", "walkers_saved", "casualties_saved")} for arm in arms},
            "decisions": {arm: _decision_summary([b["runs"][arm] for b in buildings])
                          for arm in MODEL_ARMS if arm in arms},
            "gaps": gaps,
        })
    fire_average = {name: _estimate([cell[0] for cell in data.values()],
                                    np.mean([cell[1] for cell in data.values()], axis=0))
                    for name, data in fire.items() if len(data) == len(FIRE_TIERS)}
    gap = fire_average.get("balance-llm3b")
    verdict = None
    if gap is not None:
        low, high = gap["ci95_pp"]
        if gap["mean_pp"] >= 5 and low > 0:
            verdict = "clearly worse"
        elif high < 5:
            verdict = "good enough"
        else:
            verdict = "unclear"
    return cells, fire_average, verdict


def _print_results(cells, fire, verdict, formatting_problem, timing, fake):
    def percent(value):
        return f"{value:.2%}" if value is not None else "—"

    def show_gaps(gaps):
        for name, gap in gaps.items():
            low, high = gap["ci95_pp"]
            print(f'  {name} {gap["mean_pp"]:+.2f} pp [{low:+.2f}, {high:+.2f}]')
            if name.startswith(("nearest-", "first_option-")):
                baseline, model = name.split("-", 1)
                if gap["mean_pp"] >= 0:
                    print(f"  {model} did not beat {baseline} on mean saved percentage.")

    for cell in cells:
        print(f'\n{cell["hazard"]}/{cell["tier"]} ({cell["buildings"]} buildings)')
        print(f'  {"arm":<17} {"saved%":>8} {"walkers":>9} {"casualties":>11}')
        for arm, count in cell["saved_counts"].items():
            print(f'  {arm:<17} {cell["means_percent"][arm]:8.2f} '
                  f'{count["walkers_saved"]:9} {count["casualties_saved"]:11}')
            if arm in cell["decisions"]:
                metrics = cell["decisions"][arm]
                labels = (("invalid lines", "invalid_line_rate"), ("missing groups", "missing_group_rate"),
                          ("all same", "same_option_rate"), ("first listed", "first_listed_option_share"),
                          ("balance agreement", "balance_agreement"))
                print("    " + ", ".join(f"{label} {percent(metrics[key])}" for label, key in labels))
        show_gaps(cell["gaps"])
    if fire:
        print("\nEqual-weight fire average and paired bootstrap 95% CI")
        show_gaps(fire)
    if verdict:
        print(f'Locked-rule verdict{" (fake generator)" if fake else ""}: {verdict}')
    else:
        print("Locked-rule verdict unavailable (requires balance and llm3b in both fire tiers).")
    if formatting_problem:
        print("Formatting criterion met: the repaired fire gap is below 5 pp.")
    if timing:
        print(f'Generator {timing["seconds"]:.3f} s, {timing["unique_prompts"]} unique prompts, '
              f'{timing["decisions"]} decisions, max {timing["max_prompt_characters"]} characters.')
        if timing["prompts_per_second"] is not None:
            print(f'{timing["prompts_per_second"]:.2f} prompts/s, '
                  f'{timing["generator_seconds_per_decision"]:.6f} generator s/decision.')
        if timing["model"] is not None:
            print(f'Max {timing["model"]["max_prompt_tokens"]} prompt tokens, '
                  f'{timing["model"]["hit_length_limit"]} replies hit the generation limit.')


def _seed_range(value):
    match = re.fullmatch(r"(\d+)(?:-(\d+))?", value)
    if not match:
        raise argparse.ArgumentTypeError("Use a seed or an inclusive seed range such as 109000-109005")
    first = int(match[1])
    last = int(match[2] or match[1])
    if first > last:
        raise argparse.ArgumentTypeError("Seed range must be ascending")
    return range(first, last + 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hazards", nargs="+", choices=("fire", "flood"), default=["fire", "flood"])
    parser.add_argument("--tiers", nargs="+", choices=TIERS, default=["medium", "hard"])
    parser.add_argument("--seeds", type=_seed_range, required=True)
    parser.add_argument("--arms", nargs="+", choices=SCRIPTED + MODEL_ARMS, default=list(DEFAULT_ARMS))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--model", help="Folder with a trained LoRA adapter; default is the untrained 3B")
    parser.add_argument("--four-bit", action="store_true",
                        help="Use the 4-bit base that training used (needs .venv-unsloth)")
    parser.add_argument("--final-test", action="store_true", help="Allow test split seeds, for the one final run")
    parser.add_argument("--repair", action="store_true", help="Also run the repaired model arm")
    args = parser.parse_args(argv)
    touches_test = args.seeds[0] <= SPLITS["test"][-1] and args.seeds[-1] >= SPLITS["test"][0]
    if touches_test != args.final_test:
        parser.error("Test split seeds need --final-test, and --final-test needs test split seeds")
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")
    if any(len(set(values)) != len(values) for values in (args.arms, args.hazards, args.tiers)):
        parser.error("Arms, hazards and tiers must be unique")
    decision_path = args.out.with_suffix(".decisions.jsonl")
    if decision_path == args.out:
        parser.error("--out must differ from the decision log path")
    arms = list(args.arms)
    if args.repair and "llm3b_repaired" not in arms:
        arms.append("llm3b_repaired")

    start = perf_counter()
    tasks = [(seed, hazard, tier) for hazard in args.hazards for tier in args.tiers for seed in args.seeds]
    executor = ProcessPoolExecutor(max_workers=args.workers - 1) if args.workers > 1 else None
    try:
        cases = _run_tasks(executor, args.workers, _generate_case, tasks)
        rows = [{"seed": seed, "hazard": hazard, "tier": tier, "layout_hash": case.building.layout_hash,
                 "total": len(case.building.people), "ceiling_saved": case.ceiling_saved, "runs": {}}
                for (seed, hazard, tier), case in zip(tasks, cases)]
        script_tasks = [(case, arm) for case in cases for arm in arms if arm in SCRIPTED]
        scripted = iter(_run_tasks(executor, args.workers, _scripted, script_tasks))
        for row in rows:
            row["runs"].update({arm: next(scripted) for arm in arms if arm in SCRIPTED})
    finally:
        if executor is not None:
            executor.shutdown()

    timing, invalid_rate = None, None
    with decision_path.open("w") as log:
        if any(arm in MODEL_ARMS for arm in arms):
            if args.fake:
                generator = FakeGenerator()
            else:
                if args.four_bit:
                    from .llm4 import FourBitFloorModel as FloorModel
                else:
                    from .llm import FloorModel
                generator = FloorModel(args.model) if args.model else FloorModel()
            replies = _Replies(generator)
            if "llm3b" in arms:
                runs = _model_rollouts(cases, "llm3b", replies, log)
                for row, run in zip(rows, runs):
                    row["runs"]["llm3b"] = run
                invalid_rate = _decision_summary(runs)["invalid_line_rate"]
                if invalid_rate is not None and invalid_rate > 0.05 and "llm3b_repaired" not in arms:
                    arms.append("llm3b_repaired")
            if "llm3b_repaired" in arms:
                runs = _model_rollouts(cases, "llm3b_repaired", replies, log)
                for row, run in zip(rows, runs):
                    row["runs"]["llm3b_repaired"] = run
            timing = replies.stats()

    cells, fire, verdict = _summarize(rows, arms)
    repair_gap = fire.get("balance-llm3b_repaired")
    formatting_problem = (invalid_rate is not None and invalid_rate > 0.05
                          and repair_gap is not None and repair_gap["mean_pp"] < 5)
    _print_results(cells, fire, verdict, formatting_problem, timing, args.fake)
    seconds = perf_counter() - start
    print(f"Total {seconds:.3f} s.")
    args.out.write_text(json.dumps({
        "version": 2, "model": args.model, "four_bit": args.four_bit, "fake": args.fake, "arms": arms, "rows": rows, "cells": cells,
        "fire_average": fire, "locked_verdict": verdict, "formatting_criterion_met": formatting_problem,
        "llm3b_invalid_line_rate": invalid_rate,
        "generator": timing, "seconds": seconds, "decision_log": str(decision_path),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
