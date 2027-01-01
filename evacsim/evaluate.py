"""Paired seeded evaluation of scripted evacuation policies."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .generator import MIN_CEILING_PERCENT, SPLITS, TIERS, generate
from .policies import OVERSEERS, SEARCH, SIMPLE, SearchBudget, rollout
from .world import Simulator

MEASURES = ("wait", "random") + OVERSEERS + ("ceiling",)
BASELINES = tuple(policy for policy in MEASURES[:-1] if policy not in SEARCH)
COUNTS = ("assisted_saved", "injured_saved", "crews_lost", "impossible_jobs")
FIRE_TIERS = ("medium", "hard")
PASS_GAIN = 5
ALPHA = 0.05
BOOTSTRAPS = 10_000


def _run_building(generated, seed, budget, policies, continuation="rule_value"):
    building, timeline = generated.building, generated.timeline
    runs = {}
    for policy in policies:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 17481]))
        floor_policy = policy if policy in ("wait", "random") else "balance"
        overseer = "no_crews" if floor_policy != "balance" else policy
        runs[policy] = rollout(Simulator(building, timeline), overseer, rng, budget, floor_policy,
                               continuation=continuation)
        if runs[policy]["saved"] > generated.ceiling_saved:
            raise AssertionError(f"{seed}: {policy} exceeded ceiling")
    return runs


def _row(generated, seed, budget):
    building = generated.building
    return {"seed": seed, "layout_hash": building.layout_hash, "total": len(building.people),
            "ceiling": generated.ceiling_saved, "runs": _run_building(generated, seed, budget, BASELINES),
            "rejection_counts": generated.rejection_counts}


def _pair(task):
    seed, hazard, tier, budget = task
    raw = generate(seed, hazard, tier, skip_ceiling_filter=True)
    filtered = (raw if 100 * raw.ceiling_saved >= MIN_CEILING_PERCENT * len(raw.building.people)
                else generate(seed, hazard, tier))
    raw_row = _row(raw, seed, budget)
    filtered_row = raw_row if filtered is raw else _row(filtered, seed, budget)
    return filtered_row, raw_row, filtered, raw


def _search_pair(task):
    filtered, raw, seed, budget, continuation = task
    search = _run_building(filtered, seed, budget, SEARCH, continuation)
    return search, search if filtered is raw else _run_building(raw, seed, budget, SEARCH, continuation)


def _run_tasks(executor, workers, fn, tasks):
    if executor is None:
        return list(map(fn, tasks))
    # The parent runs one share, keeping the total process count at --workers.
    parent = tasks[::workers]
    pending = executor.map(fn, [task for i, task in enumerate(tasks) if i % workers])
    parent_results = iter(map(fn, parent))
    return [next(parent_results if i % workers == 0 else pending) for i in range(len(tasks))]


def _rates(rows, measures=MEASURES):
    return {
        measure: np.array([
            100 * (row[measure] if measure == "ceiling" else row["runs"][measure]["saved"]) / row["total"]
            for row in rows
        ])
        for measure in measures
    }


def _difference(values: np.ndarray, draws: np.ndarray, cells: int) -> dict:
    mean = float(values.mean())
    means = values[draws].mean(axis=1)
    return {
        "mean_pp": mean,
        "ci95_pp": np.quantile(means, [0.025, 0.975]).tolist(),
        "simultaneous_ci95_pp": np.quantile(means, [0.025 / cells, 1 - 0.025 / cells]).tolist(),
        "simultaneous_lower95_pp": float(np.quantile(means, ALPHA / cells)),
        "p_one_sided": float((1 + np.count_nonzero(means - mean >= mean)) / (1 + len(means))),
    }


def _summary(rows, best_simple):
    rates = _rates(rows)
    rng = np.random.default_rng(1046)
    draws = rng.integers(len(rows), size=(BOOTSTRAPS, len(rows)))
    pairs = {"fair-best-simple": ("fair", best_simple),
             "clairvoyant-fair": ("clairvoyant", "fair"),
             "best-simple-local": (best_simple, "local")}
    illegal = {policy: Counter() for policy in MEASURES[:-1]}
    counts = {policy: Counter(dict.fromkeys(COUNTS, 0)) for policy in MEASURES[:-1]}
    rejected = Counter()
    for row in rows:
        rejected.update(row["rejection_counts"])
        for policy, result in row["runs"].items():
            illegal[policy].update(result["illegal"])
            counts[policy].update({key: result[key] for key in COUNTS})
    return {
        "means_percent": {p: float(values.mean()) for p, values in rates.items()},
        "paired_differences": {name: _difference(rates[a] - rates[b], draws, len(FIRE_TIERS))
                               for name, (a, b) in pairs.items()},
        "counts": {policy: dict(count) for policy, count in counts.items()},
        "illegal": {policy: dict(count) for policy, count in illegal.items()},
        "rejection_counts": dict(rejected),
        "rejection_rate": rejected.total() / (len(rows) + rejected.total()),
    }


def _holm(cells):
    for branch in ("filtered", "unfiltered"):
        summaries = [cell[branch] for cell in cells
                     if cell["hazard"] == "fire" and cell["tier"] in FIRE_TIERS]
        if len(summaries) != len(FIRE_TIERS):
            continue
        estimates = [summary["paired_differences"]["fair-best-simple"] for summary in summaries]
        adjusted = 0.0
        for rank, estimate in enumerate(sorted(estimates, key=lambda e: e["p_one_sided"])):
            adjusted = max(adjusted, min(1.0, (len(estimates) - rank) * estimate["p_one_sided"]))
            estimate["holm_p"] = adjusted


def _locked_pass(cells, split):
    gates = {}
    for cell in cells:
        if cell["hazard"] == "fire" and cell["tier"] in FIRE_TIERS:
            estimate = cell["filtered"]["paired_differences"]["fair-best-simple"]
            gates[cell["tier"]] = (
                estimate["mean_pp"] >= PASS_GAIN and estimate.get("holm_p", 1) <= ALPHA
                and estimate["simultaneous_lower95_pp"] > 0
            )
    passed = all(gates.values()) if split == "test" and len(gates) == len(FIRE_TIERS) else None
    return {"passed": passed, "cell_thresholds_met": gates, "minimum_gain_pp": PASS_GAIN,
            "alpha": ALPHA, "simultaneous_bounds": "one-sided Bonferroni over the two fire cells"}


def _print_cell(cell):
    print(f'\n{cell["hazard"]}/{cell["tier"]} ({cell["seconds"]:.3f} s)')
    print("  policy             saved%  assisted  injured  crews lost  impossible jobs")
    for branch in ("filtered", "unfiltered"):
        summary = cell[branch]
        print(f"  {branch}")
        for policy, value in summary["means_percent"].items():
            counts = summary["counts"].get(policy, dict.fromkeys(COUNTS, "-"))
            numbers = "  ".join(f"{counts[key]:>8}" for key in COUNTS)
            print(f"    {policy:<17} {value:6.2f}  {numbers}")
        illegal = sum(sum(counts.values()) for counts in summary["illegal"].values())
        print(f'    rejected={summary["rejection_rate"]:.2%} {summary["rejection_counts"]} illegal={illegal}')
        for name, estimate in summary["paired_differences"].items():
            low, high = estimate["ci95_pp"]
            print(f'    {name} {estimate["mean_pp"]:+.2f} pp [{low:+.2f}, {high:+.2f}]')
            if "holm_p" in estimate:
                print(f'      Holm p={estimate["holm_p"]:.4f}, '
                      f'simultaneous 95% lower bound={estimate["simultaneous_lower95_pp"]:+.2f} pp')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--hazards", nargs="+", choices=("fire", "flood"), default=["fire", "flood"])
    parser.add_argument("--tiers", nargs="+", choices=TIERS, default=["medium", "hard"])
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--dev-results", type=Path, help="Dev JSON used to freeze best simple for test")
    parser.add_argument("--candidates", type=int, default=SearchBudget.candidates)
    parser.add_argument("--futures", type=int, default=SearchBudget.futures)
    parser.add_argument("--search-rounds", type=int, help="Legacy option. V1 always searches to episode end.")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("--split test requires --final")
    if not 1 <= args.workers <= 8 or not 1 <= args.n <= len(SPLITS[args.split]):
        parser.error("Choose 1–8 workers and a sample size within the split")
    if len(set(args.hazards)) != len(args.hazards) or len(set(args.tiers)) != len(args.tiers):
        parser.error("Hazards and tiers must be unique")
    try:
        budget = SearchBudget(args.candidates, args.futures, args.search_rounds)
    except ValueError as error:
        parser.error(str(error))
    prior_hashes = set()
    best = {}
    if args.split == "test":
        if args.n < 150 or args.dev_results is None:
            parser.error("Final test requires --n of at least 150 and --dev-results")
        if (budget.candidates, budget.futures) != (SearchBudget.candidates, SearchBudget.futures):
            parser.error("Final test requires 24 candidates and four futures")
        try:
            dev = json.loads(args.dev_results.read_text())
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if (dev.get("version") != 1 or dev.get("split") != "dev"
                or any(dev.get("best_simple", {}).get(hazard) not in SIMPLE for hazard in args.hazards)):
            parser.error("--dev-results must contain dev results for all requested hazards")
        best = dev["best_simple"]
        prior_hashes = {row["layout_hash"] for cell in dev["cells"]
                        for branch in ("filtered_rows", "unfiltered_rows") for row in cell[branch]}

    started = perf_counter()
    cells = []
    cases = []
    seen_hashes = {}
    executor = ProcessPoolExecutor(max_workers=args.workers - 1) if args.workers > 1 else None
    try:
        for hazard in args.hazards:
            for tier in args.tiers:
                cell_start = perf_counter()
                tasks = [(seed, hazard, tier, budget) for seed in SPLITS[args.split][:args.n]]
                pairs = _run_tasks(executor, args.workers, _pair, tasks)
                filtered, unfiltered, accepted_cases, raw_cases = map(list, zip(*pairs))
                for row in filtered + unfiltered:
                    key = row["layout_hash"]
                    owner = (tier, row["seed"])
                    if key in prior_hashes or (key in seen_hashes and seen_hashes[key] != owner):
                        raise RuntimeError(f"Duplicate layout at {hazard}/{tier} seed {row['seed']}")
                    seen_hashes[key] = owner
                seconds = perf_counter() - cell_start
                cells.append({"hazard": hazard, "tier": tier, "seconds": seconds,
                              "filtered_rows": filtered, "unfiltered_rows": unfiltered})
                cases.append(list(zip(accepted_cases, raw_cases)))
                print(f"Completed baselines {hazard}/{tier}, {args.n} paired seeds in {seconds:.3f} s", flush=True)
        if not best:
            for hazard in args.hazards:
                rates = [_rates(cell["filtered_rows"], SIMPLE) for cell in cells if cell["hazard"] == hazard]
                best[hazard] = max(SIMPLE, key=lambda policy: sum(r[policy].mean() for r in rates))
        for cell, paired_cases in zip(cells, cases):
            cell_start = perf_counter()
            hazard, tier = cell["hazard"], cell["tier"]
            rows = zip(cell["filtered_rows"], cell["unfiltered_rows"])
            tasks = [(filtered, raw, row["seed"], budget, best[hazard])
                     for (filtered, raw), row in zip(paired_cases, cell["filtered_rows"])]
            for (filtered_row, raw_row), (filtered_run, raw_run) in zip(
                rows, _run_tasks(executor, args.workers, _search_pair, tasks)
            ):
                filtered_row["runs"].update(filtered_run)
                raw_row["runs"].update(raw_run)
            cell["seconds"] += perf_counter() - cell_start
            for branch in ("filtered", "unfiltered"):
                cell[branch] = _summary(cell[f"{branch}_rows"], best[hazard])
            print(f'Completed {hazard}/{tier}, {args.n} paired seeds in {cell["seconds"]:.3f} s', flush=True)
    finally:
        if executor is not None:
            executor.shutdown()

    _holm(cells)
    for cell in cells:
        _print_cell(cell)
    locked = _locked_pass(cells, args.split)
    seconds = perf_counter() - started
    print(f"\nBest simple {best}. Total {seconds:.3f} s.")
    if locked["passed"] is None:
        print("Locked pass test pending both fire cells on the final split.")
    else:
        print("Locked pass test " + ("passed." if locked["passed"] else "failed."))
    args.out.write_text(json.dumps(
        {"version": 1, "split": args.split, "n": args.n, "best_simple": best, "seconds": seconds,
         "search_budget": {"candidates": budget.candidates, "futures": budget.futures, "rounds": None},
         "locked_pass": locked, "cells": cells},
        indent=2) + "\n")


if __name__ == "__main__":
    main()
