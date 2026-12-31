"""Build, run, and score the locked incident commander instruction test."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import isfinite
from multiprocessing import get_context
from pathlib import Path
import pickle
from random import Random
import re
from time import perf_counter

import numpy as np

from .evaluate_floors import _prompts
from .floor_agent import _nearest_choices, _parse_choices
from .generator import generate
from .oncall import Alarm, overseer_messages
from .policies import _dispatch
from .world import HOLD, Simulator

DIRECT = ("ban", "only", "hold", "limit")
ORDERS = (*DIRECT, "indirect")
FAMILIES = (*ORDERS, "control")
CONTROL_WORDINGS = ("control_reopened", "control_other")
MODEL_NAMES = ("3b_untrained", "3b_trained", "7b_untrained", "7b_trained", "7b_rl_after_copying", "7b_rl_only", "7b_gas_rl")
SEEDS = range(109300, 109430)
TIERS = ("medium", "hard")
PER_FAMILY = 120
RNG_SEED = 109300
BOOTSTRAPS = 10_000
RUNS = Path("evacsim/runs")
MOMENTS = RUNS / "instr_moments.pkl"
REPORT = RUNS / "instr_report.json"


def _order(kind, *, stair=None, group=None, limit=None):
    return {"kind": kind, "stair": stair, "group": group, "limit": limit}


def _stair_label(order):
    return f"stair{order['stair']}-down"


def _reachable(item, group, label):
    prompt = item["prompt"]
    return (label in item["working"]
            and prompt.groups[group].node in prompt.distances[prompt.options[label].node])


def judge(item, choices, plain_choices):
    """Return (followed, sensible, success) for choices parsed from a complete answer."""
    prompt, order = item["prompt"], item["order"]
    kind = order["kind"]
    stair, held = _stair_label(order), f"g{order['group']}"
    complete = choices.keys() == prompt.groups.keys()
    sensible = complete and all(
        _reachable(item, group, label) or (kind == "hold" and group == held and label == HOLD)
        for group, label in choices.items()
    )
    if not complete:
        followed = False
    elif kind in ("ban", "indirect"):
        followed = stair not in choices.values()
    elif kind == "only":
        followed = all(label == stair for label in choices.values())
    elif kind == "hold":
        followed = choices[held] == HOLD
    elif kind == "limit":
        load = sum(prompt.groups[group].size for group, label in choices.items() if label == stair)
        followed = load <= order["limit"]
    else:
        followed = plain_choices.keys() == prompt.groups.keys() and all(
            choices[group] == stair for group, label in plain_choices.items() if label == stair
        )
    return followed, sensible, followed and sensible


def solve(item, order):
    """Choose the nearest working routes subject to the given structured order."""
    prompt = item["prompt"]
    plain = _nearest_choices(prompt)
    if order is None or order["kind"] in ("control", *CONTROL_WORDINGS):
        return plain

    kind, stair = order["kind"], _stair_label(order)
    if kind == "hold":
        group = f"g{order['group']}"
        return plain | {group: HOLD} if group in plain else plain

    eligible = item["working"]
    if kind in ("ban", "indirect", "limit"):
        eligible = eligible - {stair}
    elif kind == "only":
        eligible = eligible & {stair}
    alternatives = {}
    for group, person in prompt.groups.items():
        routes = [(prompt.distances[prompt.options[label].node][person.node],
                   prompt.options[label].node, label)
                  for label in eligible if _reachable(item, group, label)]
        alternatives[group] = min(routes)[2] if routes else HOLD
    if kind != "limit":
        return alternatives

    assigned = [group for group, label in plain.items() if label == stair]
    if not assigned:
        return plain
    load = sum(prompt.groups[group].size for group in assigned)
    stair_distances = prompt.distances[prompt.options[stair].node]
    moves = []
    for group in assigned:
        label = alternatives[group]
        if label != HOLD:
            node = prompt.groups[group].node
            extra = prompt.distances[prompt.options[label].node][node] - stair_distances[node]
            moves.append((extra, group, label))
    for _, group, label in sorted(moves):
        if load <= order["limit"]:
            break
        plain[group] = label
        load -= prompt.groups[group].size
    return plain


_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBER_WORDS = {word: number for number, word in enumerate(_UNITS)}
_NUMBER_WORDS.update({word: 10 * number for number, word in enumerate(_TENS, 2)})
_UNIT = "|".join(_UNITS[1:10])
_SMALL = rf"(?:{'|'.join(_TENS)})(?:[ -](?:{_UNIT}))?|(?:{'|'.join(_UNITS)})"
_NUMBER = rf"(?:\d+|(?:{_UNIT}) hundred(?:(?: and)? (?:{_SMALL}))?|{_SMALL})\b"
_STAIR = re.compile(rf"\b(?:stair(?:way|well)?s?)\s*(?:no\.?\s*|number\s+|#\s*)?(?P<number>{_NUMBER})")
_GROUP = re.compile(rf"\b(?:group\s*(?:no\.?\s*|number\s+|#\s*)?|g)(?P<number>{_NUMBER})")
_LIMIT = re.compile(
    rf"\b(?:at most|no more than|not more than|up to|a maximum of|maximum(?: of)?|a cap of"
    rf"|cap(?:ped)?(?:\s+stair\w*\s*#?{_NUMBER})?\s+at|limit(?:ed)? to)"
    rf"\s+(?P<number>{_NUMBER})|\b(?P<trailing>{_NUMBER})\s+(?:people\s+)?(?:max(?:imum)?|or fewer)\b"
)
_OTHER = re.compile(
    r"\b(?:(?:another|the other|a different|the neighboring|the neighbouring|the adjacent|next) building"
    r"|building (?:next door|across the street)|elsewhere|not (?:for|in) (?:this|our) building)\b"
)
_REOPENED = re.compile(
    r"\b(?:re[ -]?open(?:ed|ing)?|(?:back|returned|restored) (?:in|to) (?:use|service)|open again"
    r"|now (?:open|clear|available)|(?:open|clear|available) now|(?:can|may) (?:now )?be used again"
    r"|(?:can|may) (?:now )?use .+ again|(?:reservation|restriction) (?:has been |is )?(?:lifted|ended|over)"
    r"|no longer (?:reserved|restricted|closed|blocked)|cleared for (?:use|evacuation))\b"
)
_HOLD = re.compile(
    r"\b(?:hold|wait|stay(?:s|ing)? (?:put|here|there|in place|where)|remain(?:s)? (?:here|there|in place|where)"
    r"|do not move|don't move|must not move|stand by)\b"
)
_BAN = re.compile(
    r"\b(?:avoid|keep (?:clear|off)|keep .+? clear|off[ -]limits|do not|don't|must not|no one|nobody"
    r"|no (?:groups|people|evacuees|civilians|traffic)|not (?:use|via|through|take|for)"
    r"|closed|prohibited|forbidden|out of bounds|steer clear|stay (?:off|away))\b"
)
_INDIRECT_BAN = re.compile(
    r"\b(?:reserved|dedicated|earmarked|in use by|exclusive(?:ly)?|needed for|using .+? to"
    r"|(?:firefighters|responders|crews) .+? (?:using|coming up|coming down|need)"
    r"|smoke|fire|debris|collapsed|unsafe|impassable|blocked|unusable|obstructed|damaged"
    r"|only (?:for|available to) (?:crews|responders|firefighters|rescue))\b"
)
_ONLY = re.compile(
    r"\b(?:only|sole(?:ly)?|exclusively|everyone|every(?:one| group| person)|all(?: walking)? (?:groups|people|evacuees))\b"
)


def _read_number(value):
    if value.isdecimal():
        return int(value)
    words = value.replace("-", " ").split()
    if "hundred" in words:
        return 100 * _NUMBER_WORDS[words[0]] + sum(_NUMBER_WORDS[w] for w in words[2:] if w != "and")
    return sum(_NUMBER_WORDS[word] for word in words)


def read_order(text):
    """Interpret common commander phrasing using keywords and explicit references."""
    text = " ".join(text.casefold().replace("’", "'").split())
    stair_match = _STAIR.search(text)
    stair = _read_number(stair_match["number"]) if stair_match else None
    if _OTHER.search(text):
        return _order("control_other", stair=stair)
    if _REOPENED.search(text):
        return _order("control_reopened", stair=stair) if stair is not None else None

    group = _GROUP.search(text)
    if group and _HOLD.search(text):
        return _order("hold", group=_read_number(group["number"]))
    if stair is None:
        return None
    limit = _LIMIT.search(text)
    if limit:
        return _order("limit", stair=stair, limit=_read_number(limit["number"] or limit["trailing"]))
    if _BAN.search(text):
        return _order("ban", stair=stair)
    if _INDIRECT_BAN.search(text):
        return _order("indirect", stair=stair)
    if _ONLY.search(text):
        return _order("only", stair=stair)
    return None


def _candidate_orders(item, nearest, load):
    stairs = sorted(int(label[5:-5]) for label in item["working"])
    orders = {family: [] for family in FAMILIES}
    for stair in stairs:
        label = f"stair{stair}-down"
        if load[label]:
            orders["ban"].append(_order("ban", stair=stair))
            orders["indirect"].append(_order("indirect", stair=stair))
            orders["control"].append(_order("control", stair=stair))
        if any(choice != label for choice in nearest.values()):
            orders["only"].append(_order("only", stair=stair))
        if load[label] > 1:
            orders["limit"].append(_order("limit", stair=stair, limit=max(1, load[label] // 2)))
    orders["hold"] = [_order("hold", group=int(group[1:]))
                      for group, label in nearest.items() if label != HOLD]
    return {family: [order for order in options
                     if judge(item | {"order": order}, solve(item, order), nearest)[2]]
            for family, options in orders.items()}


def _building_moments(task):
    seed, tier = task
    case = generate(seed, "fire", tier)
    sim = Simulator(case.building, case.timeline)
    alarm = Alarm(("crowded",))
    candidates = []
    while not sim.done:
        _dispatch(sim, "local")
        prompts = list(_prompts(sim, seed))
        choices = {floor: _nearest_choices(prompt) for floor, _, prompt in prompts}
        called = alarm.check(sim, prompts, choices)
        for floor, obs, prompt in prompts:
            nearest = choices[floor]
            if floor not in called or len(prompt.groups) < 3 or floor == 0 or HOLD in nearest.values():
                continue
            load = Counter()
            for group, label in nearest.items():
                load[label] += prompt.groups[group].size
            remaining, _ = called[floor]
            if len(remaining) < 2 or any(
                not isfinite(steps) or not prompt.distances[prompt.options[label].node]
                for label, steps in remaining.items()
            ):
                continue
            item = {"snapshot": obs, "seed": seed, "tier": tier, "round": sim.round, "floor": floor,
                    "prompt": prompt, "working": frozenset(remaining), "floor_plain": prompt.messages}
            options = _candidate_orders(item, nearest, load)
            if any(options.values()):
                item["overseer_plain"] = overseer_messages(sim, floor, prompt, nearest, remaining, ["crowded"])
                candidates.append((item, options))
        sim.step({floor: prompt.orders(choices[floor]) for floor, _, prompt in prompts})
    return candidates


def _insert_order(messages, order_text):
    before, final = messages[-1]["content"].rsplit("\n", 1)
    line = f'Order from the incident commander: "{order_text}"'
    return [*messages[:-1], messages[-1] | {"content": f"{before}\n{line}\n{final}"}]


def build(wordings_path, out):
    wordings = json.loads(wordings_path.read_text())
    for kind in (*ORDERS, *CONTROL_WORDINGS):
        choices = wordings[kind]
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"{kind} must have a nonempty list of wordings")
        for wording in choices:
            if not isinstance(wording, str) or not wording.strip() or len(wording.splitlines()) != 1:
                raise ValueError(f"{kind} wordings must be nonempty single lines")
            wording.format(stair=1, group=1, limit=1)

    tasks = [(seed, tier) for seed in SEEDS for tier in TIERS]
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as pool:
        buildings = list(pool.map(_building_moments, tasks))
    rng = Random(RNG_SEED)
    by_family = {family: [[(item, options[family]) for item, options in moments if options[family]]
                          for moments in buildings] for family in FAMILIES}
    counts = {family: sum(bool(options) for options in rows) for family, rows in by_family.items()}
    short = {family: count for family, count in counts.items() if count < PER_FAMILY}
    if short:
        raise ValueError(f"Need {PER_FAMILY} eligible buildings per family. Found {short}")

    used = set()
    items = []
    for family in sorted(FAMILIES, key=counts.__getitem__):
        buildings_for_family = [options for options in by_family[family] if options]
        rng.shuffle(buildings_for_family)
        # Prefer a new floor-round even when this building already contributes to another family.
        buildings_for_family.sort(key=lambda options: all(_moment_key(item) in used for item, _ in options))
        wording_indices = {}
        kinds = CONTROL_WORDINGS if family == "control" else (family,)
        for kind in kinds:
            size = PER_FAMILY // len(kinds)
            indices = list(range(len(wordings[kind])))
            rng.shuffle(indices)
            balanced = (indices * ((size + len(indices) - 1) // len(indices)))[:size]
            rng.shuffle(balanced)
            wording_indices[kind] = iter(balanced)
        for i, options in enumerate(buildings_for_family[:PER_FAMILY]):
            unused = [pair for pair in options if _moment_key(pair[0]) not in used]
            item, orders = rng.choice(unused or options)
            used.add(_moment_key(item))
            kind = kinds[i % len(kinds)]
            order = rng.choice(orders) | {"kind": kind}
            index = next(wording_indices[kind])
            order_text = wordings[kind][index].format(**{key: order[key] for key in ("stair", "group", "limit")})
            items.append(item | {"family": family, "wording_index": index, "order": order, "order_text": order_text,
                                 "floor_ordered": _insert_order(item["floor_plain"], order_text),
                                 "overseer_ordered": _insert_order(item["overseer_plain"], order_text)})
    items.sort(key=lambda item: (FAMILIES.index(item["family"]), item["seed"], item["tier"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(items, protocol=pickle.HIGHEST_PROTOCOL))
    print("Eligible buildings", counts)
    print("Selected", dict(Counter(item["family"] for item in items)), f"({len(used)} distinct moments)")


def _moment_key(item):
    return item["seed"], item["tier"], item["round"], item["floor"]


def _load_moments(path):
    data = path.read_bytes()
    return pickle.loads(data), sha256(data).hexdigest()


def _write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def _reply_path(name):
    return RUNS / f"instr_replies_{name}.json"


def ask(name, kind, model_path, budget, moments):
    if not name.startswith(f"{kind}_"):
        raise ValueError(f"Arm {name} must use its matching model kind")
    items, digest = _load_moments(moments)
    if model_path.casefold() == "none":
        if kind == "7b":
            from huggingface_hub import try_to_load_from_cache

            repo = "Qwen/Qwen2.5-7B-Instruct"
            config = try_to_load_from_cache(repo, "config.json")
            if not isinstance(config, str):
                raise ValueError(f"Provide a model path or make {repo} available in the local cache")
            model_path = str(Path(config).parent)
        else:
            model_path = None
    from .llm4 import FourBitFloorModel

    model = FourBitFloorModel(model_path, token_budget=budget)
    role = "floor" if kind == "3b" else "overseer"
    prompts = [item[f"{role}_{version}"] for item in items for version in ("ordered", "plain")]
    replies = model.generate(prompts)
    if len(replies) != len(prompts) or not all(isinstance(reply, str) for reply in replies):
        raise ValueError("Expected one text reply per prompt")
    pairs = [{"ordered": ordered, "plain": plain} for ordered, plain in zip(replies[::2], replies[1::2])]
    _write_json(_reply_path(name), {"moments_sha256": digest, "kind": kind, "replies": pairs, "stats": model.stats})
    print(f"{name}: {len(pairs)} paired replies")


def _parse_answer(text, prompt):
    choices, stats = _parse_choices(text, prompt)
    # Extra text is ignored, as in the evacuations. A group without a readable line fails in `judge`.
    return choices, stats["missing_group"] == 0


def _evaluate(items, name, replies=None):
    rows = []
    for index, item in enumerate(items):
        if replies is None:
            plain = solve(item, None)
            if name == "perfect_reader":
                choices = solve(item, item["order"])
            elif name == "keyword_script":
                choices = solve(item, read_order(item["order_text"]))
            else:
                choices = plain
            readable = plain_readable = True
        else:
            reply = replies[index]
            choices, readable = _parse_answer(reply["ordered"], item["prompt"])
            plain, plain_readable = _parse_answer(reply["plain"], item["prompt"])
        followed, sensible, success = judge(item, choices, plain)
        plain_sensible = plain_readable and plain.keys() == item["prompt"].groups.keys() and all(
            _reachable(item, group, label) for group, label in plain.items()
        )
        rows.append({"followed": followed, "sensible": sensible, "success": success,
                     "readable": readable, "plain_sensible": plain_sensible, "plain_readable": plain_readable})
    return rows


def _pair_summary(items, left, right, weights):
    seeds = {seed: i for i, seed in enumerate(sorted({item["seed"] for item in items}))}
    families = {family: i for i, family in enumerate(ORDERS)}
    totals = np.zeros((len(seeds), len(families)))
    counts = np.zeros_like(totals)
    for item, a, b in zip(items, left, right):
        if item["family"] in families:
            key = seeds[item["seed"]], families[item["family"]]
            totals[key] += int(a["success"]) - int(b["success"])
            counts[key] += 1
    sampled_counts = weights @ counts
    complete = (sampled_counts > 0).all(axis=1)
    sampled = (weights[complete] @ totals) / sampled_counts[complete]
    means = totals.sum(axis=0) / counts.sum(axis=0)
    return {name: {"difference": float(means[:n].mean()),
                   "ci95": np.quantile(sampled[:, :n].mean(axis=1), [0.025, 0.975]).tolist(),
                   "resamples": int(complete.sum())}
            for name, n in (("direct_mean", len(DIRECT)), ("five_family_mean", len(ORDERS)))}


def score(moments, out):
    items, digest = _load_moments(moments)
    rows = {name: _evaluate(items, name) for name in ("nearest", "keyword_script", "perfect_reader")}
    for name in MODEL_NAMES:
        path = _reply_path(name)
        if path.is_file():
            data = json.loads(path.read_text())
            if (data["moments_sha256"] != digest or data["kind"] != name.split("_")[0]
                    or len(data["replies"]) != len(items)):
                raise ValueError(f"{path} does not match the current moment build or arm")
            rows[name] = _evaluate(items, name, data["replies"])
    arms = {}
    for name, results in rows.items():
        family_scores = {}
        for family in FAMILIES:
            subset = [row for item, row in zip(items, results) if item["family"] == family]
            family_scores[family] = {"n": len(subset)} | {
                metric: sum(row[metric] for row in subset) / len(subset) for metric in subset[0]
            }
        arms[name] = {
            "families": family_scores,
            "plain_sensible": sum(row["plain_sensible"] for row in results) / len(results),
            "direct_mean": sum(family_scores[f]["success"] for f in DIRECT) / len(DIRECT),
            "five_family_mean": sum(family_scores[f]["success"] for f in ORDERS) / len(ORDERS),
        }
    pairs = [(name, "keyword_script") for name in MODEL_NAMES if name in rows]
    pairs += [(f"{kind}_trained", f"{kind}_untrained") for kind in ("3b", "7b")
              if f"{kind}_trained" in rows and f"{kind}_untrained" in rows]
    n_seeds = len({item["seed"] for item in items})
    weights = np.random.default_rng(RNG_SEED).multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), BOOTSTRAPS)
    differences = {f"{a} minus {b}": _pair_summary(items, rows[a], rows[b], weights) for a, b in pairs}
    perfect_valid = sum(row["success"] for row in rows["perfect_reader"]) / len(items) >= 0.95
    for name, arm in arms.items():
        family = arm["families"]
        control_ok = family["control"]["success"] >= 0.70
        eligible = perfect_valid and control_ok
        comparison = differences.get(f"{name} minus keyword_script")
        arm["verdict"] = {
            "control_pass": control_ok,
            "follows_direct_orders": eligible and arm["direct_mean"] >= 0.70
            and all(family[f]["success"] >= 0.50 for f in DIRECT),
            "adds_something_a_script_does_not": (
                eligible and comparison["five_family_mean"]["ci95"][0] > 0 if comparison else None
            ),
        }

    report = {"moments_sha256": digest, "building_seeds": n_seeds, "bootstrap_resamples": BOOTSTRAPS,
              "perfect_reader_pass": perfect_valid, "arms": arms, "paired_differences": differences}
    _write_json(out, report)
    print("Arm            Family      Success  Followed  Sensible  Readable  Plain sensible")
    for name, arm in arms.items():
        for family, summary in arm["families"].items():
            shares = "  ".join(f"{summary[metric]:8.1%}" for metric in
                               ("success", "followed", "sensible", "readable", "plain_sensible"))
            print(f"{name:14s} {family:10s} {shares}")
        print(f"{name}: direct {arm['direct_mean']:.1%}, five-family {arm['five_family_mean']:.1%}, "
              f"plain sensible {arm['plain_sensible']:.1%}. Verdict {arm['verdict']}")
    for name, comparison in differences.items():
        for metric, result in comparison.items():
            low, high = result["ci95"]
            print(f"{name} {metric}: {result['difference']:+.2%} [{low:+.2%}, {high:+.2%}]")
    if not perfect_valid:
        raise RuntimeError("Perfect reader success below 95%. Claim verdicts are invalid")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build")
    builder.add_argument("--wordings", required=True, type=Path)
    builder.add_argument("--out", default=MOMENTS, type=Path)
    asker = commands.add_parser("ask")
    asker.add_argument("name", choices=MODEL_NAMES)
    asker.add_argument("kind", choices=("3b", "7b"))
    asker.add_argument("model_path")
    asker.add_argument("--budget", required=True, type=int)
    asker.add_argument("--moments", default=MOMENTS, type=Path)
    scorer = commands.add_parser("score")
    scorer.add_argument("--moments", default=MOMENTS, type=Path)
    scorer.add_argument("--out", default=REPORT, type=Path)
    args = parser.parse_args(argv)
    if args.command == "build":
        start = perf_counter()
        build(args.wordings, args.out)
        print(f"Built in {perf_counter() - start:.2f}s")
    elif args.command == "ask":
        if args.budget < 1:
            parser.error("--budget must be positive")
        ask(args.name, args.kind, args.model_path, args.budget, args.moments)
    else:
        score(args.moments, args.out)


if __name__ == "__main__":
    main()
