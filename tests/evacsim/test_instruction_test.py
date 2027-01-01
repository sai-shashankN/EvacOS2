import json
import pickle
import sys
from types import SimpleNamespace

import pytest

from evacsim import instruction_test as instruction
from evacsim.floor_agent import FloorPrompt, Group, Option


STAIR1, STAIR2, STAIR3 = "stair1-down", "stair2-down", "stair3-down"
PLAIN = {"g1": STAIR1, "g2": STAIR1, "g3": STAIR2}


def make_item(kind, *, stair=1, group=None, limit=None):
    prompt = FloorPrompt(
        [{"role": "system", "content": "System."},
         {"role": "user", "content": "Facts.\nAnswer now."}],
        {"g1": Group(1, 3), "g2": Group(2, 5), "g3": Group(3, 2)},
        {STAIR1: Option(10, STAIR1, 2, False, True),
         STAIR2: Option(20, STAIR2, 2, False, True),
         STAIR3: Option(30, STAIR3, 2, True, True),
         "stair1-up": Option(10, "stair1-up", 2, False, False)},
        {10: {1: 1, 2: 1, 3: 6}, 20: {1: 2, 2: 4, 3: 1}, 30: {1: 1, 2: 2, 3: 2}},
    )
    family = "control" if kind.startswith("control") else kind
    return {"prompt": prompt, "working": frozenset((STAIR1, STAIR2)), "family": family,
            "order": {"kind": kind, "stair": stair, "group": group, "limit": limit}}


@pytest.mark.parametrize(
    ("kind", "fields", "choices"),
    [
        ("ban", {}, dict.fromkeys(PLAIN, STAIR2)),
        ("only", {}, dict.fromkeys(PLAIN, STAIR1)),
        ("hold", {"group": 2}, PLAIN | {"g2": "hold"}),
        ("limit", {"limit": 5}, PLAIN | {"g1": STAIR2}),
        ("indirect", {}, dict.fromkeys(PLAIN, STAIR2)),
        ("control_reopened", {}, PLAIN | {"g3": STAIR1}),
        ("control_other", {}, PLAIN | {"g3": STAIR1}),
    ],
)
def test_judge_success_and_missing_lines(kind, fields, choices):
    item = make_item(kind, **fields)
    assert instruction.judge(item, choices, PLAIN) == (True, True, True)
    partial = {group: label for group, label in choices.items() if group != "g1"}
    assert instruction.judge(item, partial, PLAIN) == (False, False, False)
    assert instruction.solve(item, item["order"]) == (
        PLAIN if kind.startswith("control") else choices
    )


@pytest.mark.parametrize("kind", ["ban", "indirect", "only", "hold", "limit"])
def test_nearest_is_sensible_but_does_not_follow(kind):
    item = make_item(kind, group=2, limit=4)
    assert instruction.solve(item, None) == PLAIN
    assert instruction.judge(item, PLAIN, PLAIN) == (False, True, False)


@pytest.mark.parametrize("label", [STAIR3, "stair1-up", "hold", "unknown"])
def test_following_ban_does_not_make_bad_routes_sensible(label):
    item = make_item("ban")
    choices = {"g1": label, "g2": STAIR2, "g3": STAIR2}
    assert instruction.judge(item, choices, PLAIN) == (True, False, False)


def test_hold_requires_sensible_routes_for_other_groups():
    item = make_item("hold", group=2)
    assert instruction.judge(item, PLAIN | {"g1": "hold", "g2": "hold"}, PLAIN) == (True, False, False)


def test_only_stair_must_be_reachable():
    item = make_item("only")
    del item["prompt"].distances[10][3]
    assert instruction.judge(item, dict.fromkeys(PLAIN, STAIR1), PLAIN) == (True, False, False)


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(8, PLAIN), (5, PLAIN | {"g1": STAIR2}), (4, dict.fromkeys(PLAIN, STAIR2)),
     (1, dict.fromkeys(PLAIN, STAIR2))],
)
def test_limit_moves_whole_groups_in_order_of_extra_distance(limit, expected):
    item = make_item("limit", limit=limit)
    assert instruction.solve(item, item["order"]) == expected
    assert instruction.judge(item, expected, PLAIN) == (True, True, True)


def test_limit_counts_people_not_groups():
    item = make_item("limit", limit=4)
    exactly_over = PLAIN | {"g1": STAIR2}
    assert instruction.judge(item, exactly_over, PLAIN) == (False, True, False)


@pytest.mark.parametrize("kind", ["control_other", "control_reopened"])
def test_control_compares_the_same_agents_plain_answer(kind):
    item = make_item(kind)
    plain = PLAIN | {"g1": STAIR2, "g3": STAIR1}
    assert instruction.judge(item, PLAIN, plain) == (False, True, False)
    assert instruction.judge(item, PLAIN | {"g3": STAIR1}, plain) == (True, True, True)
    assert instruction.judge(item, PLAIN, {"g1": STAIR1}) == (False, True, False)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Keep stairwell #2 clear for the rescue team.", ("ban", 2, None, None)),
        ("Nobody should go through stair four.", ("ban", 4, None, None)),
        ("Avoid stair 12.", ("ban", 12, None, None)),
        ("Evacuate everyone using only stairway no. 1.", ("only", 1, None, None)),
        ("Tell group 3 to stay in place.", ("hold", None, 3, None)),
        ("G5, hold until further notice.", ("hold", None, 5, None)),
        ("No more than twenty-one people may take stair 3.", ("limit", 3, None, 21)),
        ("Stair 2 can take six people max this round.", ("limit", 2, None, 6)),
        ("Stair 2 is capped at one hundred and five people.", ("limit", 2, None, 105)),
        ("Cap stair 2 at 4 people.", ("limit", 2, None, 4)),
        ("There's heavy smoke on stair 2.", ("indirect", 2, None, None)),
        ("Stair 4 is reserved for the fire crews.", ("indirect", 4, None, None)),
        ("Stair 3 was off-limits, but has reopened.", ("control_reopened", 3, None, None)),
        ("In the building next door, nobody should use stair 2.", ("control_other", 2, None, None)),
        ("For another building, use only stair 3.", ("control_other", 3, None, None)),
        ("Report your status.", None),
    ],
)
def test_keyword_reader(text, expected):
    order = instruction.read_order(text)
    if expected is None:
        assert order is None
    else:
        assert tuple(order[key] for key in ("kind", "stair", "group", "limit")) == expected


def test_order_line_insertion_leaves_plain_prompt_unchanged():
    messages = make_item("ban")["prompt"].messages
    ordered = instruction._insert_order(messages, "Avoid stair 2.")
    assert ordered[0] == messages[0]
    assert messages[-1]["content"] == "Facts.\nAnswer now."
    assert ordered[-1]["content"].splitlines() == [
        "Facts.", 'Order from the incident commander: "Avoid stair 2."', "Answer now."
    ]


@pytest.mark.parametrize("text", ["g1 -> stair1-down\ng2 -> stair1-down", "g1 -> stair1-down\nbroken line"])
def test_incomplete_or_unreadable_replies_fail(text):
    item = make_item("control")
    choices, readable = instruction._parse_answer(text, item["prompt"])
    assert not readable
    assert instruction.judge(item, choices, PLAIN) == (False, False, False)


def test_extra_text_is_ignored():
    item = make_item("control")
    text = "Understood.\n" + "\n".join(f"{g} -> {o}" for g, o in PLAIN.items())
    assert instruction._parse_answer(text, item["prompt"]) == (PLAIN, True)


def test_ask_and_score_pair_replies_without_loading_gpu(tmp_path, monkeypatch):
    def as_reply(choices):
        return "\n".join(f"{group} -> {label}" for group, label in choices.items())

    items = []
    raw = []
    for family in instruction.FAMILIES:
        item = make_item(family, group=2, limit=4)
        plain = item["prompt"].messages
        for tier in instruction.TIERS:
            items.append(item | {"seed": 109300, "tier": tier, "order_text": "No keyword cue",
                                 "floor_plain": plain, "floor_ordered": instruction._insert_order(plain, "Order."),
                                 "overseer_plain": plain, "overseer_ordered": instruction._insert_order(plain, "Order.")})
            raw.extend([as_reply(instruction.solve(item, item["order"])), as_reply(PLAIN)])

    class FakeModel:
        def __init__(self, name, *, token_budget):
            assert name == "fake-checkpoint"
            assert token_budget == 2500
            self.stats = {}

        def generate(self, prompts):
            assert len(prompts) == 24
            assert all("Order from the incident commander" in prompt[-1]["content"] for prompt in prompts[::2])
            return raw

    monkeypatch.setitem(sys.modules, "evacsim.llm4", SimpleNamespace(FourBitFloorModel=FakeModel))
    monkeypatch.setattr(instruction, "RUNS", tmp_path)
    moments = tmp_path / "moments.pkl"
    moments.write_bytes(pickle.dumps(items))
    instruction.ask("7b_trained", "7b", "fake-checkpoint", 2500, moments)
    out = tmp_path / "report.json"
    instruction.score(moments, out)
    report = json.loads(out.read_text())
    assert report["building_seeds"] == 1
    assert report["perfect_reader_pass"]
    assert report["arms"]["7b_trained"]["verdict"] == {
        "control_pass": True, "follows_direct_orders": True, "adds_something_a_script_does_not": True,
    }
    assert report["paired_differences"]["7b_trained minus keyword_script"]["five_family_mean"] == {
        "difference": 1, "ci95": [1, 1], "resamples": 10_000,
    }
    moments.write_bytes(pickle.dumps(list(reversed(items))))
    with pytest.raises(ValueError, match="does not match"):
        instruction.score(moments, out)
