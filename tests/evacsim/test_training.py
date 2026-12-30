import pickle
from statistics import mean

import pytest

from evacsim.floor_agent import _parse_choices
from evacsim.generator import generate
from evacsim.policies import _dispatch, _floor_actions, balance
from evacsim.reward import prompt_for, score
from evacsim.train_data import build_rows, reply_text
from evacsim.world import HOLD, Simulator


@pytest.fixture(scope="module")
def rows():
    return build_rows(prompts=126, workers=1)


def test_training_data_determinism_and_target_round_trip(rows):
    assert len(rows) == 126
    assert len({(row.hazard, row.tier) for row in rows}) == 6
    assert all(not row.snapshot._routes_cache for row in rows)
    first = build_rows(prompts=12, workers=1)
    second = build_rows(prompts=12, workers=2)
    assert [(r.seed, r.round, r.floor, r.messages, r.target, r.baseline) for r in first] == [
        (r.seed, r.round, r.floor, r.messages, r.target, r.baseline) for r in second
    ]
    for row in rows:
        sim = row.snapshot.clone()
        sim._routes_cache = {}
        prompt = prompt_for(sim, row.seed, row.floor)
        choices, stats = _parse_choices(row.target, prompt)
        assert stats["missing_group"] == 0
        assert tuple(choices) == row.group_ids
        assert prompt.messages == row.messages
        assert prompt.orders(choices) == balance(sim.floor_observation(row.floor), sim._routes_cache)
        assert score(row, row.target)[0] == 0.0
    assert all(not row.snapshot._routes_cache for row in rows)


def test_skipped_group_matches_hold(rows):
    row = next(row for row in rows if len(row.group_ids) > 1)
    _, *lines = row.target.splitlines()
    reply = "\n".join(lines)
    skipped, info = score(row, reply)
    assert info["unanswered_groups"] == 1
    assert skipped == score(row, f"{row.group_ids[0]} -> hold\n{reply}")[0]
    assert skipped == score(row, f"{row.group_ids[0]} -> bogus\n{reply}")[0]


def test_reward_deterministic_and_invariant_to_rewording(rows):
    row = rows[0]
    reply = reply_text(dict.fromkeys(row.group_ids, HOLD))
    result = score(row, reply)
    assert result == score(row, reply)
    text = "Some explanation.\n```\n" + reply.upper().replace(" -> ", ": ") + "\n```\n" + reply
    reward, info = score(row, text)
    assert reward == result[0]
    assert info["invalid_lines"] == len(row.group_ids) + 1


def test_wrong_way_scores_below_balance(rows):
    rewards = []
    for row in rows:
        sim = row.snapshot.clone()
        sim._routes_cache = {}
        prompt = prompt_for(sim, row.seed, row.floor)
        wrong = next((key for key, option in prompt.options.items() if not option.toward_safety), HOLD)
        rewards.append(score(row, reply_text(dict.fromkeys(row.group_ids, wrong)))[0])
    assert len(rewards) >= 100
    assert mean(rewards) < 0


def test_snapshot_serialization_preserves_final_result():
    case = generate(3, "flood", "hard")
    original = Simulator(case.building, case.timeline)
    for _ in range(4):
        _dispatch(original, "local")
        conditions = original.round_conditions()
        original.step(_floor_actions(original, "balance", None, *conditions), conditions=conditions)
    _dispatch(original, "local")
    snapshot = original.clone()
    snapshot._routes_cache = {}
    restored = pickle.loads(pickle.dumps(snapshot))
    start = original.round
    for sim in (original, restored):
        while not sim.done:
            if sim.round > start:
                _dispatch(sim, "local")
            conditions = sim.round_conditions()
            sim.step(_floor_actions(sim, "balance", None, *conditions), conditions=conditions)
    assert restored.result() == original.result()
    assert restored.queues == original.queues
    assert restored.crews == original.crews


@pytest.mark.parametrize("seed", [-1, 100_000, 200_000])
def test_rejects_non_train_seeds(seed):
    with pytest.raises(ValueError, match="outside the train split"):
        build_rows(prompts=1, start_seed=seed)
