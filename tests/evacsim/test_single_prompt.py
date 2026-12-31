"""Unsloth 2026.12.17 gives wrong greedy replies for a batch of one, so a lone prompt must run as a pair."""
from collections import Counter

import torch

from evacsim.llm import FloorModel


class Tokenizer:
    pad_token_id, eos_token_id = 0, 1

    def apply_chat_template(self, chat, **_):
        return {"input_ids": [int(chat[-1]["content"])] * 3}

    def pad(self, rows, return_tensors):
        class Batch(dict):
            def to(self, _):
                return self
        return Batch(input_ids=torch.tensor(rows["input_ids"]))

    def decode(self, row, skip_special_tokens):
        return str(int(row[0]))


class Model:
    def __init__(self):
        self.sizes = []

    def generate(self, input_ids, **_):
        self.sizes.append(len(input_ids))
        return torch.cat([input_ids, input_ids[:, :1], torch.ones(len(input_ids), 1, dtype=torch.long)], 1)


def run(prompts, never_alone, budget):
    m = FloorModel.__new__(FloorModel)
    m.tokenizer, m.model, m.token_budget, m.never_alone = Tokenizer(), Model(), budget, never_alone
    m.stats = Counter()
    return m.generate([[{"role": "user", "content": str(p)}] for p in prompts]), m.model.sizes


def test_lone_prompts_run_as_pairs_and_replies_keep_their_order():
    replies, sizes = run([5, 6, 7], True, 1)
    assert replies == ["5", "6", "7"] and sizes == [2, 2, 2]
    replies, sizes = run([5, 6, 7], False, 1)
    assert replies == ["5", "6", "7"] and sizes == [1, 1, 1]


def test_larger_batches_are_left_as_they_are():
    replies, sizes = run([5, 6, 7], True, 10_000)
    assert replies == ["5", "6", "7"] and sizes == [3]
