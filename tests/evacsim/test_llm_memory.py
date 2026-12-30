import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from evacsim.llm import FloorModel  # noqa: E402


class Batch(dict):
    def to(self, _):
        return self


class Tok:
    pad_token_id, eos_token_id = 0, 1

    def apply_chat_template(self, chat, **_):
        return {"input_ids": [int(chat[-1]["content"])] * 10}

    def pad(self, x, **_):
        return Batch(input_ids=torch.tensor(x["input_ids"]))

    def decode(self, row, **_):
        return str(int(row[0]))


class Model:
    """Runs out of memory above two prompts, otherwise answers with the prompt's own number."""

    def generate(self, input_ids, **_):
        if len(input_ids) > 2:
            raise torch.OutOfMemoryError("full")
        return torch.cat([input_ids, input_ids[:, :1], torch.ones(len(input_ids), 1, dtype=torch.long)], 1)


def test_short_memory_halves_the_batch_and_keeps_every_answer_in_place():
    m = FloorModel.__new__(FloorModel)
    m.tokenizer, m.model, m.token_budget = Tok(), Model(), 1000
    m.stats = {"prompts": 0, "seconds": 0.0, "max_prompt_tokens": 0, "hit_length_limit": 0}
    asks = [[{"role": "user", "content": str(n)}] for n in range(2, 15)]
    assert m.generate(asks) == [str(n) for n in range(2, 15)]
    assert m.stats["out_of_memory"] >= 1
