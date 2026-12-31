"""The floor model on the same 4-bit base it is trained on. Run with .venv-unsloth."""
import unsloth  # noqa: F401  (must be imported before transformers)
from unsloth import FastLanguageModel

import torch

from .llm import FloorModel
from .train_floor import MAX_SEQUENCE, local_base


class FourBitFloorModel(FloorModel):
    """`name` is a trained LoRA adapter folder, or None for the untrained model."""

    # Unsloth 2026.12.17 gives wrong greedy replies when a batch holds one prompt. Pairs match plain Transformers.
    never_alone = True

    def __init__(self, name: str | None = None, *, token_budget: int = 13_000):
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            str(name or local_base()), max_seq_length=MAX_SEQUENCE, load_in_4bit=True, dtype=torch.bfloat16,
            use_exact_model_name=True, local_files_only=True)
        FastLanguageModel.for_inference(self.model)
        self.model.generation_config.max_length = None
        self.tokenizer.padding_side = "left"
        self.token_budget = token_budget
        self.stats = {"prompts": 0, "seconds": 0.0, "max_prompt_tokens": 0, "hit_length_limit": 0}
