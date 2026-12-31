"""Local chat model for floor agents, with linear weights stored in 8 bits."""
import json
import os
from pathlib import Path
import gc
import re
from time import perf_counter, sleep

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-3B-Instruct"
MAX_PROMPT_TOKENS = 3000
BLOCK = 64


class Int8Linear(nn.Module):
    """Symmetric 8-bit weights with one scale per block of inputs, expanded at each call."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.shape = linear.weight.shape
        weight = linear.weight.data.float().view(self.shape[0], -1, BLOCK)
        scale = weight.abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / 127
        self.register_buffer("weight", torch.round(weight / scale).to(torch.int8))
        self.register_buffer("scale", scale.to(linear.weight.dtype))
        self.bias = linear.bias
        self.lora = None

    def forward(self, x):
        out = F.linear(x, self.weight.to(x.dtype).mul_(self.scale).view(self.shape), self.bias)
        if self.lora is not None:
            down, up = self.lora
            out = out + F.linear(F.linear(x.float(), down), up).to(out.dtype)
        return out


def reply_limit(chat: list[dict]) -> int:
    """Room for one answer line per listed group or floor, plus some slack. Anything later is repetition."""
    return 24 + 8 * len(re.findall(r"^(?:g|[Ff]loor )\d+(?: \(|: )", chat[-1]["content"], re.M))


def shrink(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8Linear(child))
        else:
            shrink(child)


def attach_adapter(model: nn.Module, folder: Path) -> None:
    """Keep the trained LoRA beside the 8-bit weights.

    Its changes are smaller than one rounding step of the bf16 or 8-bit weights, so merging them loses most of them.
    """
    from safetensors.torch import load_file

    config = json.loads((folder / "adapter_config.json").read_text())
    if config["use_dora"] or config["use_rslora"] or config["bias"] != "none" or config["modules_to_save"]:
        raise ValueError("Only plain LoRA adapters are supported")
    scale = config["lora_alpha"] / config["r"]
    weights = load_file(folder / "adapter_model.safetensors", device="cuda")
    suffix = ".lora_A.weight"
    names = [key.removesuffix(suffix) for key in weights if key.endswith(suffix)]
    if len(weights) != 2 * len(names) or not names:
        raise ValueError("Unexpected tensors in the adapter")
    for name in names:
        layer = model.get_submodule(name.removeprefix("base_model.model."))
        if not isinstance(layer, Int8Linear):
            raise ValueError(f"{name} is not a compressed linear layer")
        layer.lora = (weights[name + suffix].float(), weights[name + ".lora_B.weight"].float() * scale)


class SplitMLP(nn.Module):
    """Run a feed-forward block a few rows at a time so long batches fit in memory."""

    def __init__(self, mlp: nn.Module, tokens: int = 6000):
        super().__init__()
        self.mlp, self.tokens = mlp, tokens

    def forward(self, x):
        rows = max(1, self.tokens // x.shape[1])
        if len(x) <= rows:
            return self.mlp(x)
        return torch.cat([self.mlp(part) for part in x.split(rows)])


class FloorModel:
    never_alone = False  # True runs a single prompt as an identical pair

    def __init__(self, name: str = MODEL, *, token_budget: int = 26_000):
        adapter = Path(name) if (Path(name) / "adapter_config.json").is_file() else None
        name = MODEL if adapter else name
        self.tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.bfloat16)
        # The output head shares the embedding matrix, so only the decoder layers are compressed.
        shrink(model.model.layers)
        self.model = model.to("cuda").eval()
        if adapter:
            attach_adapter(self.model, adapter)
        for layer in model.model.layers:
            layer.mlp = SplitMLP(layer.mlp)
        self.token_budget = token_budget
        self.stats = {"prompts": 0, "seconds": 0.0, "max_prompt_tokens": 0, "hit_length_limit": 0}

    @torch.inference_mode()
    def generate(self, messages: list[list[dict]]) -> list[str]:
        """Answer every chat greedily. A prompt is never cut: an over-long one is an error."""
        start = perf_counter()
        ids = [self.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=True,
                                                  return_dict=True)["input_ids"] for chat in messages]
        lengths = [len(row) for row in ids]
        if max(lengths, default=0) > MAX_PROMPT_TOKENS:
            raise ValueError(f"Prompt of {max(lengths)} tokens is over the {MAX_PROMPT_TOKENS} limit")
        limits = [reply_limit(chat) for chat in messages]
        replies = [""] * len(ids)
        order = sorted(range(len(ids)), key=lengths.__getitem__, reverse=True)
        budget, short = self.token_budget, 0
        while order:
            size = max(1, budget // (lengths[order[0]] + max(limits)))
            batch, order = order[:size], order[size:]
            limit = max(limits[i] for i in batch)
            rows = batch * 2 if self.never_alone and len(batch) == 1 else batch
            inputs = self.tokenizer.pad({"input_ids": [ids[i] for i in rows]}, return_tensors="pt").to("cuda")
            try:
                output = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                                             temperature=None, top_p=None, top_k=None,
                                             pad_token_id=self.tokenizer.pad_token_id)
            except torch.OutOfMemoryError:
                output = None  # leave the handler first, so the failed batch's memory can be freed
            if output is None:
                # Another program may have taken memory. Try the same prompts again in smaller batches.
                short += 1
                self.stats["out_of_memory"] = self.stats.get("out_of_memory", 0) + 1
                if short > 8:
                    raise MemoryError("the GPU keeps running out of memory, even in small batches")
                order, budget = batch + order, budget // 2
                del inputs
                gc.collect()
                torch.cuda.empty_cache()
                if size == 1:
                    sleep(20)
                continue
            new = output[:, inputs["input_ids"].shape[1]:]
            for i, row in zip(batch, new):
                ended = (row == self.tokenizer.eos_token_id).any() or (row == self.tokenizer.pad_token_id).any()
                self.stats["hit_length_limit"] += int(not ended)
                replies[i] = self.tokenizer.decode(row, skip_special_tokens=True)
        self.stats["prompts"] += len(ids)
        self.stats["seconds"] += perf_counter() - start
        self.stats["max_prompt_tokens"] = max(self.stats["max_prompt_tokens"], *lengths, 0)
        return replies
