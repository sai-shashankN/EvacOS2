"""Train the v3 Qwen floor agent using a local GRPO or SFT dataset."""

import argparse
import json
from math import isfinite
import os
from pathlib import Path
from statistics import fmean, pstdev
from time import perf_counter

from .floor_agent import _parse_choices
from .policies import balance
from .reward import prompt_for, score
from .train_data import CELLS, load_rows

MODEL = "Qwen/Qwen2.5-3B-Instruct"
MAX_SEQUENCE = 1024
MAX_COMPLETION = 96
PROMPTS_PER_STEP = 4
GENERATIONS = 8
REPLIES_PER_STEP = PROMPTS_PER_STEP * GENERATIONS
SEED = 3407
LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def local_base():
    from huggingface_hub import try_to_load_from_cache

    config = try_to_load_from_cache(MODEL, "config.json")
    if not isinstance(config, str):
        raise ValueError(f"The original {MODEL} snapshot must be available in the local cache")
    return Path(config).parent


def prepare_rows(rows, base):
    """Validate with the original Qwen template and fast tokenizer, without torch."""
    from jinja2 import Environment
    from tokenizers import Tokenizer

    config = json.loads((base / "tokenizer_config.json").read_text())
    template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(config["chat_template"])
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    eos = config["eos_token"]
    eos_id = tokenizer.token_to_id(eos)
    if eos_id is None:
        raise ValueError("The original tokenizer is missing its end token")

    rendered = [template.render(messages=row.messages, add_generation_prompt=True) for row in rows]
    prompts = tokenizer.encode_batch(rendered, add_special_tokens=False)
    full = tokenizer.encode_batch([text + row.target + eos for text, row in zip(rendered, rows, strict=True)],
                                  add_special_tokens=False)
    examples = []
    prompt_lengths, completion_lengths = [], []
    for index, (row, prefix, sequence) in enumerate(zip(rows, prompts, full, strict=True)):
        sim = row.snapshot.clone()
        sim._routes_cache = {}
        prompt = prompt_for(sim, row.seed, row.floor)
        choices, stats = _parse_choices(row.target, prompt)
        if ((row.hazard, row.tier) not in CELLS or row.hazard != sim.timeline.hazard or row.round != sim.round
                or sim.done or row.messages != prompt.messages or row.group_ids != tuple(prompt.groups)
                or row.walking_people != sum(group.size for group in prompt.groups.values())
                or row.walking_people <= 0 or not isfinite(row.baseline) or stats["missing_group"]
                or prompt.orders(choices) != balance(sim.floor_observation(row.floor), sim._routes_cache)):
            raise ValueError(f"Row {index} does not match its simulator state or balance target")
        length = len(prefix.ids)
        ids = sequence.ids
        if length + MAX_COMPLETION > MAX_SEQUENCE or len(ids) > MAX_SEQUENCE:
            raise ValueError(f"Row {index} exceeds {MAX_SEQUENCE} tokens "
                             f"(prompt {length}, GRPO limit {MAX_COMPLETION}, SFT total {len(ids)})")
        if ids[:length] != prefix.ids or ids[-1] != eos_id:
            raise ValueError(f"Row {index} has an unexpected reply token boundary")
        examples.append({"input_ids": ids, "labels": [-100] * length + ids[length:]})
        prompt_lengths.append(length)
        completion_lengths.append(len(ids) - length)
    return examples, max(prompt_lengths), max(completion_lengths)


def verify_training_tokenizer(tokenizer, rows, examples):
    """Guard against a different template or vocabulary in an adapter directory."""
    for start in range(0, len(rows), 128):
        batch = rows[start:start + 128]
        ids = tokenizer.apply_chat_template([row.messages for row in batch],
                                            add_generation_prompt=True, tokenize=True,
                                            return_dict=True, truncation=False)["input_ids"]
        for index, prefix in enumerate(ids, start):
            example = examples[index]
            masked = example["labels"].count(-100)
            if prefix != example["input_ids"][:masked] or example["input_ids"][-1] != tokenizer.eos_token_id:
                raise ValueError(f"Training tokenizer differs from the original Qwen tokenizer at row {index}")


class StepMetrics:
    def __init__(self):
        self.rewards = []
        self.lengths = []
        self.unanswered = 0
        self.groups = 0
        self.wrong_way = 0.0

    def record(self, reward, info, groups, length):
        self.rewards.append(reward)
        self.lengths.append(length)
        self.unanswered += info["unanswered_groups"]
        self.groups += groups
        self.wrong_way += info["wrong_way_share"] * groups

    def summary(self, grpo):
        batch_size = PROMPTS_PER_STEP * (GENERATIONS if grpo else 1)
        if len(self.rewards) != batch_size:
            raise RuntimeError(f"Expected {batch_size} replies per step, got {len(self.rewards)}")
        equal_share = None
        if grpo:
            equal_share = sum(len(set(self.rewards[i:i + GENERATIONS])) == 1
                              for i in range(0, batch_size, GENERATIONS)) / PROMPTS_PER_STEP
        return {
            "mean_reward": fmean(self.rewards),
            "reward_spread": pstdev(self.rewards),
            "unanswered_share": self.unanswered / self.groups,
            "wrong_way_share": self.wrong_way / self.groups,
            "equal_reward_prompt_share": equal_share,
            "completion_length": fmean(self.lengths),
        }


def _adapter_path(path):
    config = path / "adapter_config.json"
    if not config.is_file() or not (path / "adapter_model.safetensors").is_file():
        raise ValueError(f"Expected a saved LoRA adapter in {path}")
    return path


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("grpo", "sft"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--micro-batch", type=int, choices=(1, 2, 4, 8, 16), default=4,
                        help="GRPO replies per backward pass; changes speed and memory, not the step size")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.save_every < 1 or not isfinite(args.lr) or args.lr <= 0:
        parser.error("Steps, save interval and finite learning rate must be positive")
    if args.resume and args.init_adapter:
        parser.error("--resume loads a checkpoint and cannot be combined with --init-adapter")
    if args.resume:
        checkpoints = sorted((int(path.name.removeprefix("checkpoint-")), path)
                             for path in args.out.glob("checkpoint-*")
                             if path.name.removeprefix("checkpoint-").isdigit()
                             and (path / "trainer_state.json").is_file())
        if not checkpoints:
            parser.error("--resume requires a checkpoint with trainer state in --out")
        step, args.checkpoint = checkpoints[-1]
        if step >= args.steps:
            parser.error("--steps must exceed the resumed checkpoint step")
        _adapter_path(args.checkpoint)
    else:
        args.checkpoint = None
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error("--out must be an empty directory or a new path when starting training")
    if args.init_adapter:
        _adapter_path(args.init_adapter)
    return args


def main(argv=None):
    args = _arguments(argv)
    rows = load_rows(args.data)
    if len(rows) < PROMPTS_PER_STEP:
        raise ValueError(f"Training requires at least {PROMPTS_PER_STEP} rows")
    base = local_base()
    examples, max_prompt, max_target = prepare_rows(rows, base)
    if args.dry_run:
        print(json.dumps({"arm": args.arm, "rows": len(rows), "max_prompt_tokens": max_prompt,
                          "max_target_tokens_with_eos": max_target,
                          "max_prompt_plus_completion_limit": max_prompt + MAX_COMPLETION}))
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from torch.utils.data import SequentialSampler
    from transformers import PrinterCallback, Trainer, TrainerCallback, TrainingArguments, set_seed

    grpo = args.arm == "grpo"
    metrics = StepMetrics()
    set_seed(args.seed)
    init = args.init_adapter or args.checkpoint
    model, tokenizer = FastLanguageModel.from_pretrained(
        str(init.resolve() if init else base.resolve()), max_seq_length=MAX_SEQUENCE,
        load_in_4bit=True, dtype=torch.bfloat16, use_exact_model_name=True,
        use_gradient_checkpointing="unsloth", local_files_only=True, random_state=args.seed,
    )
    if not init:
        model = FastLanguageModel.get_peft_model(
            model, r=16, lora_alpha=16, target_modules=LORA_MODULES,
            use_gradient_checkpointing="unsloth", random_state=args.seed,
        )
    verify_training_tokenizer(tokenizer, rows, examples)
    FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")

    arm = args.arm

    class StepLogger(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            nonlocal metrics
            metrics = StepMetrics()
            torch.cuda.reset_peak_memory_stats()
            self.started = perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            print(json.dumps({"step": state.global_step, "arm": arm,
                              **metrics.summary(grpo), "seconds": perf_counter() - self.started,
                              "gpu_peak_mib": torch.cuda.max_memory_allocated() / 2**20}), flush=True)

    common = dict(output_dir=str(args.out), max_steps=args.steps, learning_rate=args.lr,
                  save_steps=args.save_every, seed=args.seed, data_seed=args.seed, bf16=True,
                  per_device_train_batch_size=1, report_to=[], disable_tqdm=True,
                  logging_steps=1, dataloader_drop_last=True, remove_unused_columns=False,
                  gradient_checkpointing=False)

    # Both arms take four prompts per step and drop the same partial final batch.
    usable = len(rows) // PROMPTS_PER_STEP * PROMPTS_PER_STEP
    if grpo:
        from trl import GRPOConfig, GRPOTrainer

        def floor_reward(completions, completion_ids, row_index, **kwargs):
            rewards = []
            for completion, ids, index in zip(completions, completion_ids, row_index, strict=True):
                # A reply that runs on to the limit is scored as it stands: the parser keeps each group's first answer.
                row = rows[index]
                reward, info = score(row, completion[0]["content"])
                rewards.append(reward)
                metrics.record(reward, info, len(row.group_ids), len(ids))
            return rewards

        trainer = GRPOTrainer(
            model=model, processing_class=tokenizer, reward_funcs=floor_reward,
            train_dataset=Dataset.from_dict({"prompt": [row.messages for row in rows[:usable]],
                                             "row_index": list(range(usable))}),
            args=GRPOConfig(**{**common, "per_device_train_batch_size": args.micro_batch}, gradient_accumulation_steps=REPLIES_PER_STEP // args.micro_batch,
                            steps_per_generation=REPLIES_PER_STEP // args.micro_batch, num_generations=GENERATIONS,
                            num_iterations=1, shuffle_dataset=False, temperature=1.0, scale_rewards="none",
                            loss_type="grpo", beta=0.0, max_completion_length=MAX_COMPLETION, use_vllm=False),
            callbacks=[StepLogger()],
        )
    else:
        class SequentialTrainer(Trainer):
            def _get_train_sampler(self, train_dataset=None):
                return SequentialSampler(self.train_dataset if train_dataset is None else train_dataset)

            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                index = inputs.pop("row_index").item()
                row = rows[index]
                reward, info = score(row, row.target)
                length = sum(label != -100 for label in examples[index]["labels"])
                metrics.record(reward, info, len(row.group_ids), length)
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)

        def collate(batch):
            item, = batch
            index = item["row_index"]
            tensors = {key: torch.tensor([value], dtype=torch.long) for key, value in examples[index].items()}
            return {**tensors, "row_index": torch.tensor([index])}

        trainer = SequentialTrainer(
            model=model, processing_class=tokenizer,
            args=TrainingArguments(**common, gradient_accumulation_steps=PROMPTS_PER_STEP),
            train_dataset=Dataset.from_dict({"row_index": list(range(usable))}),
            data_collator=collate, callbacks=[StepLogger()],
        )
    trainer.remove_callback(PrinterCallback)
    trainer.train(resume_from_checkpoint=str(args.checkpoint) if args.checkpoint else None)
    trainer.save_model()


if __name__ == "__main__":
    main()
