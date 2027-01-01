"""Reinforcement learning for the 7B on-call overseer: try orders, simulate them, reinforce what saves people.

stakes MOMENTS OUT                                       CPU: keep moments where the order given matters
train MOMENTS OUT START [steps lr prompts samples save]  GPU, .venv-unsloth. START is an adapter or the base model
Reward: change in people saved plus earliness against keeping the floor agent's orders, averaged over futures
sampled from the visible state. No correct answer is shown. Train seeds only. Resumes from the newest checkpoint.
"""
from concurrent.futures import ProcessPoolExecutor
import gc
import json
from multiprocessing import get_context
from pathlib import Path
import pickle
from random import Random
import sys
from time import perf_counter, sleep

FUTURES = 16
MAX_NEW = 128


def prepare(call):
    from .experiments.overseer_bench import restore
    from .generator import SPLITS
    from .oncall import overseer_messages
    sim, seed, floor, prompt, choices, why, remaining = restore(call)
    if not SPLITS["train"][0] <= seed <= SPLITS["train"][-1]:
        raise ValueError("overseer training uses training buildings only")
    choices = {g: choices.get(g, "hold") for g in prompt.groups}
    return overseer_messages(sim, floor, prompt, choices, remaining, why)


def stake(call):
    """Best minus worst value among candidate orders. Does not say whether the floor agent was right."""
    from .experiments.overseer_bench import restore
    from .train_overseer import candidate_choices
    _, seed, _, prompt, choices, _, remaining = restore(call)
    keep = {g: choices.get(g, "hold") for g in prompt.groups}
    cands = [c for c in candidate_choices(prompt, keep, remaining, Random(seed)) if "hold" not in c.values()]
    gains = [m["gain"] for m in reward((call, ["\n".join(f"{g} -> {k}" for g, k in c.items()) for c in cands], 0))]
    return max(gains) - min(gains) if gains else 0.0


def stakes(moments, out, limit="2400"):
    calls = pickle.load(open(moments, "rb"))
    Random(11).shuffle(calls)
    calls = calls[:int(limit)]
    with ProcessPoolExecutor(12) as pool:
        spread = list(pool.map(stake, calls, chunksize=16))
    kept = [c for c, s in zip(calls, spread) if s > 0.25]
    pickle.dump(kept, open(out, "wb"))
    print(len(calls), "moments,", len(kept), "where orders differ by more than a quarter of a person")


def reward(task):
    """Rewards for several replies to one call. Every reply is judged on the same sampled futures."""
    import numpy as np
    from .experiments.overseer_bench import restore
    from .floor_agent import _parse_choices
    from .hazards import sample_future
    from .reward import rollout_value
    from .world import Simulator
    call, replies, draw = task
    sim, seed, floor, prompt, choices, _, _ = restore(call)
    keep = {g: choices.get(g, "hold") for g in prompt.groups}
    whole = sim.overseer_observation()
    npr = np.random.default_rng([seed, sim.round, floor, 1000 + draw])
    worlds = [Simulator.from_observation(whole, sample_future(whole, npr)) for _ in range(FUTURES)]
    known = {}

    def value(orders):
        key = tuple(sorted(orders.items()))
        if key not in known:
            known[key] = sum(rollout_value(w, floor, prompt.orders(orders)) for w in worlds) / FUTURES
        return known[key]

    people = sum(g.size for g in prompt.groups.values())
    out = []
    for text in replies:
        new, stats = _parse_choices(text, prompt)
        gain = value(keep | new) - value(keep)
        out.append({"gain": gain, "reward": 10 * gain / people - stats["missing_group"] / len(prompt.groups),
                    "changed": keep | new != keep})
    return out


def train(moments, out, start, steps="200", lr="5e-6", prompts="4", samples="8", save_every="25",
          prepare=prepare, reward=reward):
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch
    steps, prompts, samples = int(steps), int(prompts), int(samples)
    calls = pickle.load(open(moments, "rb"))
    Random(3407).shuffle(calls)
    done = sorted((int(p.parent.name.split("-")[1]), p.parent) for p in Path(out).glob("checkpoint-*/adapter_config.json"))
    first, last = done[-1] if done else (0, None)
    model, tok = FastLanguageModel.from_pretrained(str(last or start), max_seq_length=2048, load_in_4bit=True,
                                                   dtype=torch.bfloat16, use_exact_model_name=True, local_files_only=True)
    if not (Path(last or start) / "adapter_config.json").exists():
        model = FastLanguageModel.get_peft_model(
            model, r=16, lora_alpha=16, lora_dropout=0, use_gradient_checkpointing="unsloth", random_state=3407,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    tok.padding_side = "left"
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.0)
    if last:
        opt.load_state_dict(torch.load(last / "optimizer.pt", map_location="cuda"))
    print("start at step", first, "moments", len(calls), "trainable tensors", len(params), flush=True)
    with ProcessPoolExecutor(8, mp_context=get_context("spawn")) as pool:
        def attempt(step, chunk):
            began = perf_counter()
            picked = [calls[(step * prompts + i) % len(calls)] for i in range(prompts)]
            chats = list(pool.map(prepare, picked))
            torch.manual_seed(step)
            torch.cuda.reset_peak_memory_stats()
            FastLanguageModel.for_inference(model)
            heads, tails = [], []
            for chat in chats:
                head = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
                with torch.inference_mode():
                    got = []
                    while len(got) < samples:
                        n = min(chunk, samples - len(got))
                        got += model.generate(input_ids=torch.tensor([head] * n, device="cuda"),
                                              attention_mask=torch.ones(n, len(head), dtype=torch.long, device="cuda"),
                                              max_new_tokens=MAX_NEW, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                              pad_token_id=tok.pad_token_id)[:, len(head):].tolist()
                rows = []
                for row in got:
                    end = row.index(tok.eos_token_id) + 1 if tok.eos_token_id in row else len(row)
                    rows.append(row[:end])
                heads.append(head)
                tails.append(rows)
            texts = [[tok.decode(t, skip_special_tokens=True) for t in rows] for rows in tails]
            generated = perf_counter() - began
            scores = list(pool.map(reward, [(c, t, step) for c, t in zip(picked, texts)]))
            scored = perf_counter() - began - generated
            FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
            torch.cuda.empty_cache()  # generation keeps memory reserved that the backward pass needs
            used = 0
            for head, rows, marks in zip(heads, tails, scores):
                r = [m["reward"] for m in marks]
                mean = sum(r) / samples
                weights = {}  # identical replies need one pass with their weights added
                for tail, value in zip(rows, r):
                    weights[tuple(tail)] = weights.get(tuple(tail), 0.0) + value - mean
                for tail, weight in weights.items():
                    if abs(weight) < 1e-9:
                        continue  # no learning signal
                    tail = list(tail)
                    ids = torch.tensor([head + tail], device="cuda")
                    labels = torch.tensor([[-100] * len(head) + tail], device="cuda")
                    # The loss is minus the mean log probability of the reply, so this raises better than average replies.
                    (weight * model(input_ids=ids, labels=labels).loss / (prompts * samples)).backward()
                    used += 1
            return used, scores, generated, scored

        chunk = samples  # replies generated at a time; stays smaller once memory has run out
        for step in range(first, steps):
            began = perf_counter()
            for tries in range(6):
                try:
                    used, scores, generated, scored = attempt(step, chunk)
                    break
                except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
                    if "out of memory" not in str(error):
                        raise
                    used = None
                # Nothing has changed the weights yet, so drop the partial gradients and repeat the step.
                opt.zero_grad()
                gc.collect()
                torch.cuda.empty_cache()
                chunk = max(2, chunk // 2)  # Unsloth replies wrongly to a batch of one
                print("out of memory at step", step + 1, "retrying", chunk, "samples at a time", flush=True)
                sleep(10)
            if used is None:
                raise MemoryError("the GPU keeps running out of memory")
            if used:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            opt.zero_grad()
            flat = [m for marks in scores for m in marks]
            print(json.dumps({"step": step + 1, "gain": round(sum(m["gain"] for m in flat) / len(flat), 3),
                              "best_of": round(sum(max(m["gain"] for m in marks) for marks in scores) / prompts, 3),
                              "changed": round(sum(m["changed"] for m in flat) / len(flat), 3),
                              "no_signal_prompts": sum(len({round(m["reward"], 9) for m in marks}) == 1 for marks in scores),
                              "used": used, "generate_s": round(generated, 1), "score_s": round(scored, 1),
                              "seconds": round(perf_counter() - began, 1),
                              "peak_mib": torch.cuda.max_memory_allocated() // 2**20}), flush=True)
            if (step + 1) % int(save_every) == 0 or step + 1 == steps:
                part = Path(out) / "part"
                model.save_pretrained(part)
                tok.save_pretrained(part)
                torch.save(opt.state_dict(), part / "optimizer.pt")
                part.rename(Path(out) / f"checkpoint-{step + 1}")


if __name__ == "__main__":
    {"stakes": stakes, "train": train}[sys.argv[1]](*sys.argv[2:])
