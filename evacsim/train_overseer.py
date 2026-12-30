"""Teach the 7B on-call overseer from a lookahead script. Steps: label, train.

label MOMENTS OUT    CPU: best order per saved alarm moment, judged on futures sampled from the visible state
train DATA OUT       GPU (.venv-unsloth): LoRA on the 4-bit 7B
"""
from concurrent.futures import ProcessPoolExecutor
import json
import pickle
from pathlib import Path
from random import Random
import sys
from time import perf_counter

FUTURES = 16


def candidate_choices(prompt, choices, remaining, rng):
    """Orders worth trying, as named options per group. Only options that lead toward safety, or hold."""
    from .floor_agent import _nearest_choices
    from .oncall import facts_choices
    good = [k for k, o in prompt.options.items() if o.toward_safety and not o.blocked]
    dist = lambda g, k: prompt.distances[prompt.options[k].node].get(prompt.groups[g].node)
    near, facts = _nearest_choices(prompt), facts_choices(prompt, remaining)
    out = [choices, facts, near, dict.fromkeys(prompt.groups, "hold")]
    for k in good:
        out.append({g: k if dist(g, k) is not None else c for g, c in facts.items()})
        out.append({g: min(((dist(g, x) + remaining[x], x) for x in good if x != k and dist(g, x) is not None),
                           default=(0, "hold"))[1] for g in prompt.groups})
    if len(good) > 1:
        for _ in range(8):
            out.append({g: rng.choice([x for x in good if dist(g, x) is not None] or ["hold"]) for g in prompt.groups})
    unique = []
    for c in out:
        if c not in unique:
            unique.append(c)
    return unique


def label(call):
    import numpy as np
    from .experiments.overseer_bench import restore
    from .generator import SPLITS
    from .hazards import sample_future
    from .oncall import overseer_messages
    from .reward import rollout_value
    from .world import Simulator
    sim, seed, floor, prompt, choices, why, remaining = restore(call)
    if not SPLITS["train"][0] <= seed <= SPLITS["train"][-1]:
        raise ValueError("overseer training uses training buildings only")
    choices = {g: choices.get(g, "hold") for g in prompt.groups}
    whole = sim.overseer_observation()
    npr = np.random.default_rng([seed, sim.round, floor, 7])
    worlds = [Simulator.from_observation(whole, sample_future(whole, npr)) for _ in range(FUTURES)]
    cands = candidate_choices(prompt, choices, remaining, Random(seed * 1000 + sim.round))
    gain = np.array([[rollout_value(w, floor, prompt.orders(c)) for w in worlds] for c in cands])
    gain -= gain[0].copy()
    best = int(gain.mean(1).argmax())
    if gain[best].mean() <= gain[best].std(ddof=1) / FUTURES ** .5:
        best = 0
    target = cands[best]
    return {"messages": overseer_messages(sim, floor, prompt, choices, remaining, why),
            "target": "\n".join(f"{g} -> {k}" for g, k in target.items()),
            "changed": target != choices, "gain": float(gain[best].mean()), "why": why, "seed": seed,
            "hazard": sim.timeline.hazard}


def make_labels(source, out):
    calls = pickle.load(open(source, "rb"))
    with ProcessPoolExecutor(16) as pool:
        rows = list(pool.map(label, calls, chunksize=8))
    # Most moments need no change. Keep every change and at most 1.5 times as many "keep" rows.
    changed = [r for r in rows if r["changed"]]
    keep = [r for r in rows if not r["changed"]]
    Random(5).shuffle(keep)
    print(len(rows), "labelled,", len(changed), "changed")
    rows = changed + keep[:int(1.5 * len(changed))]
    with open(out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(len(rows), "rows, changed", round(sum(r["changed"] for r in rows) / len(rows), 3),
          "mean gain", round(sum(r["gain"] for r in rows) / len(rows), 3))


def train(data, out, base, epochs="2", lr="2e-5", batch="4", save_every="250", limit="0"):
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch
    rows = [json.loads(x) for x in open(data)]
    Random(3407).shuffle(rows)
    rows = rows[:int(limit) or None]
    # Continue from the newest complete checkpoint if there is one.
    done = sorted((int(p.parent.name.split("-")[1]), p.parent) for p in Path(out).glob("checkpoint-*/adapter_config.json"))
    first, last = done[-1] if done else (0, None)
    model, tok = FastLanguageModel.from_pretrained(str(last or base), max_seq_length=2048, load_in_4bit=True, dtype=torch.bfloat16,
                                                   use_exact_model_name=True, local_files_only=True)
    if not last:
        model = FastLanguageModel.get_peft_model(
            model, r=16, lora_alpha=16, lora_dropout=0, use_gradient_checkpointing="unsloth", random_state=3407,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    examples = []
    for r in rows:
        head = tok(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
        tail = tok(r["target"] + tok.eos_token, add_special_tokens=False).input_ids
        examples.append((head, tail))
    batch, total = int(batch), int(epochs) * len(rows) // int(batch)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.0)
    if last and (last / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(last / "optimizer.pt", map_location="cuda"))
    print("start at step", first, "trainable tensors", len(params), "optimizer restored", bool(opt.state), flush=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + first + 1) / 20, max(0.05, 1 - (s + first) / total)))
    FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
    order, start, losses = [], perf_counter(), []
    for epoch in range(int(epochs)):
        idx = list(range(len(rows)))
        Random(epoch).shuffle(idx)
        order += idx
    for step in range(first, total):
        for i in order[step * batch:(step + 1) * batch]:
            head, tail = examples[i]
            ids = torch.tensor([head + tail], device="cuda")
            labels = torch.tensor([[-100] * len(head) + tail], device="cuda")
            loss = model(input_ids=ids, labels=labels).loss
            (loss / batch).backward()
            losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        if (step + 1) % 10 == 0:
            print("step", step + 1, "of", total, "loss", round(sum(losses[-40:]) / len(losses[-40:]), 4),
                  round(perf_counter() - start), "s peak MiB", torch.cuda.max_memory_allocated() // 2**20, flush=True)
        if (step + 1) % int(save_every) == 0 or step + 1 == total:
            folder = Path(f"{out}/checkpoint-{step + 1}")
            part = Path(f"{out}/part")
            model.save_pretrained(part)
            tok.save_pretrained(part)
            torch.save(opt.state_dict(), part / "optimizer.pt")
            part.rename(folder)  # a crash while saving leaves no half checkpoint


if __name__ == "__main__":
    {"label": make_labels, "train": train}[sys.argv[1]](*sys.argv[2:])
