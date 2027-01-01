"""No-model comparison: copy the first example action already printed in each floor prompt.

A trained policy should beat this rule. Same seeds, tiers, and round budgets as the held-out re-run. CPU only.
Usage: python scripts/rule_baseline.py [output_dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.fixed_suite import run_fixed_suite
from training.policy_adapter import StubPolicy

MARKER = "allowed by the action mask: "


class CopyFirstExample:
    def __init__(self) -> None:
        self._coordinator = StubPolicy(seed=0)

    def act(self, prompt, agent_id, role):
        if role == "orchestrator":
            return self._coordinator.act(prompt, agent_id, role)
        text = prompt[-1]["content"]
        action, _ = json.JSONDecoder().raw_decode(text[text.index(MARKER) + len(MARKER):])
        return json.dumps(action), []


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/fix-model-rerun/rule")
    for family, rounds in (("fire", 50), ("flood", 5), ("gas", 25)):
        episodes = run_fixed_suite(
            CopyFirstExample, label="copy_first_example", tiers=("easy",), seeds=tuple(range(9101, 9111)),
            disaster_families=(family,), max_rounds=rounds, output_dir=root / family,
        ).episodes
        means = {
            key: sum(getattr(episode, key) for episode in episodes) / len(episodes)
            for key in ("save_rate", "loss_rate", "unresolved_rate", "invalid_action_rate", "eval_score_pct")
        }
        print(family, " ".join(f"{key}={value:.3f}" for key, value in means.items()))


if __name__ == "__main__":
    main()
