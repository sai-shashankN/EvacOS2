"""Evaluate the 7B orchestrator over routed frozen 3B specialists.

Run with the compare subcommand for the paired four-arm evaluation.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_profiles import run_profile


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        from evaluation.coordinator_comparison import main

        main(sys.argv[2:])
    else:
        run_profile("7b-orchestrator")
