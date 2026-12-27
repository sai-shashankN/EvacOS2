#!/usr/bin/env bash
# Re-run base vs trained 3B specialists on the repaired simulator (same seeds and round budgets as April 2026).
# Usage: scripts/rerun_heldout.sh          start, skipping families that already finished
#        scripts/rerun_heldout.sh --check  check everything is in place without loading a model
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=outputs/fix-model-rerun
FULL_MIB=6500  # whole model fits on the card
MIN_MIB=5500   # part of the model spills to normal memory, slower
declare -A ROUNDS=([fire]=50 [flood]=5 [gas]=25)
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1

artifact() { echo "outputs/hf_public_artifacts_refresh/floor-specialists/$1/h200-resume200-ckpt199"; }
config() { echo "$(artifact "$1")/generated.remote-unsloth-3b-$1-floor-specialist-h200-resume200-200.yaml"; }

for family in flood gas fire; do
  test -f "$(artifact "$family")/checkpoints/ckpt_199/lora_adapter/floor_agent/adapter_model.safetensors"
  test -f "$(config "$family")"
done
"$PY" - <<'PYEOF'
import torch
from huggingface_hub import snapshot_download
import peft, transformers  # noqa: F401
import evaluation.demo_bundle  # noqa: F401
assert torch.cuda.is_available(), "PyTorch cannot see the graphics card"
print("base model:", snapshot_download("Qwen/Qwen2.5-3B-Instruct", local_files_only=True))
PYEOF

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "free graphics memory: ${free} MiB (${FULL_MIB} for full speed, ${MIN_MIB} minimum)"
if [[ "${1:-}" == "--check" ]]; then echo "check passed, nothing was run"; exit 0; fi
if (( free < MIN_MIB )); then
  echo "Not enough free graphics memory. Finish or pause the other GPU jobs, then start this again." >&2
  exit 1
fi

if (( free < FULL_MIB )); then echo "Part of the model will run from normal memory, so this will be slower."; fi

mkdir -p "$OUT"
for family in flood gas fire; do
  if [[ -f "$OUT/$family/.done" ]]; then echo "$family already done"; continue; fi
  "$PY" -m evaluation.demo_bundle --baseline-policy base_model --families "$family" \
    --seeds 9101 9102 9103 9104 9105 9106 9107 9108 9109 9110 --max-rounds "${ROUNDS[$family]}" \
    --trained-checkpoint "$(artifact "$family")/checkpoints/ckpt_199" --config "$(config "$family")" \
    --output-dir "$OUT/$family" 2>&1 | tee "$OUT/$family.log"
  touch "$OUT/$family/.done"
done
"$PY" scripts/rule_baseline.py "$OUT/rule" | tee "$OUT/rule.log"
echo "Finished. Results are in $OUT"
