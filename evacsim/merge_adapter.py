"""Merge a local floor-agent LoRA into the original Qwen bf16 weights on CPU."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from .train_floor import MODEL, _adapter_path, local_base

# Qwen's original config uses the Transformers 4 RoPE and dtype fields.
# Transformers 5 also saves a different tokenizer class and template layout.
ORIGINAL_FILES = ("config.json", "generation_config.json", "tokenizer_config.json",
                  "tokenizer.json", "vocab.json", "merges.txt")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    adapter = _adapter_path(args.adapter.resolve())
    if args.out.exists():
        parser.error("OUT_DIR must be a new path")
    base = local_base()
    config = json.loads((adapter / "adapter_config.json").read_text())
    source = config.get("base_model_name_or_path")
    if source not in (MODEL, str(base), str(base.resolve())):
        parser.error(f"The adapter must have been trained on the original {MODEL} snapshot")
    for name in ORIGINAL_FILES:
        if not (base / name).is_file():
            parser.error(f"The local base snapshot is missing {name}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(base), dtype=torch.bfloat16, device_map={"": "cpu"}, local_files_only=True,
    )
    with torch.no_grad():
        merged = PeftModel.from_pretrained(model, str(adapter), local_files_only=True)
        merged = merged.merge_and_unload(safe_merge=True)
    args.out.mkdir(parents=True)
    merged.save_pretrained(args.out)
    for name in ORIGINAL_FILES:
        copyfile(base / name, args.out / name)
    print(f"Saved merged bf16 CPU weights to {args.out}")


if __name__ == "__main__":
    main()
