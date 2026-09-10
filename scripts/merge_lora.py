#!/usr/bin/env python3
"""Merge a CARE DAPO LoRA adapter into its InternVL base checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True, help="Base or SFT InternVL checkpoint used to initialize DAPO.")
    parser.add_argument("--adapter", required=True, help="DAPO output directory containing adapter_config.json.")
    parser.add_argument("--output", required=True, help="Destination for the merged Hugging Face checkpoint.")
    parser.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float16", "float32"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adapter = Path(args.adapter)
    if not (adapter / "adapter_config.json").is_file():
        raise SystemExit(f"adapter_config.json not found under {adapter}")

    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    dtypes = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    model = AutoModel.from_pretrained(
        args.base_model,
        torch_dtype=dtypes[args.dtype],
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter), device_map="cpu")
    merged = model.merge_and_unload()
    merged._hf_peft_config_loaded = False
    merged.save_pretrained(args.output, safe_serialization=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    except (OSError, ValueError):
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer.save_pretrained(args.output)
    try:
        processor = AutoProcessor.from_pretrained(args.adapter, trust_remote_code=True)
    except (OSError, ValueError):
        processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    processor.save_pretrained(args.output)
    print(f"Merged checkpoint written to {args.output}")


if __name__ == "__main__":
    main()
