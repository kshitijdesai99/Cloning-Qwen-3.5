"""Verify our Qwen3_5 text replica matches HF output.

Runs a short prompt through both implementations on CPU and compares last-token logits.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from qwen3_5.config import Qwen3_5Config
from qwen3_5.modeling_text import Qwen3_5ForCausalLM
from qwen3_5.weights import load_text_state_dict


def find_snapshot_dir(model_id: str, cache_dir: str) -> Path:
    repo = model_id.replace("/", "--")
    base = Path(cache_dir) / f"models--{repo}" / "snapshots"
    snaps = list(base.iterdir())
    if not snaps:
        raise FileNotFoundError(base)
    return snaps[0]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p.add_argument("--cache-dir", default="./models")
    p.add_argument("--prompt", default="Hello, how are you?")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    return p


def main() -> None:
    args = build_parser().parse_args()
    snapshot = find_snapshot_dir(args.model_id, args.cache_dir)
    cfg = Qwen3_5Config.from_json(snapshot / "config.json")

    processor = AutoProcessor.from_pretrained(args.model_id, cache_dir=args.cache_dir, trust_remote_code=True)
    inputs = processor(text=args.prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    print(f"input_ids shape: {tuple(input_ids.shape)}")

    # Our model
    ours = Qwen3_5ForCausalLM(cfg.text_config)
    state = load_text_state_dict(snapshot)
    missing, unexpected = ours.load_state_dict(state, strict=False)
    print(f"missing keys: {len(missing)}  unexpected keys: {len(unexpected)}")
    if missing:
        print("  missing examples:", missing[:5])
    if unexpected:
        print("  unexpected examples:", unexpected[:5])
    dtype = getattr(torch, args.dtype)
    ours = ours.to(dtype).eval()

    with torch.no_grad():
        our_logits = ours(input_ids)
    print(f"our last-token logits (top5): {our_logits[0, -1].float().topk(5)}")

    # HF reference
    hf = AutoModelForCausalLM.from_pretrained(
        args.model_id, cache_dir=args.cache_dir, dtype=dtype, trust_remote_code=True
    ).eval()
    with torch.no_grad():
        hf_out = hf(input_ids=input_ids)
    hf_logits = hf_out.logits
    print(f"HF last-token logits (top5): {hf_logits[0, -1].float().topk(5)}")

    diff = (our_logits.float() - hf_logits.float()).abs()
    print(f"max abs diff: {diff.max().item():.4f}  mean abs diff: {diff.mean().item():.4f}")
    our_top = our_logits[0, -1].argmax().item()
    hf_top = hf_logits[0, -1].argmax().item()
    print(f"argmax match: ours={our_top}  hf={hf_top}  {'OK' if our_top == hf_top else 'MISMATCH'}")


if __name__ == "__main__":
    main()
