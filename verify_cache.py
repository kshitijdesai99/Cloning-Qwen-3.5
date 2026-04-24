"""Compare cached vs non-cached generation for correctness + speed (our model only)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoProcessor

from qwen3_5.config import Qwen3_5Config
from qwen3_5.modeling import Qwen3_5ForConditionalGeneration
from qwen3_5.weights import load_full_state_dict


def find_snapshot_dir(model_id: str, cache_dir: str) -> Path:
    base = Path(cache_dir) / f"models--{model_id.replace('/', '--')}" / "snapshots"
    return next(base.iterdir())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p.add_argument("--cache-dir", default="./models")
    p.add_argument("--prompt", default="Hello")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--max-new-tokens", type=int, default=10)
    args = p.parse_args()

    dtype = getattr(torch, args.dtype)
    snapshot = find_snapshot_dir(args.model_id, args.cache_dir)
    cfg = Qwen3_5Config.from_json(snapshot / "config.json")
    processor = AutoProcessor.from_pretrained(args.model_id, cache_dir=args.cache_dir, trust_remote_code=True)

    inputs = processor(text=args.prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    print(f"prompt tokens: {input_ids.shape[1]}")

    model = Qwen3_5ForConditionalGeneration(cfg)
    state = load_full_state_dict(snapshot)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"missing: {len(missing)}  unexpected: {len(unexpected)}")
    model = model.to(dtype).eval()

    # --- cached ---
    print(f"\n--- cached generation ({args.max_new_tokens} tokens) ---")
    t0 = time.time()
    gen_c = model.generate(
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=cfg.text_config.eos_token_id,
        use_cache=True,
    )
    t_c = time.time() - t0
    ids_c = gen_c[0, input_ids.shape[1]:].tolist()
    print(f"  {t_c:.2f}s ({args.max_new_tokens / t_c:.2f} tok/s)")
    print(f"  text: {processor.decode(ids_c, skip_special_tokens=True)!r}")

    # --- no cache ---
    print(f"\n--- no-cache generation ({args.max_new_tokens} tokens) ---")
    t0 = time.time()
    gen_nc = model.generate(
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=cfg.text_config.eos_token_id,
        use_cache=False,
    )
    t_nc = time.time() - t0
    ids_nc = gen_nc[0, input_ids.shape[1]:].tolist()
    print(f"  {t_nc:.2f}s ({args.max_new_tokens / t_nc:.2f} tok/s)")

    print(f"\noutputs identical: {ids_c == ids_nc}")
    print(f"cache speedup:    {t_nc / t_c:.2f}x")


if __name__ == "__main__":
    main()
