"""Verify full Qwen3_5 multimodal replica: weight load + text-only + image+text."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from qwen3_5.config import Qwen3_5Config
from qwen3_5.modeling import Qwen3_5ForConditionalGeneration
from qwen3_5.weights import load_full_state_dict


def find_snapshot_dir(model_id: str, cache_dir: str) -> Path:
    base = Path(cache_dir) / f"models--{model_id.replace('/', '--')}" / "snapshots"
    return next(base.iterdir())


def make_image() -> "Image.Image":
    from PIL import Image

    img = Image.new("RGB", (224, 224))
    for y in range(224):
        for x in range(224):
            img.putpixel((x, y), ((x * 255 // 224), (y * 255 // 224), 128))
    return img


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p.add_argument("--cache-dir", default="./models")
    p.add_argument("--prompt", default="Describe this image.")
    p.add_argument("--dtype", default="float32", choices=["bfloat16", "float32"])
    p.add_argument("--image", action="store_true", help="run with an image instead of text-only")
    p.add_argument("--generate", action="store_true", help="greedy generate text")
    p.add_argument("--max-new-tokens", type=int, default=20)
    args = p.parse_args()

    dtype = getattr(torch, args.dtype)
    snapshot = find_snapshot_dir(args.model_id, args.cache_dir)
    cfg = Qwen3_5Config.from_json(snapshot / "config.json")

    processor = AutoProcessor.from_pretrained(args.model_id, cache_dir=args.cache_dir, trust_remote_code=True)

    if args.image:
        img = make_image()
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": args.prompt}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=text, images=[img], return_tensors="pt")
    else:
        inputs = processor(text=args.prompt, return_tensors="pt")

    print("input keys:", list(inputs.keys()))
    input_ids = inputs["input_ids"]
    print(f"input_ids shape: {tuple(input_ids.shape)}")

    # Our model
    ours = Qwen3_5ForConditionalGeneration(cfg)
    state = load_full_state_dict(snapshot)
    missing, unexpected = ours.load_state_dict(state, strict=False)
    print(f"missing: {len(missing)}  unexpected: {len(unexpected)}")
    if missing[:5]:
        print("  missing ex:", missing[:5])
    if unexpected[:5]:
        print("  unexpected ex:", unexpected[:5])
    ours = ours.to(dtype).eval()

    fwd_kwargs = {"input_ids": input_ids}
    for k in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
        if k in inputs:
            v = inputs[k]
            if k == "pixel_values":
                v = v.to(dtype)
            fwd_kwargs[k] = v

    with torch.no_grad():
        our_logits = ours(**fwd_kwargs)
    print(f"our logits shape: {tuple(our_logits.shape)}")
    print(f"our last-token top5: {our_logits[0, -1].float().topk(5)}")

    # HF reference
    hf = AutoModelForImageTextToText.from_pretrained(
        args.model_id, cache_dir=args.cache_dir, dtype=dtype, trust_remote_code=True
    ).eval()
    with torch.no_grad():
        hf_out = hf(**{k: v.to(dtype) if v.dtype.is_floating_point else v for k, v in inputs.items()})
    hf_logits = hf_out.logits
    print(f"HF last-token top5: {hf_logits[0, -1].float().topk(5)}")

    diff = (our_logits.float() - hf_logits.float()).abs()
    print(f"max abs diff: {diff.max().item():.4f}  mean abs diff: {diff.mean().item():.4f}")
    print(f"argmax: ours={our_logits[0, -1].argmax().item()}  hf={hf_logits[0, -1].argmax().item()}")

    if args.generate:
        import time

        print("\n=== Greedy generation (with cache) ===")
        t0 = time.time()
        gen_cached = ours.generate(
            **fwd_kwargs,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=cfg.text_config.eos_token_id,
            use_cache=True,
        )
        t_cached = time.time() - t0
        ids_cached = gen_cached[0, input_ids.shape[1]:].tolist()
        print(f"took {t_cached:.2f}s  ({len(ids_cached)} tokens)")
        print("generated text:", processor.decode(ids_cached, skip_special_tokens=True))

        print("\n=== Greedy generation (no cache) ===")
        t0 = time.time()
        gen_nocache = ours.generate(
            **fwd_kwargs,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=cfg.text_config.eos_token_id,
            use_cache=False,
        )
        t_nocache = time.time() - t0
        ids_nocache = gen_nocache[0, input_ids.shape[1]:].tolist()
        print(f"took {t_nocache:.2f}s  ({len(ids_nocache)} tokens)")
        print(f"cache speedup: {t_nocache / t_cached:.2f}x")
        print(f"outputs identical: {ids_cached == ids_nocache}")


if __name__ == "__main__":
    main()
