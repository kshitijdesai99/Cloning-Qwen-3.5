"""Layer-by-layer comparison between our model and HF to localize drift."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from qwen3_5.config import Qwen3_5Config
from qwen3_5.modeling_text import Qwen3_5ForCausalLM
from qwen3_5.weights import load_text_state_dict


def find_snapshot_dir(model_id: str, cache_dir: str) -> Path:
    base = Path(cache_dir) / f"models--{model_id.replace('/', '--')}" / "snapshots"
    return next(base.iterdir())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    p.add_argument("--cache-dir", default="./models")
    p.add_argument("--prompt", default="Hello")
    args = p.parse_args()

    snapshot = find_snapshot_dir(args.model_id, args.cache_dir)
    cfg = Qwen3_5Config.from_json(snapshot / "config.json")
    processor = AutoProcessor.from_pretrained(args.model_id, cache_dir=args.cache_dir, trust_remote_code=True)
    input_ids = processor(text=args.prompt, return_tensors="pt")["input_ids"]

    # Build both in fp32
    ours = Qwen3_5ForCausalLM(cfg.text_config)
    ours.load_state_dict(load_text_state_dict(snapshot), strict=False)
    ours = ours.float().eval()

    hf = AutoModelForCausalLM.from_pretrained(
        args.model_id, cache_dir=args.cache_dir, dtype=torch.float32, trust_remote_code=True
    ).float().eval()

    # Hooks
    our_outs: list[torch.Tensor] = []
    hf_outs: list[torch.Tensor] = []

    for i, layer in enumerate(ours.language_model.layers):
        layer.register_forward_hook(lambda m, inp, out, i=i: our_outs.append((i, out.detach().clone())))

    hf_text = hf.model
    for i, layer in enumerate(hf_text.layers):
        layer.register_forward_hook(lambda m, inp, out, i=i: hf_outs.append((i, out[0].detach().clone() if isinstance(out, tuple) else out.detach().clone())))

    with torch.no_grad():
        # embed compare
        our_emb = ours.language_model.embed_tokens(input_ids)
        hf_emb = hf_text.embed_tokens(input_ids)
        print(f"embed max diff: {(our_emb - hf_emb).abs().max().item():.6f}")

        _ = ours(input_ids)
        _ = hf(input_ids=input_ids)

    for (i, a), (j, b) in zip(our_outs, hf_outs):
        d = (a.float() - b.float()).abs()
        layer_type = cfg.text_config.layer_types[i]
        print(f"layer {i:2d} [{layer_type:16s}] max diff: {d.max().item():.4f}  mean: {d.mean().item():.4f}")


if __name__ == "__main__":
    main()
