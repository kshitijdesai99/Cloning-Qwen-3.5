from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open


def _iterate_shards(snapshot_dir: Path):
    index_path = snapshot_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        files = sorted({snapshot_dir / shard for shard in index["weight_map"].values()})
    else:
        files = sorted(snapshot_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors in {snapshot_dir}")
    return files


def load_full_state_dict(snapshot_dir: str | Path) -> dict[str, torch.Tensor]:
    """Load all weights (text + vision) and remap to our module layout.

    Checkpoint keys look like:  model.language_model.*, model.visual.*, mtp.*
    We target a top-level `Qwen3_5ForConditionalGeneration` with `model.{language_model, visual}`.
    `mtp.*` is dropped (multi-token-prediction auxiliary head, unused at inference).
    """
    snapshot_dir = Path(snapshot_dir)
    state: dict[str, torch.Tensor] = {}
    for path in _iterate_shards(snapshot_dir):
        with safe_open(str(path), framework="pt") as f:
            for key in f.keys():
                if key.startswith("mtp."):
                    continue
                # key already starts with "model.*" which matches our Qwen3_5ForConditionalGeneration layout
                state[key] = f.get_tensor(key)
    return state


def load_text_state_dict(snapshot_dir: str | Path) -> dict[str, torch.Tensor]:
    """Load text-only weights from Qwen3.5 safetensors shards.

    Remaps checkpoint keys (prefixed with `model.language_model.`) to our module paths
    (prefixed with `language_model.`). Drops vision and mtp weights.
    """
    snapshot_dir = Path(snapshot_dir)
    index_path = snapshot_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        weight_map = index["weight_map"]
        shards: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            shards.setdefault(shard, []).append(k)
        shard_files = {shard: snapshot_dir / shard for shard in shards}
    else:
        files = list(snapshot_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors in {snapshot_dir}")
        shards = {f.name: None for f in files}
        shard_files = {f.name: f for f in files}

    state: dict[str, torch.Tensor] = {}
    prefix = "model.language_model."
    for shard_name, path in shard_files.items():
        with safe_open(str(path), framework="pt") as f:
            for key in f.keys():
                if key.startswith("model.visual.") or key.startswith("mtp."):
                    continue
                if not key.startswith(prefix):
                    continue
                new_key = "language_model." + key[len(prefix) :]
                state[new_key] = f.get_tensor(key)
    return state
