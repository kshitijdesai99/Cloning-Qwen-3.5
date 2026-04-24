from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Qwen3_5TextConfig:
    vocab_size: int = 248320
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 24
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    attn_output_gate: bool = True
    layer_types: list[str] = field(default_factory=list)
    full_attention_interval: int = 4
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    rope_parameters: dict[str, Any] = field(default_factory=dict)
    eos_token_id: int = 248044


@dataclass
class Qwen3_5VisionConfig:
    depth: int = 24
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    out_hidden_size: int = 2048
    num_position_embeddings: int = 2304
    hidden_act: str = "gelu_pytorch_tanh"


@dataclass
class Qwen3_5Config:
    text_config: Qwen3_5TextConfig
    vision_config: Qwen3_5VisionConfig
    tie_word_embeddings: bool = True
    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054

    @classmethod
    def from_json(cls, path: str | Path) -> "Qwen3_5Config":
        data = json.loads(Path(path).read_text())
        text_raw = data["text_config"]
        vision_raw = data["vision_config"]
        text_fields = {f for f in Qwen3_5TextConfig.__dataclass_fields__}
        vision_fields = {f for f in Qwen3_5VisionConfig.__dataclass_fields__}
        text = Qwen3_5TextConfig(**{k: v for k, v in text_raw.items() if k in text_fields})
        vision = Qwen3_5VisionConfig(**{k: v for k, v in vision_raw.items() if k in vision_fields})
        return cls(
            text_config=text,
            vision_config=vision,
            tie_word_embeddings=data.get("tie_word_embeddings", True),
            image_token_id=data["image_token_id"],
            video_token_id=data["video_token_id"],
            vision_start_token_id=data["vision_start_token_id"],
            vision_end_token_id=data["vision_end_token_id"],
        )
