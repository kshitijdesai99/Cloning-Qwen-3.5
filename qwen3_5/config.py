from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Qwen3_5TextConfig:
    # Total number of unique tokens the model can recognize (size of the vocabulary).
    vocab_size: int = 248320
    # Dimension of each token's vector representation flowing through the model (a.k.a. d_model).
    hidden_size: int = 2048
    # Inner dimension of the feed-forward (MLP) block; usually larger than hidden_size.
    intermediate_size: int = 6144
    # Number of stacked transformer blocks (depth of the model).
    num_hidden_layers: int = 24
    # Number of attention "query" heads that look at the input in parallel.
    num_attention_heads: int = 8
    # Number of key/value heads (fewer than query heads = Grouped-Query Attention, saves memory).
    num_key_value_heads: int = 2
    # Size of each attention head's vector. Total attn dim = num_attention_heads * head_dim.
    head_dim: int = 256
    # Non-linear activation used inside the MLP block ("silu" = x * sigmoid(x)).
    hidden_act: str = "silu"
    # Small constant added inside RMSNorm to avoid division by zero.
    rms_norm_eps: float = 1e-6
    # Maximum sequence length (in tokens) the model supports.
    max_position_embeddings: int = 262144
    # If True, the input embedding matrix and output projection share weights (saves params).
    tie_word_embeddings: bool = True
    # Whether the attention Q/K/V/O linear layers include a bias term.
    attention_bias: bool = False
    # If True, applies a learned gate to the attention output (Qwen-specific tweak).
    attn_output_gate: bool = True
    # Per-layer attention type, e.g. "full_attention" or "linear_attention". Filled from config JSON.
    layer_types: list[str] = field(default_factory=list)
    # Pattern for hybrid attention: every Nth layer uses full attention, others use linear attention.
    full_attention_interval: int = 4
    # Kernel size of the 1D conv used inside linear-attention layers.
    linear_conv_kernel_dim: int = 4
    # Per-head dimension of keys in linear-attention layers.
    linear_key_head_dim: int = 128
    # Per-head dimension of values in linear-attention layers.
    linear_value_head_dim: int = 128
    # Number of key heads in linear-attention layers.
    linear_num_key_heads: int = 16
    # Number of value heads in linear-attention layers.
    linear_num_value_heads: int = 16
    # Settings for Rotary Position Embeddings (RoPE), e.g. base frequency and scaling.
    rope_parameters: dict[str, Any] = field(default_factory=dict)
    # Token ID that signals "end of sequence" so generation knows when to stop.
    eos_token_id: int = 248044


@dataclass
class Qwen3_5VisionConfig:
    # Number of transformer blocks in the vision encoder.
    depth: int = 24
    # Vector dimension used inside the vision encoder.
    hidden_size: int = 1024
    # Inner dimension of the vision encoder's MLP block.
    intermediate_size: int = 4096
    # Number of attention heads in the vision encoder.
    num_heads: int = 16
    # Number of input image channels (3 = RGB).
    in_channels: int = 3
    # Side length (in pixels) of each square image patch turned into a token.
    patch_size: int = 16
    # Number of consecutive video frames grouped into one temporal patch.
    temporal_patch_size: int = 2
    # Factor by which neighboring patches are merged spatially to shorten the sequence.
    spatial_merge_size: int = 2
    # Dimension of the vision features after projection (must match the text model's hidden_size).
    out_hidden_size: int = 2048
    # Maximum number of positional embeddings available for image/video patches.
    num_position_embeddings: int = 2304
    # Activation function used inside the vision MLP block.
    hidden_act: str = "gelu_pytorch_tanh"


@dataclass
class Qwen3_5Config:
    # Hyperparameters for the language (text) model.
    text_config: Qwen3_5TextConfig
    # Hyperparameters for the vision encoder.
    vision_config: Qwen3_5VisionConfig
    # Whether the top-level model ties input embeddings with the output projection.
    tie_word_embeddings: bool = True
    # Special token ID used as a placeholder where image features are inserted.
    image_token_id: int = 248056
    # Special token ID used as a placeholder where video features are inserted.
    video_token_id: int = 248057
    # Token ID marking the start of a vision (image/video) span in the input.
    vision_start_token_id: int = 248053
    # Token ID marking the end of a vision (image/video) span in the input.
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
