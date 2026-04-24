"""Caches for fast autoregressive generation.

Qwen3.5 has a hybrid architecture, so three kinds of caches coexist:

- **KV cache** (full_attention layers): stores past `k`, `v` so a new query attends
  against the full history without recomputing K/V for past tokens.
- **Conv cache** (linear_attention layers): the causal 1D conv over the
  `q || k || v` stream needs the last `conv_kernel_size` input vectors to
  produce the next output. We store exactly that rolling window per layer.
- **Recurrent cache** (linear_attention layers): the gated-delta-net maintains
  an internal state matrix of shape `(num_v_heads, head_k_dim, head_v_dim)`
  that accumulates across tokens. We store the final state per layer.

All three are owned by a single `HybridCache` instance.
"""
from __future__ import annotations

from typing import Optional

import torch


class HybridCache:
    def __init__(self) -> None:
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.conv: dict[int, torch.Tensor] = {}
        self.recurrent: dict[int, torch.Tensor] = {}
        self._seen_tokens: int = 0
        # M-RoPE delta: during multimodal prefill, image tokens compress their
        # contribution to the text position counter. After prefill the next
        # text position = seen_tokens + rope_delta (rather than seen_tokens).
        self.rope_delta: int = 0

    # ------------------------------------------------------------------ KV

    def update_kv(
        self, layer_idx: int, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new (k, v) to this layer's KV cache and return the full history."""
        if layer_idx in self.kv:
            past_k, past_v = self.kv[layer_idx]
            key = torch.cat([past_k, key], dim=-2)
            value = torch.cat([past_v, value], dim=-2)
        self.kv[layer_idx] = (key, value)
        return key, value

    # ------------------------------------------------------------------ Linear attention

    def has_linear_state(self, layer_idx: int) -> bool:
        return layer_idx in self.recurrent

    def update_conv(self, layer_idx: int, state: torch.Tensor) -> None:
        self.conv[layer_idx] = state

    def update_recurrent(self, layer_idx: int, state: torch.Tensor) -> None:
        self.recurrent[layer_idx] = state

    # ------------------------------------------------------------------ misc

    def get_seq_length(self) -> int:
        return self._seen_tokens

    def advance(self, n: int) -> None:
        self._seen_tokens += n
