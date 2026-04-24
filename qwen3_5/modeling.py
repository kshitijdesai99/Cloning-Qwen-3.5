"""Top-level Qwen3_5 multimodal model combining text + vision."""
from __future__ import annotations

import itertools
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache import HybridCache
from .config import Qwen3_5Config, Qwen3_5TextConfig
from .modeling_text import (
    Qwen3_5MRoPE,
    RMSNormZeroCentered,
    Qwen3_5DecoderLayer,
)
from .modeling_vision import Qwen3_5VisionModel


# -----------------------------------------------------------------------------
# Text model variant that accepts 3D position_ids and inputs_embeds
# -----------------------------------------------------------------------------


class Qwen3_5TextModelMM(nn.Module):
    """Text transformer that can accept pre-computed embeds and 3D position_ids (M-RoPE)."""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3_5DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNormZeroCentered(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5MRoPE(config)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache: Optional[HybridCache] = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        bsz, seq, _ = inputs_embeds.shape

        past_len = cache.get_seq_length() if cache is not None else 0
        rope_delta = cache.rope_delta if cache is not None else 0

        if position_ids is None:
            pos = torch.arange(past_len, past_len + seq, device=inputs_embeds.device) + rope_delta
            position_ids = pos.view(1, 1, -1).expand(3, bsz, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, -1, -1)

        cos, sin = self.rotary_emb(inputs_embeds, position_ids)

        if seq > 1:
            mask = torch.full((seq, seq), float("-inf"), device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            mask = torch.triu(mask, diagonal=1)
            causal_mask = mask[None, None, :, :]
        else:
            causal_mask = None

        h = inputs_embeds
        for layer in self.layers:
            h = layer(h, position_embeddings=(cos, sin), attention_mask=causal_mask, cache=cache)
        if cache is not None:
            cache.advance(seq)
        return self.norm(h)


# -----------------------------------------------------------------------------
# Full multimodal model
# -----------------------------------------------------------------------------


class Qwen3_5Model(nn.Module):
    """Container: visual + language_model (matches HF key layout)."""

    def __init__(self, config: Qwen3_5Config):
        super().__init__()
        self.config = config
        self.visual = Qwen3_5VisionModel(config.vision_config)
        self.language_model = Qwen3_5TextModelMM(config.text_config)

    def get_vision_position_ids(
        self,
        start_position: int,
        grid_thw: torch.Tensor,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: int = 1,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        llm_t = grid_thw[0].item() // temp_merge_size
        llm_h = grid_thw[1].item() // spatial_merge_size
        llm_w = grid_thw[2].item() // spatial_merge_size
        pos_t = torch.arange(llm_t, device=device) * time_interval
        pos_w = torch.arange(llm_w, device=device) + start_position
        pos_h = torch.arange(llm_h, device=device) + start_position
        pos_w = pos_w.repeat(llm_h * llm_t)
        pos_h = pos_h.repeat_interleave(llm_w).repeat(llm_t)
        pos_t = pos_t.repeat_interleave(llm_h * llm_w) + start_position
        return torch.stack([pos_t, pos_h, pos_w], dim=0)

    def get_rope_index(
        self,
        input_ids: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        deltas = []
        position_ids = torch.zeros(
            3, input_ids.shape[0], input_ids.shape[1], dtype=input_ids.dtype, device=input_ids.device
        )
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }

        for b, cur_ids in enumerate(input_ids):
            cur_type = mm_token_type_ids[b]
            if attention_mask is not None:
                cur_ids = cur_ids[attention_mask[b].bool()]
                cur_type = cur_type[attention_mask[b].bool()]
            groups = []
            for key, group in itertools.groupby(enumerate(cur_type.tolist()), lambda x: x[1]):
                g = list(group)
                groups.append((key, g[0][0], g[-1][0] + 1))

            cur_pos = 0
            parts = []
            for modality, s, e in groups:
                if modality == 0:
                    L = e - s
                    parts.append(torch.arange(L, device=input_ids.device).view(1, -1).expand(3, -1) + cur_pos)
                    cur_pos += L
                else:
                    grid_thw = next(grid_iters[modality])
                    vpos = self.get_vision_position_ids(
                        cur_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device
                    )
                    parts.append(vpos)
                    cur_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size
            llm_pos = torch.cat(parts, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, b, attention_mask[b].bool()] = llm_pos.to(position_ids.device)
            else:
                position_ids[:, b] = llm_pos.to(position_ids.device)
            deltas.append(llm_pos.max() + 1 - len(cur_ids))
        deltas_t = torch.tensor(deltas, device=input_ids.device).unsqueeze(1)
        return position_ids, deltas_t

    def get_image_features(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor
    ) -> list[torch.Tensor]:
        pixel_values = pixel_values.type(self.visual.dtype)
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size ** 2).tolist()
        return list(torch.split(image_embeds, split_sizes))

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        cache: Optional[HybridCache] = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.language_model.embed_tokens(input_ids)

        if pixel_values is not None:
            image_feats = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_feats, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_feats = self.get_image_features(pixel_values_videos, video_grid_thw)
            video_embeds = torch.cat(video_feats, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            video_mask = (input_ids == self.config.video_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if position_ids is None and mm_token_type_ids is not None and (
            image_grid_thw is not None or video_grid_thw is not None
        ):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                mm_token_type_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
            )
            if cache is not None:
                cache.rope_delta = int(rope_deltas.flatten()[0].item())

        return self.language_model(
            inputs_embeds=inputs_embeds, position_ids=position_ids, cache=cache
        )


# -----------------------------------------------------------------------------
# For causal generation (tied LM head with embed_tokens)
# -----------------------------------------------------------------------------


class Qwen3_5ForConditionalGeneration(nn.Module):
    def __init__(self, config: Qwen3_5Config):
        super().__init__()
        self.config = config
        self.model = Qwen3_5Model(config)

    def forward(self, **kwargs) -> torch.Tensor:
        hidden = self.model(**kwargs)
        logits = F.linear(hidden, self.model.language_model.embed_tokens.weight)
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        eos_token_id: Optional[int] = None,
        use_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """Greedy decoding with a persistent `HybridCache`.

        Prefill runs once on the full prompt (+ optional image/video features).
        Each subsequent step processes a **single** token and only touches the cache,
        so per-step cost is O(1) w.r.t. prompt length.
        """
        eos = eos_token_id if eos_token_id is not None else self.config.text_config.eos_token_id
        cache = HybridCache() if use_cache else None

        # Prefill pass: send the full prompt plus any multimodal inputs through.
        prefill_kwargs = {
            "input_ids": input_ids,
            "cache": cache,
        }
        for k in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw", "mm_token_type_ids", "attention_mask"):
            if k in kwargs and kwargs[k] is not None:
                prefill_kwargs[k] = kwargs[k]
        logits = self.forward(**prefill_kwargs)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)

        generated = torch.cat([input_ids, next_token], dim=1)
        if next_token.item() == eos:
            return generated

        # Step loop: feed one token at a time, reusing the cache.
        for _ in range(max_new_tokens - 1):
            if use_cache:
                logits = self.forward(input_ids=next_token, cache=cache)
            else:
                logits = self.forward(input_ids=generated)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if next_token.item() == eos:
                break
        return generated
