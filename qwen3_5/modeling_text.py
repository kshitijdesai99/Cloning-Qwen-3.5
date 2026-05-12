from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache import HybridCache
from .config import Qwen3_5TextConfig


# -----------------------------------------------------------------------------
# Norms
# -----------------------------------------------------------------------------


class RMSNormZeroCentered(nn.Module):
    """Qwen3Next-style RMSNorm: output = rsqrt(mean(x^2)+eps) * x * (1 + weight).

    weight is initialized to zeros (so identity at init).

    During forward pass activations may explode or vanish, during backward pass
    gradients may explode or vanish without it.
    Alters magnitude while preserving direction.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp = x.float()
        normed = x_fp * torch.rsqrt(x_fp.pow(2).mean(-1, keepdim=True) + self.eps)
        out = normed * (1.0 + self.weight.float())
        return out.to(input_dtype)


class RMSNormGated(nn.Module):
    """Used inside GatedDeltaNet. weight initialized to ones. Applies x * rsqrt then multiplies by silu(gate).
    
    controlling information flow inside recurrent style memory update.

    Each token want to do CRUD over memory 
    To determine the impact of each token over memory 
    1. normalize memory activations
    2. gate the information
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        x = self.weight * x.to(input_dtype)
        if gate is not None:
            x = x * F.silu(gate.to(torch.float32))
        return x.to(input_dtype)


# -----------------------------------------------------------------------------
# MLP (SwiGLU)
# -----------------------------------------------------------------------------


class SwiGLUMLP(nn.Module):
    """
    * Attention is communication
    * MLP is computation
    * So when we refer to bank
    * Attention tells the work bank probably refers to river bank
        MLP activate geography related features and supresses finance related features
    * Expanding to intermediate size allows the model some temporary thinking space
        where it can experiment different combination of features and later can be
        compressed
    """
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Branch 1 - content branch
        # This creates candidate features - up_proj(x)
        # Branch 2 - gate branch
        # This decides importance - silu(gate_proj(x))
        # Multiplication = filtering
        # gate * content
        # silu
        # negative - suppress
        # small positive - partial pass
        # large positive - amplify
        # Summarize the findings and use it via down projection
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# -----------------------------------------------------------------------------
# Rotary (M-RoPE, interleaved, partial)
# So we have multiple heads
# Each head we pick first few columns
# Rotate each token up to a certain extent - 10, 20, 30
# Each head has rotation frequency - like 1, 0.1, 0.01
# It's true that rotation angle may repeat but think of it as time lower frequency
# there is lower rotation angle for different heads
# This makes sure uniqueness is maintained.
# -----------------------------------------------------------------------------


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    # Creates the perpendicular vector component required for
    # rotary position embedding rotation.
    #
    # Converts:
    # [x1, x2] -> [-x2, x1]
    #
    # allowing efficient implementation of 2D rotation using
    # cosine and sine components.
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_partial(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary on the first `rotary_dim` features of q,k (shapes [..., h, s, d]).

    cos/sin shape: [bs, s, rotary_dim]. Broadcast on head dim by unsqueeze(1).

    # Applies rotary positional encoding to only the first
    # rotary_dim features of queries and keys.
    #
    # RoPE injects relative positional information by rotating
    # vector features based on token position instead of adding
    # explicit position embeddings.
    #
    # Partial rotary keeps some dimensions position-aware while
    # preserving remaining dimensions as pure semantic features.
    """
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


class Qwen3_5MRoPE(nn.Module):
    """3D multimodal rotary embedding with interleaved section layout.

    For text-only inputs with identical T/H/W positions this reduces to standard RoPE.

    # Multimodal Rotary Position Embedding (M-RoPE).
    #
    # Extends standard RoPE from 1D text positions to 3D
    # positional structure:
    #   - Time
    #   - Height
    #   - Width
    #
    # Different feature dimensions rotate at different frequencies,
    # allowing the model to capture both short-range and long-range
    # positional relationships.
    #
    # Interleaving T/H/W frequencies helps the model jointly learn
    # spatial-temporal relationships for multimodal inputs such as
    # images and videos.
    #
    # For text-only inputs, this reduces to standard RoPE.
    """

    inv_freq: torch.Tensor

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        rope = config.rope_parameters
        base = rope["rope_theta"]
        partial = rope.get("partial_rotary_factor", 1.0)
        head_dim = config.head_dim
        rotary_dim = int(head_dim * partial)
        if rotary_dim % 2 != 0:
            raise ValueError("rotary_dim must be even")
        self.rotary_dim = rotary_dim
        self.mrope_section = rope.get("mrope_section", [rotary_dim // 6] * 3)
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def apply_interleaved_mrope(self, freqs: torch.Tensor) -> torch.Tensor:
        """freqs shape: (3, bs, seq_len, rotary_dim//2). Returns (bs, seq_len, rotary_dim//2).

        Interleaves T/H/W across frequency dim using mrope_section lengths.
        """
        out = freqs[0].clone()
        for dim, offset in enumerate((1, 2), start=1):
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            out[..., idx] = freqs[dim, ..., idx]
        return out

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (3, bs, seq) or (bs, seq)
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, -1, -1)
        inv_freq = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        pos = position_ids[:, :, None, :].float()
        freqs = (inv_freq @ pos).transpose(2, 3)  # (3, bs, seq, rotary_dim//2)
        freqs = self.apply_interleaved_mrope(freqs)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


# -----------------------------------------------------------------------------
# Full attention (GQA + gate + q/k norm + partial M-RoPE)
# -----------------------------------------------------------------------------


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


class Qwen3_5Attention(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = RMSNormZeroCentered(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNormZeroCentered(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[HybridCache] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        qg = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim * 2)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(bsz, seq_len, -1)

        q = self.q_norm(q).transpose(1, 2)  # (bsz, h, seq, head_dim)
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_partial(q, k, cos, sin)

        if cache is not None:
            k, v = cache.update_kv(self.layer_idx, k, v)

        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v, self.num_key_value_groups)

        attn_weights = torch.matmul(q, k.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)

        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)


# -----------------------------------------------------------------------------
# Gated Delta Net (linear attention)
# -----------------------------------------------------------------------------


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
):
    """Port of transformers torch_chunk_gated_delta_rule.

    q,k,v: (bsz, seq, num_v_heads, head_dim)
    g,beta: (bsz, seq, num_v_heads)
    returns core_attn_out (bsz, seq, num_v_heads, head_v_dim)
    If `output_final_state=True`, also returns the final (bsz, heads, k_dim, v_dim) state.
    """
    initial_dtype = query.dtype
    if use_qk_l2norm:
        query = _l2norm(query)
        key = _l2norm(key)
    q = query.transpose(1, 2).contiguous().float()
    k = key.transpose(1, 2).contiguous().float()
    v = value.transpose(1, 2).contiguous().float()
    beta = beta.transpose(1, 2).contiguous().float()
    g = g.transpose(1, 2).contiguous().float()

    bsz, h, seq, k_dim = k.shape
    v_dim = v.shape[-1]
    pad = (chunk_size - seq % chunk_size) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad))
        g = F.pad(g, (0, pad))
    total = seq + pad
    scale = 1.0 / math.sqrt(k_dim)
    q = q * scale

    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, v, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (q, k, v, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    g = g.cumsum(dim=-1)

    mask_ut = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
    decay = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ k.transpose(-1, -2)) * decay).masked_fill(mask_ut, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    v = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    if initial_state is None:
        state = torch.zeros(bsz, h, k_dim, v_dim, device=q.device, dtype=q.dtype)
    else:
        state = initial_state.to(q.dtype)
    out = torch.zeros_like(v)
    mask_triu1 = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(total // chunk_size):
        q_i, k_i, v_i = q[:, :, i], k[:, :, i], v[:, :, i]
        a = (q_i @ k_i.transpose(-1, -2)) * decay[:, :, i]
        a = a.masked_fill(mask_triu1, 0)
        v_prime = k_cumdecay[:, :, i] @ state
        v_new = v_i - v_prime
        inter = (q_i * g[:, :, i, :, None].exp()) @ state
        out[:, :, i] = inter + a @ v_new
        state = state * g[:, :, i, -1, None, None].exp() + (
            k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]
        ).transpose(-1, -2) @ v_new

    out = out.reshape(bsz, h, total, v_dim)[:, :, :seq]
    out = out.transpose(1, 2).contiguous().to(initial_dtype)
    if output_final_state:
        return out, state
    return out


def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-by-token recurrent update. Used for single-step generation.

    q,k,v: (bsz, seq, heads, d)      g,beta: (bsz, seq, heads)
    initial_state: (bsz, heads, k_d, v_d) or None
    returns (out, final_state).
    """
    initial_dtype = query.dtype
    if use_qk_l2norm:
        query = _l2norm(query)
        key = _l2norm(key)
    q = query.transpose(1, 2).contiguous().float()
    k = key.transpose(1, 2).contiguous().float()
    v = value.transpose(1, 2).contiguous().float()
    beta = beta.transpose(1, 2).contiguous().float()
    g = g.transpose(1, 2).contiguous().float()
    bsz, h, seq, k_d = k.shape
    v_d = v.shape[-1]
    scale = 1.0 / math.sqrt(k_d)
    q = q * scale

    if initial_state is None:
        state = torch.zeros(bsz, h, k_d, v_d, device=q.device, dtype=q.dtype)
    else:
        state = initial_state.to(q.dtype)

    out = torch.zeros(bsz, h, seq, v_d, device=q.device, dtype=q.dtype)
    for t in range(seq):
        q_t, k_t, v_t = q[:, :, t], k[:, :, t], v[:, :, t]
        g_t = g[:, :, t].exp().unsqueeze(-1).unsqueeze(-1)  # (bsz, h, 1, 1)
        beta_t = beta[:, :, t].unsqueeze(-1)                # (bsz, h, 1)

        state = state * g_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)    # (bsz, h, v_d)
        delta = (v_t - kv_mem) * beta_t                      # (bsz, h, v_d)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, t] = (state * q_t.unsqueeze(-1)).sum(dim=-2)

    return out.transpose(1, 2).contiguous().to(initial_dtype), state


class Qwen3_5GatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_kernel = config.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel,
            groups=self.conv_dim,
            padding=self.conv_kernel - 1,
        )
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads))
        self.norm = RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, cache: Optional[HybridCache] = None) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        use_step = (
            cache is not None
            and cache.has_linear_state(self.layer_idx)
            and seq_len == 1
        )

        mixed_qkv = self.in_proj_qkv(hidden_states)  # (bsz, seq, conv_dim)
        z = self.in_proj_z(hidden_states).reshape(bsz, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        mixed_qkv = mixed_qkv.transpose(1, 2)  # (bsz, conv_dim, seq)

        if use_step:
            # Single-step causal conv: prepend cached last `conv_kernel` inputs, convolve, output last element.
            conv_state = cache.conv[self.layer_idx]                      # (bsz, conv_dim, conv_kernel)
            full = torch.cat([conv_state, mixed_qkv], dim=-1)            # (bsz, conv_dim, conv_kernel + 1)
            new_state = full[:, :, -self.conv_kernel:].contiguous()
            # conv1d weight shape: (conv_dim, 1, conv_kernel); groups=conv_dim
            conv_out = F.conv1d(full, self.conv1d.weight, groups=self.conv_dim)
            mixed_qkv = F.silu(conv_out[:, :, -1:])
            cache.update_conv(self.layer_idx, new_state)
        else:
            if cache is not None:
                # Prefill: save last `conv_kernel` inputs (left-pad with zeros if seq < kernel).
                pad_left = self.conv_kernel - seq_len
                conv_state = F.pad(mixed_qkv, (pad_left, 0))             # (bsz, conv_dim, conv_kernel)
                cache.update_conv(self.layer_idx, conv_state)
            conv_out = self.conv1d(mixed_qkv)[:, :, :seq_len]
            mixed_qkv = F.silu(conv_out)

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(bsz, seq_len, -1, self.head_k_dim)
        key = key.reshape(bsz, seq_len, -1, self.head_k_dim)
        value = value.reshape(bsz, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        if self.num_v_heads // self.num_k_heads > 1:
            rep = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)

        if use_step:
            recurrent_state = cache.recurrent[self.layer_idx]
            core_out, new_state = torch_recurrent_gated_delta_rule(
                query, key, value, g, beta, initial_state=recurrent_state, use_qk_l2norm=True
            )
            cache.update_recurrent(self.layer_idx, new_state)
        elif cache is not None:
            core_out, last_state = torch_chunk_gated_delta_rule(
                query, key, value, g, beta, use_qk_l2norm=True, output_final_state=True
            )
            cache.update_recurrent(self.layer_idx, last_state)
        else:
            core_out = torch_chunk_gated_delta_rule(query, key, value, g, beta, use_qk_l2norm=True)

        core_out = core_out.reshape(-1, self.head_v_dim)
        z_flat = z.reshape(-1, self.head_v_dim)
        core_out = self.norm(core_out, z_flat)
        core_out = core_out.reshape(bsz, seq_len, -1)
        return self.out_proj(core_out)


# -----------------------------------------------------------------------------
# Decoder layer + text model
# -----------------------------------------------------------------------------


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        elif self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        else:
            raise ValueError(f"unknown layer type {self.layer_type}")
        self.mlp = SwiGLUMLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNormZeroCentered(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormZeroCentered(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[HybridCache] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        if self.layer_type == "full_attention":
            h = self.self_attn(h, position_embeddings=position_embeddings, attention_mask=attention_mask, cache=cache)
        else:
            h = self.linear_attn(h, cache=cache)
        hidden_states = residual + h
        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        h = self.mlp(h)
        return residual + h


class Qwen3_5TextModel(nn.Module):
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
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[HybridCache] = None,
    ) -> torch.Tensor:
        bsz, seq = input_ids.shape
        h = self.embed_tokens(input_ids)

        past_len = cache.get_seq_length() if cache is not None else 0
        pos = torch.arange(past_len, past_len + seq, device=h.device)
        pos = pos.view(1, 1, -1).expand(3, bsz, -1)
        cos, sin = self.rotary_emb(h, pos)

        # Causal mask is only needed for prefill (seq > 1). Single-token steps against a KV
        # cache trivially attend to all past keys with no mask.
        if seq > 1:
            mask = torch.full((seq, seq), float("-inf"), device=h.device, dtype=h.dtype)
            mask = torch.triu(mask, diagonal=1)
            causal_mask = mask[None, None, :, :]
        else:
            causal_mask = None

        for layer in self.layers:
            h = layer(h, position_embeddings=(cos, sin), attention_mask=causal_mask, cache=cache)

        if cache is not None:
            cache.advance(seq)
        return self.norm(h)


class Qwen3_5ForCausalLM(nn.Module):
    """Text-only wrapper with tied LM head."""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        self.config = config
        self.language_model = Qwen3_5TextModel(config)
        # tied weights — no separate lm_head parameter; we reuse embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, cache: Optional[HybridCache] = None) -> torch.Tensor:
        h = self.language_model(input_ids, cache=cache)
        return F.linear(h, self.language_model.embed_tokens.weight)
