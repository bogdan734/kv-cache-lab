import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Config:
    vocab: int
    dim: int
    layers: int
    heads: int
    kv_heads: int
    hidden: int
    rope_theta: float
    eps: float

    @classmethod
    def from_hf(cls, path: Path) -> "Config":
        c = json.loads((path / "config.json").read_text())
        return cls(
            c["vocab_size"],
            c["hidden_size"],
            c["num_hidden_layers"],
            c["num_attention_heads"],
            c["num_key_value_heads"],
            c["intermediate_size"],
            c["rope_theta"],
            c["rms_norm_eps"],
        )

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads


class KVCache:
    """Keys and values of every layer for positions already processed, preallocated to max_len.
    Shapes are [layers, batch, kv_heads, max_len, head_dim]; `length` positions are filled."""

    def __init__(self, config: Config, batch: int, max_len: int, device, dtype):
        shape = (config.layers, batch, config.kv_heads, max_len, config.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0


class Llama(nn.Module):
    """The Llama architecture that SmolLM2 uses: RMSNorm, rotary positions, grouped-query attention,
    SwiGLU, tied input and output embeddings. Written out by hand so every step of decoding is visible."""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab, config.dim)
        self.blocks = nn.ModuleList(_Block(config) for _ in range(config.layers))
        self.norm = _RMSNorm(config.dim, config.eps)
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, config.head_dim, 2).float() / config.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, ids: torch.Tensor, positions: torch.Tensor, keep: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        """Logits for ids [batch, steps] at positions [batch, steps]. keep [batch, total] marks the key
        positions that are real tokens (False for left padding); total is cache.length + steps."""
        freqs = positions[..., None].float() * self.inv_freq
        angles = torch.cat([freqs, freqs], -1)  # computed in fp32, then cast like transformers does
        dtype = self.embed.weight.dtype
        cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
        steps, total = ids.shape[1], keep.shape[1]
        causal = torch.ones(steps, total, dtype=torch.bool, device=ids.device).tril(total - steps)
        # a padding query sees only itself, so no row is fully masked (that would put NaNs into the cache)
        own = torch.zeros(steps, total, dtype=torch.bool, device=ids.device)
        own[torch.arange(steps), torch.arange(steps) + total - steps] = True
        mask = (causal[None, None] & keep[:, None, None, :]) | own[None, None]
        x = self.embed(ids)
        for layer, block in enumerate(self.blocks):
            x = block(x, cos, sin, mask, cache, layer)
        if cache is not None:
            cache.length += steps
        return self.norm(x) @ self.embed.weight.T

    @classmethod
    def from_hf(cls, path: Path, device, dtype=torch.float32) -> "Llama":
        from safetensors.torch import load_file

        model = cls(Config.from_hf(path))
        weights = load_file(path / "model.safetensors")
        renamed = {"embed.weight": weights["model.embed_tokens.weight"], "norm.weight": weights["model.norm.weight"]}
        for i in range(model.config.layers):
            p = f"model.layers.{i}."
            for ours, theirs in [
                ("norm1.weight", "input_layernorm.weight"),
                ("norm2.weight", "post_attention_layernorm.weight"),
                ("q.weight", "self_attn.q_proj.weight"),
                ("k.weight", "self_attn.k_proj.weight"),
                ("v.weight", "self_attn.v_proj.weight"),
                ("o.weight", "self_attn.o_proj.weight"),
                ("gate.weight", "mlp.gate_proj.weight"),
                ("up.weight", "mlp.up_proj.weight"),
                ("down.weight", "mlp.down_proj.weight"),
            ]:
                renamed[f"blocks.{i}.{ours}"] = weights[p + theirs]
        model.load_state_dict(renamed)
        return model.to(device=device, dtype=dtype).eval()


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class _Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.norm1 = _RMSNorm(c.dim, c.eps)
        self.norm2 = _RMSNorm(c.dim, c.eps)
        self.q = nn.Linear(c.dim, c.heads * c.head_dim, bias=False)
        self.k = nn.Linear(c.dim, c.kv_heads * c.head_dim, bias=False)
        self.v = nn.Linear(c.dim, c.kv_heads * c.head_dim, bias=False)
        self.o = nn.Linear(c.heads * c.head_dim, c.dim, bias=False)
        self.gate = nn.Linear(c.dim, c.hidden, bias=False)
        self.up = nn.Linear(c.dim, c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x, cos, sin, mask, cache: KVCache | None, layer: int) -> torch.Tensor:
        c = self.c
        b, s, _ = x.shape
        h = self.norm1(x)
        q = self.q(h).view(b, s, c.heads, c.head_dim).transpose(1, 2)
        k = self.k(h).view(b, s, c.kv_heads, c.head_dim).transpose(1, 2)
        v = self.v(h).view(b, s, c.kv_heads, c.head_dim).transpose(1, 2)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if cache is not None:
            start = cache.length
            cache.k[layer, :, :, start : start + s] = k
            cache.v[layer, :, :, start : start + s] = v
            k, v = cache.k[layer, :, :, : start + s], cache.v[layer, :, :, : start + s]
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        x = x + self.o(attn.transpose(1, 2).reshape(b, s, -1))
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], -1)
    return x * cos[:, None] + rotated * sin[:, None]
