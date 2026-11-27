"""Causal Transformer blocks and the shared recurrent Weight Controller."""

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        scale = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (values * scale * self.weight).to(x.dtype)


class ModulatedLinear(nn.Module):
    def __init__(self, in_features, out_features, bias, rank):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.a = nn.Linear(in_features, rank, bias=False) if rank else None
        self.b = nn.Linear(rank, out_features, bias=False) if rank else None

    def forward(self, x, coefficients=None):
        output = self.base(x)
        if coefficients is not None:
            projected = self.a(x)
            output = output + self.b(coefficients.to(projected.dtype) * projected)
        return output


def _apply_rope(x, cos, sin):
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


class TransformerBlock(nn.Module):
    """Pre-norm GQA and SwiGLU with one optional rank vector per projection."""

    def __init__(self, config, rank=0):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.window = config.attention_window
        self.rope_base = config.rope_base
        self.register_buffer("rope_indices", torch.arange(0, self.head_dim, 2), persistent=False)

        dim, ff = config.d_model, config.d_ff
        query_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        self.attn_norm = RMSNorm(dim, config.rms_norm_eps)
        self.ffn_norm = RMSNorm(dim, config.rms_norm_eps)
        self.q = ModulatedLinear(dim, query_dim, config.linear_bias, rank)
        self.k = ModulatedLinear(dim, kv_dim, config.linear_bias, rank)
        self.v = ModulatedLinear(dim, kv_dim, config.linear_bias, rank)
        self.o = ModulatedLinear(query_dim, dim, config.linear_bias, rank)
        self.gate = ModulatedLinear(dim, ff, config.linear_bias, rank)
        self.up = ModulatedLinear(dim, ff, config.linear_bias, rank)
        self.down = ModulatedLinear(ff, dim, config.linear_bias, rank)

    def forward(self, x, positions, cache=None, modulation=None):
        coefficients = (None,) * 7 if modulation is None else modulation.unbind(dim=-2)
        qg, kg, vg, og, gate_g, up_g, down_g = coefficients

        h = self.attn_norm(x)
        q = self.q(h, qg).unflatten(-1, (self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k(h, kg).unflatten(-1, (self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v(h, vg).unflatten(-1, (self.n_kv_heads, self.head_dim)).transpose(1, 2)
        inverse_frequencies = self.rope_base ** (-self.rope_indices.float() / self.head_dim)
        angles = positions.float()[:, None] * inverse_frequencies
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)

        past = min(cache[0].size(-2), self.window - 1) if cache is not None else 0
        if past:
            k = torch.cat((cache[0][..., -past:, :], k), dim=-2)
            v = torch.cat((cache[1][..., -past:, :], v), dim=-2)

        tokens = q.size(-2)
        mask = None
        causal = False
        if tokens > 1:
            if past == 0 and tokens <= self.window:
                causal = True
            else:
                # Within a contiguous chunk, offsets need only the length of retained history.
                key_index = torch.arange(k.size(-2), device=x.device)
                offset = key_index[past:, None] - key_index
                mask = (offset >= 0) & (offset < self.window)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=self.n_heads != self.n_kv_heads
        )
        x = x + self.o(attended.transpose(1, 2).flatten(2), og)
        h = self.ffn_norm(x)
        x = x + self.down(F.silu(self.gate(h, gate_g)) * self.up(h, up_g), down_g)

        if k.size(-2) > self.window:
            k = k[..., -self.window:, :].clone()
            v = v[..., -self.window:, :].clone()
        return x, (k, v)


class Controller(nn.Module):
    """Update each token's prior modulation state using its loop output and memory."""

    def __init__(self, config):
        super().__init__()
        dim, width = config.d_model, config.controller_dim
        self.matrices = config.recurrent_layers * 7
        self.rank = config.modulation_rank
        count = self.matrices * self.rank
        self.hidden_norm = RMSNorm(dim, config.rms_norm_eps)
        self.memory_norm = RMSNorm(dim, config.rms_norm_eps)
        self.loop_embedding = nn.Embedding(config.max_loops, width)
        nn.init.normal_(self.loop_embedding.weight, std=0.02)
        self.context = nn.Linear(2 * dim + count, width)
        self.context_norm = RMSNorm(width, config.rms_norm_eps)
        self.delta = nn.Linear(width, count)
        self.retain = nn.Linear(width, self.matrices)
        with torch.no_grad():
            self.delta.weight.mul_(0.25)
            self.delta.bias.zero_()

    def forward(self, h, g, m, loop):
        inputs = torch.cat((self.hidden_norm(h), g.flatten(start_dim=2), self.memory_norm(m)), dim=-1)
        context = self.context(inputs)
        context = F.silu(self.context_norm(context + self.loop_embedding.weight[loop].to(context.dtype)))
        delta = self.delta(context).reshape_as(g)
        retain = self.retain(context).reshape(*g.shape[:-1], 1).sigmoid()
        return (retain * g + delta).tanh()
