# -*- coding: utf-8 -*-
"""Zero-Strawman Standard Transformer WSP Core (`neumann_net/v5/stdtrans_wsp_core.py`) for Pillar A Showdown.

Implements EVERY Opus-5.5 Gate-1 Zero-Strawman requirement (`M5`, `M23`–`M25`):
  - Full unconstrained FP32 weights (`W_Q, W_K, W_V, W_O, W_1, b_1, W_2, b_2`) — NO `|W| <= 4` cap!
  - Configurable `n_layers in 1..6`, `n_heads in 1..8`, `d_model = PA_D_REG`, `d_ff in {256, 512, 1024}`,
    `activation in {"relu", "gelu"}`, `use_norm in {True, False}` (enabling exact RASP/Tracr circuits).
  - Persistent-Memory Attention KV slots (`persist_k`, `persist_v`, Sukhbaatar et al. 2019) for fair
    weight-table parity (`M25`).
  - Choice of positional encoding (`none`, `alibi` with custom per-head slopes, or `rope`) plus
    explicit pre-populated positional channels `[bos_flag, pos_idx/max_len, sin, cos]` in input registers.
  - Supports BOTH fixed-depth `A1/A2/A4` AND **Looped Weight-Tied Transformer `A3`** (Giannou et al. 2023)
    with the EXACT same `T_max` halting budget (`M7`, `M23`).
  - Equal FP32 architectural scalar allowance (`attn_beta`, `act_slope`, `ln_eps`, `halt_thresh`) (`M24`).
  - Exact symmetric 5-precision ladder (`fp32`, `native_bf16`, `w8_pc`, `w8_pt`, `w8a8` including per-token
    activation quantization on BOTH linear projections AND attention BMMs `QK^T`, `PV`) (`M1`, `M5`).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from neumann_net.v5.core_v5 import (
    q_linear,
    quantize_per_token_a8,
    quantize_weight_w8_pc,
    quantize_weight_w8_pt,
)


def _apply_rope_typed(x: torch.Tensor) -> torch.Tensor:
    """Standard RoPE preserving input dtype (supports native_bf16 without FP32 upcast)."""
    B, H, T, D = x.shape
    half = D // 2
    dt = x.dtype
    inv_freq = torch.pow(
        torch.tensor(10000.0, device=x.device, dtype=dt),
        -torch.arange(0, half, device=x.device, dtype=dt) * (2.0 / float(D)),
    )
    pos = torch.arange(T, device=x.device, dtype=dt)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = torch.cos(freqs).view(1, 1, T, half)
    sin = torch.sin(freqs).view(1, 1, T, half)
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if 2 * half < D:
        out = torch.cat([out, x[..., 2 * half :]], dim=-1)
    return out


class StdTransWSPLayer(nn.Module):
    """Single programmable Standard Decoder Transformer block (Attention + Optional Persistent KV + MLP)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_ff: int = 512,
        activation: str = "relu",
        use_norm: bool = False,
        pos_mode: str = "none",
        n_persist_kv: int = 0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff
        self.activation = activation
        self.use_norm = use_norm
        self.pos_mode = pos_mode
        self.n_persist_kv = n_persist_kv

        # Attention projections (all initialized to 0 so unprogrammed weights are exact no-op residual!)
        self.register_buffer("w_q", torch.zeros(d_model, d_model, dtype=torch.float32))
        self.register_buffer("b_q", torch.zeros(d_model, dtype=torch.float32))
        self.register_buffer("w_k", torch.zeros(d_model, d_model, dtype=torch.float32))
        self.register_buffer("b_k", torch.zeros(d_model, dtype=torch.float32))
        self.register_buffer("w_v", torch.zeros(d_model, d_model, dtype=torch.float32))
        self.register_buffer("b_v", torch.zeros(d_model, dtype=torch.float32))
        self.register_buffer("w_o", torch.zeros(d_model, d_model, dtype=torch.float32))
        self.register_buffer("b_o", torch.zeros(d_model, dtype=torch.float32))

        # Optional Persistent Memory KV slots (Sukhbaatar et al. 2019 — fair weight-table parity M25!)
        self.register_buffer("persist_k", torch.zeros(n_heads, max(1, n_persist_kv), self.d_head, dtype=torch.float32))
        self.register_buffer("persist_v", torch.zeros(n_heads, max(1, n_persist_kv), self.d_head, dtype=torch.float32))
        self.register_buffer("persist_active", torch.zeros(max(1, n_persist_kv), dtype=torch.bool))

        # MLP weights
        self.register_buffer("w_1", torch.zeros(d_ff, d_model, dtype=torch.float32))
        self.register_buffer("b_1", torch.zeros(d_ff, dtype=torch.float32))
        self.register_buffer("w_2", torch.zeros(d_model, d_ff, dtype=torch.float32))
        self.register_buffer("b_2", torch.zeros(d_model, dtype=torch.float32))

        # Equal FP32 architectural scalar allowance (`M24`)
        self.register_buffer("attn_beta", torch.ones(n_heads, dtype=torch.float32))
        self.register_buffer("alibi_slopes", torch.zeros(n_heads, dtype=torch.float32))
        self.register_buffer("act_slope", torch.tensor([1.0], dtype=torch.float32))
        self.register_buffer("ln_eps", torch.tensor([1e-5], dtype=torch.float32))
        self.register_buffer("use_attn", torch.ones(1, dtype=torch.bool))
        self.register_buffer("use_mlp", torch.ones(1, dtype=torch.bool))

    def __setattr__(self, name: str, value: Any) -> None:
        bufs = self.__dict__.get("_buffers")
        if bufs is not None and name in bufs and bufs[name] is not None and isinstance(value, (bool, int, float)):
            bufs[name].fill_(value)
            return
        super().__setattr__(name, value)

    def max_abs_weight(self) -> float:
        mats = [self.w_q, self.b_q, self.w_k, self.b_k, self.w_v, self.b_v, self.w_o, self.b_o, self.w_1, self.b_1, self.w_2, self.b_2]
        if self.n_persist_kv > 0:
            mats.extend([self.persist_k, self.persist_v])
        return max(float(m.detach().abs().max().item()) for m in mats)

    def writable_scalar_count(self) -> int:
        mats = [self.w_q, self.b_q, self.w_k, self.b_k, self.w_v, self.b_v, self.w_o, self.b_o, self.w_1, self.b_1, self.w_2, self.b_2]
        if self.n_persist_kv > 0:
            mats.extend([self.persist_k, self.persist_v])
        return sum(int(m.numel()) for m in mats)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_norm:
            return x
        eps = float(self.ln_eps.item())
        return F.layer_norm(x, (self.d_model,), eps=eps)

    def forward(self, x: torch.Tensor, compute_mode: str = "fp32") -> torch.Tensor:
        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        h = x.to(work_dtype)
        B, T, D = h.shape

        if bool(self.use_attn.item()):
            xn = self._norm(h)
            q = q_linear(xn, self.w_q, self.b_q, compute_mode).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            k = q_linear(xn, self.w_k, self.b_k, compute_mode).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            v = q_linear(xn, self.w_v, self.b_v, compute_mode).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            if self.pos_mode == "rope":
                q = _apply_rope_typed(q)
                k = _apply_rope_typed(k)

            # Quantize attention BMM inputs symmetrically under W8A8 (`M5`)!
            if compute_mode == "w8a8":
                q_m = quantize_per_token_a8(q)
                k_m = quantize_per_token_a8(k)
            else:
                q_m, k_m = q, k

            beta = self.attn_beta.to(device=h.device, dtype=work_dtype).view(1, self.n_heads, 1, 1)
            scale_t = torch.tensor(1.0 / math.sqrt(self.d_head), device=h.device, dtype=work_dtype)
            scores = torch.matmul(q_m, k_m.transpose(-2, -1)) * scale_t * beta

            pos = torch.arange(T, device=h.device, dtype=work_dtype)
            dist = pos.unsqueeze(1) - pos.unsqueeze(0)
            if self.pos_mode == "alibi":
                alibi = -self.alibi_slopes.to(device=h.device, dtype=work_dtype).view(1, self.n_heads, 1, 1) * torch.clamp(dist, min=0.0).view(1, 1, T, T)
                scores = scores + alibi
            neg_inf = torch.tensor(-1e4, device=h.device, dtype=work_dtype)
            scores = torch.where((dist >= 0).view(1, 1, T, T), scores, neg_inf)

            if self.n_persist_kv > 0 and bool(self.persist_active.any().item()):
                pk = self.persist_k.to(work_dtype)
                pv = self.persist_v.to(work_dtype)
                if compute_mode in ("w8_pc", "w8_pt", "w8a8"):
                    pk = quantize_weight_w8_pc(pk) if compute_mode != "w8_pt" else quantize_weight_w8_pt(pk)
                    pv = quantize_weight_w8_pc(pv) if compute_mode != "w8_pt" else quantize_weight_w8_pt(pv)
                p_scores = torch.matmul(q_m, pk.unsqueeze(0).transpose(-2, -1)) * scale_t * beta
                p_scores = torch.where(self.persist_active.view(1, 1, 1, -1), p_scores, neg_inf)
                all_scores = torch.cat([scores, p_scores], dim=-1)
                attn = F.softmax(all_scores, dim=-1)
                attn_c, attn_p = attn[..., :T], attn[..., T:]
                if compute_mode == "w8a8":
                    ctx = torch.matmul(quantize_per_token_a8(attn_c), quantize_per_token_a8(v)) + torch.matmul(
                        quantize_per_token_a8(attn_p), pv.unsqueeze(0)
                    )
                else:
                    ctx = torch.matmul(attn_c, v) + torch.matmul(attn_p, pv.unsqueeze(0))
            else:
                attn = F.softmax(scores, dim=-1)
                if compute_mode == "w8a8":
                    ctx = torch.matmul(quantize_per_token_a8(attn), quantize_per_token_a8(v))
                else:
                    ctx = torch.matmul(attn, v)

            ctx = ctx.transpose(1, 2).reshape(B, T, D)
            h = h + q_linear(ctx, self.w_o, self.b_o, compute_mode)

        if bool(self.use_mlp.item()):
            xm = self._norm(h)
            z1 = q_linear(xm, self.w_1, self.b_1, compute_mode) * self.act_slope.to(device=h.device, dtype=work_dtype)
            a1 = F.gelu(z1) if self.activation == "gelu" else F.relu(z1)
            h = h + q_linear(a1, self.w_2, self.b_2, compute_mode)

        return h


class StdTransWSPCore(nn.Module):
    """Multi-Layer Fixed-Depth (`A1/A2/A4`) OR Weight-Tied Looped (`A3`) Standard Transformer WSP Core."""

    def __init__(
        self,
        d_model: int,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 512,
        activation: str = "relu",
        use_norm: bool = False,
        pos_mode: str = "none",
        n_persist_kv: int = 0,
        looped: bool = False,
        max_loop_steps: int = 1,
        halt_reg_idx: int = -1,
    ) -> None:
        super().__init__()
        assert 1 <= n_layers <= 6 and 1 <= n_heads <= 8 and d_ff <= 1024
        self.d_model = d_model
        self.n_layers = n_layers
        self.looped = looped
        self.max_loop_steps = max_loop_steps
        self.halt_reg_idx = halt_reg_idx
        self.layers = nn.ModuleList(
            [
                StdTransWSPLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    activation=activation,
                    use_norm=use_norm,
                    pos_mode=pos_mode,
                    n_persist_kv=n_persist_kv,
                )
                for _ in range(n_layers)
            ]
        )

    def max_abs_weight(self) -> float:
        return max(lay.max_abs_weight() for lay in self.layers)

    def writable_scalar_count(self) -> int:
        return sum(lay.writable_scalar_count() for lay in self.layers)

    def forward(self, x: torch.Tensor, compute_mode: str = "fp32") -> Tuple[torch.Tensor, int]:
        h = x.to(torch.bfloat16) if compute_mode == "native_bf16" else x.float()
        if not self.looped:
            for lay in self.layers:
                h = lay(h, compute_mode=compute_mode)
            return (h if compute_mode == "native_bf16" else h.to(x.dtype)), self.n_layers

        steps_run = 0
        for _ in range(self.max_loop_steps):
            for lay in self.layers:
                h = lay(h, compute_mode=compute_mode)
            steps_run += 1
            if self.halt_reg_idx >= 0 and bool((h[..., self.halt_reg_idx] > 0.5).all().item()):
                break
        return (h if compute_mode == "native_bf16" else h.to(x.dtype)), steps_run
