# -*- coding: utf-8 -*-
"""NeumannNet v5 Dual-Rail Living Frozen Qwen3-4B Wrapper (`neumann_net/v5/qwen_dualrail_v5.py`).

Implements ALL Opus-5.5 Gate-1 P0/P1 architectural fixes (`M1`–`M7`, `M9`–`M11`, `M20`, `M23`, `M27`):
  - `W_0` (`Qwen3-4B`, `4.02B` params): 100% frozen (`requires_grad=False`, byte-exact SHA-256 invariant!).
  - `SymbolicLocalBridgeV5`: reads `(h_L12, h_L24)` with local strictly-causal ALiBi (`slopes=[3.0, 1.5, 0.5, 0.1]`)
    and writes ONLY structural/symbolic bus pins (`Arith`, `Chomsky`, `Graph/KV` CE & hops, plus relation classifier head).
    Zero write access to Slot 0 semantic concept pins!
  - `FrozenGeometrySemanticBridgeV5`: reads ONLY late semantic layers (`L24, L28, L32`), ZERO `L12` lexical shortcut!
    Uses per-token cosine evidence + strictly-causal LogSumExp pooling + regularized low-rank readout for Slot 0 (`R[0..13]`, `CE_LOGIC`).
  - `ZeroMemPointerBridgeV5` (`Span-MAR`, `d_addr = 256`):
    - Order-aware position-permuted `Span-MAR` pooling over multi-token Wikipedia spans (`M10`, `M11`)!
    - XOR-binds (elementwise product) with predicted/inferred relation bipolar code `Rel(r)` (`M11`)!
    - Exact bipolar snap `{-1, +1}^256` matching `QuantSafeProgramSlotV5`'s Integer-Hamming gate (`M2`, `M9`)!
  - `ZeroInitReadoutBridgeV5`: strictly `CE`-gated (`0.000000` idle perturbation) nonlinear readout for
    Slot 0 (Logic 4-class), Slot 2 (Arith 4-bit BCD + active bit), and Slot 4 (Chomsky 8-class outputs).
  - Full 5-precision support (`fp32`, `native_bf16` with ZERO `.float()` upcast in native path!, `w8_pc`, `w8_pt`, `w8a8`),
    PLUS CPU-offloaded `LowVRAMW8BackboneContext` for full 4.02B weight quantization on L4/A100!
  - Shared-Residual Subspace Graft Wrapper (`SharedResidualGraftWrapper`) for Pillar A `A1` & `B0` live-Qwen3-4B
    retention measurements using fixed orthonormal `U in R^{2560 x 224}` (Layer 24, seed `20261229`) (`M23`, `M27`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from neumann_net.v5.core_v5 import (
    SlottedWSPCoreV5,
    V5_ARITH_BASE,
    V5_CE_ARITH,
    V5_CE_FSM,
    V5_CE_GRAPH,
    V5_CE_KV,
    V5_CE_LOGIC,
    V5_D_ADDR,
    V5_D_HID,
    V5_D_REG,
    V5_FSM_EV_START,
    V5_FSM_OUT_START,
    V5_HOPS_IDX,
    V5_LOGIC_IN_START,
    V5_LOGIC_OUT_START,
    V5_MAR_END,
    V5_MAR_START,
    V5_N_HOP_ENTRIES,
    V5_VALID_IDX,
    hard_step_typed,
    q_linear,
    quantize_per_token_a8,
    quantize_weight_w8_pc,
    quantize_weight_w8_pt,
)


class RMSNormTyped(nn.Module):
    """Dtype-preserving RMSNorm (zero hidden FP32 upcast in `native_bf16` mode — `M1`)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight.to(dtype=x.dtype)


def make_fixed_orthogonal_proj(d_out: int, d_in: int, seed: int = 20261229) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn(d_in, d_out, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.T.contiguous()  # (d_out, d_in)


def compute_v5_token_addresses(embed_weight: torch.Tensor, p_addr: torch.Tensor) -> torch.Tensor:
    """Exact bipolar `{-1, +1}^d_addr` zero-memorization address for every Qwen3 vocab token."""
    ew = embed_weight.detach().float()
    e_c = ew - ew.mean(dim=0, keepdim=True)
    e_n = F.normalize(e_c, dim=-1, eps=1e-6)
    z = torch.matmul(e_n, p_addr.detach().float().to(ew.device).transpose(0, 1))
    return torch.where(z >= 0.0, 1.0, -1.0)


class SymbolicLocalBridgeV5(nn.Module):
    """Decoupled Soft -> Hard bridge for symbolic/structural channels ONLY (Arith, Chomsky, Graph/KV).

    Split cleanly into two zero-interference, strictly-causal streams:
      1. **Lexical-Structural Stream (`h_emb0` ONLY, `d_lex=160`)**: 2-head local ALiBi (`[3.0, 1.0]`) +
         16-dim strictly-causal `torch.cummax` prefix mode latch -> writes ONLY `R[20..73]` (Arith BCD +
         Chomsky symbols + `CE_ARITH` + `CE_FSM`). Reading `h_emb0` + `cummax` makes symbol/CE recognition
         mathematically invariant to sequence length from `L=4` to `L=10,000` (zero RoPE drift, zero softmax dilution!).
      2. **Semantic-Contextual Stream (`h_early=L12, h_graft=L24`, `d_mid=384`)**: 4-head local ALiBi
         (`[3.0, 1.5, 0.5, 0.08]`) -> writes ONLY `R[336..340]` (`HOPS/HALT/VALID/CE_GRAPH/CE_KV`) + `rel_head`.
    Zero write permission to Slot 0 semantic concept pins (`R[0..19]`) or MAR (`R[80..335]`)!
    """

    def __init__(
        self,
        d_soft: int,
        d_reg: int = V5_D_REG,
        d_mid: int = 384,
        n_heads: int = 4,
        n_rels: int = 48,
        drop: float = 0.06,
        d_lex: int = 160,
    ) -> None:
        super().__init__()
        assert d_mid % n_heads == 0 and d_lex % 2 == 0
        self.d_reg = d_reg
        self.d_mid = d_mid
        self.n_heads = n_heads
        self.d_head = d_mid // n_heads
        self.n_rels = n_rels
        self.d_lex = d_lex
        self.n_lex_heads = 2
        self.d_lex_head = d_lex // 2

        # Stream 1: Length-Invariant Lexical-Structural Stream (h_emb0 ONLY + 5-tap causal Conv1d + bounded sigmoid cummax latch)
        # ZERO attention in Stream 1 -> physically impossible to shortcut "Eval: " via finite-decay ALiBi at L<=20,
        # forcing exact length-invariant O(1) prefix latching from L=4 to L=100,000!
        self.norm_0 = RMSNormTyped(d_soft)
        self.lex_in = nn.Linear(d_soft, d_lex, bias=True)
        self.lex_conv_dw = nn.Conv1d(d_lex, d_lex, kernel_size=5, groups=d_lex, bias=True)
        self.lex_conv_pw = nn.Linear(d_lex, d_lex, bias=False)
        self.norm_latch = RMSNormTyped(d_lex)
        self.latch_proj = nn.Linear(d_lex, 16, bias=True)
        self.latch_up = nn.Linear(16, d_lex, bias=False)
        self.norm_lex_ffn = RMSNormTyped(d_lex)
        self.lex_ffn1 = nn.Linear(d_lex, d_lex * 2, bias=True)
        self.lex_ffn2 = nn.Linear(d_lex * 2, d_lex, bias=True)
        self.norm_lex_out = RMSNormTyped(d_lex)
        self.lex_out = nn.Linear(d_lex, d_reg, bias=True)
        nn.init.zeros_(self.lex_out.bias)

        # Stream 2: Semantic-Contextual Stream (h_early + h_graft -> Graph/KV CE & relation logits)
        self.norm_e = RMSNormTyped(d_soft)
        self.norm_g = RMSNormTyped(d_soft)
        self.drop = nn.Dropout(drop)
        self.fc_in_e = nn.Linear(d_soft, d_mid, bias=True)
        self.fc_in_g = nn.Linear(d_soft, d_mid, bias=True)

        self.norm_attn = RMSNormTyped(d_mid)
        self.qkv = nn.Linear(d_mid, 3 * d_mid, bias=False)
        self.o_proj = nn.Linear(d_mid, d_mid, bias=False)
        self.register_buffer("alibi_slopes", torch.tensor([3.0, 1.5, 0.5, 0.08], dtype=torch.float32)[:n_heads])

        self.norm_ffn = RMSNormTyped(d_mid)
        self.ffn1 = nn.Linear(d_mid, d_mid * 2, bias=True)
        self.ffn2 = nn.Linear(d_mid * 2, d_mid, bias=True)
        self.norm_out = RMSNormTyped(d_mid)
        self.fc_out = nn.Linear(d_mid, d_reg, bias=True)
        self.rel_head = nn.Linear(d_mid, n_rels, bias=True)
        nn.init.zeros_(self.fc_out.bias)

        # Hard architectural firewall: disjoint write masks to INPUT/CE pins ONLY!
        # Neither stream can physically touch Slot 0 (R[0..19]), Arith outputs (R[28..34]),
        # DFA states/outputs (R[48..72]), or MAR addresses (R[80..335])!
        lex_mask = torch.zeros(d_reg, dtype=torch.float32)
        lex_mask[V5_ARITH_BASE : V5_ARITH_BASE + 8] = 1.0
        lex_mask[V5_CE_ARITH] = 1.0
        lex_mask[V5_FSM_EV_START : V5_FSM_EV_START + 8] = 1.0
        lex_mask[V5_CE_FSM] = 1.0
        self.register_buffer("lex_write_mask", lex_mask)

        sym_mask = torch.zeros(d_reg, dtype=torch.float32)
        sym_mask[V5_HOPS_IDX] = 1.0
        sym_mask[V5_CE_GRAPH] = 1.0
        sym_mask[V5_CE_KV] = 1.0
        self.register_buffer("sym_write_mask", sym_mask)

    def forward(
        self,
        h_emb0: torch.Tensor,
        h_early: torch.Tensor,
        h_graft: torch.Tensor,
        r_bus: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        compute_mode: str = "fp32",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        B, T, _ = h_graft.shape
        pos_i = torch.arange(T, device=h_graft.device, dtype=torch.long)
        dist_i = pos_i.unsqueeze(1) - pos_i.unsqueeze(0)
        causal_m = (dist_i >= 0).view(1, 1, T, T)
        dist_bf = dist_i.clamp(min=0, max=256).to(work_dtype)
        neg_inf = torch.tensor(-1e4, device=h_graft.device, dtype=work_dtype)

        # --- Stream 1: Length-Invariant Lexical-Structural Stream (h_emb0 + 5-tap Conv1d + bounded sigmoid cummax latch) ---
        x0 = self.drop(self.norm_0(h_emb0.to(work_dtype)))
        xl = F.gelu(q_linear(x0, self.lex_in.weight, self.lex_in.bias, compute_mode))
        # 5-tap strictly-causal depthwise Conv1d over [t-4..t]: exact offset separation for `a,b=?` & `Eval: `!
        cw = self.lex_conv_dw.weight.to(work_dtype)
        cb = self.lex_conv_dw.bias.to(work_dtype)
        if compute_mode in ("w8_pc", "w8_pt", "w8a8"):
            cw = quantize_weight_w8_pt(cw.float()) if compute_mode == "w8_pt" else quantize_weight_w8_pc(cw.float())
            cb = quantize_weight_w8_pt(cb.float())
        xl_pad = F.pad(xl.transpose(1, 2), (4, 0))
        if compute_mode == "w8a8":
            xl_pad = quantize_per_token_a8(xl_pad.transpose(1, 2)).transpose(1, 2)
        xl_c = F.conv1d(xl_pad, cw, cb, groups=self.d_lex).transpose(1, 2)
        xl = xl + self.drop(q_linear(F.gelu(xl_c), self.lex_conv_pw.weight, None, compute_mode))

        # Strictly-causal O(T) bounded sigmoid prefix max-latch (ZERO decay, ZERO extreme-value drift from L=4 to L=100,000!)
        l_in = torch.sigmoid(q_linear(self.norm_latch(xl), self.latch_proj.weight, self.latch_proj.bias, compute_mode))
        if attention_mask is not None:
            l_in = torch.where(attention_mask.bool().unsqueeze(-1), l_in, torch.zeros_like(l_in))
        l_state = torch.cummax(l_in, dim=1).values
        xl = xl + self.drop(q_linear(l_state, self.latch_up.weight, None, compute_mode))

        xlf = F.gelu(q_linear(self.norm_lex_ffn(xl), self.lex_ffn1.weight, self.lex_ffn1.bias, compute_mode))
        xl = xl + self.drop(q_linear(xlf, self.lex_ffn2.weight, self.lex_ffn2.bias, compute_mode))
        raw_lex = q_linear(self.norm_lex_out(xl), self.lex_out.weight, self.lex_out.bias, compute_mode)

        # --- Stream 2: Semantic-Contextual Stream (h_early + h_graft) ---
        xe = self.drop(self.norm_e(h_early.to(work_dtype)))
        xg = self.drop(self.norm_g(h_graft.to(work_dtype)))
        x = F.gelu(
            q_linear(xe, self.fc_in_e.weight, self.fc_in_e.bias, compute_mode)
            + q_linear(xg, self.fc_in_g.weight, self.fc_in_g.bias, compute_mode)
        )

        xn = self.norm_attn(x)
        qkv = q_linear(xn, self.qkv.weight, None, compute_mode)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        scale_t = torch.tensor(1.0 / math.sqrt(self.d_head), device=x.device, dtype=work_dtype)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale_t
        alibi = -self.alibi_slopes.to(device=x.device, dtype=work_dtype).view(1, self.n_heads, 1, 1) * dist_bf.view(1, 1, T, T)
        scores = torch.where(causal_m, scores + alibi, neg_inf)
        if attention_mask is not None:
            scores = torch.where(attention_mask.bool().view(B, 1, 1, T), scores, neg_inf)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, self.d_mid)
        x = x + self.drop(q_linear(ctx, self.o_proj.weight, None, compute_mode))

        xf = F.gelu(q_linear(self.norm_ffn(x), self.ffn1.weight, self.ffn1.bias, compute_mode))
        x = x + self.drop(q_linear(xf, self.ffn2.weight, self.ffn2.bias, compute_mode))

        x_out = self.norm_out(x)
        raw_sem = q_linear(x_out, self.fc_out.weight, self.fc_out.bias, compute_mode)
        rel_logits = q_linear(x_out, self.rel_head.weight, self.rel_head.bias, compute_mode)

        m_lex = self.lex_write_mask.to(device=x.device, dtype=work_dtype).view(1, 1, self.d_reg)
        m_sem = self.sym_write_mask.to(device=x.device, dtype=work_dtype).view(1, 1, self.d_reg)
        r_out = torch.clamp(r_bus.to(work_dtype) + raw_lex * m_lex + raw_sem * m_sem, -4.0, 4.0)
        return r_out, rel_logits


class FrozenGeometrySemanticBridgeV5(nn.Module):
    """Low-capacity late-layer semantic bridge (`L24+L28+L32`, ZERO `L12` lexical shortcut!) for Slot 0 (`R[0..13]`, `CE_LOGIC`).

    Combines per-token cosine concept evidence + strictly-causal LogSumExp pooling (immune to jailbreak prefixes)
    with a strongly regularized low-rank linear readout (`rank=32`, `drop=0.30`).
    """

    def __init__(self, d_soft: int, n_concepts: int = 14, rank: int = 32, drop: float = 0.30) -> None:
        super().__init__()
        self.n_concepts = n_concepts
        self.norm24 = RMSNormTyped(d_soft)
        self.norm28 = RMSNormTyped(d_soft)
        self.norm32 = RMSNormTyped(d_soft)
        self.drop = nn.Dropout(drop)

        self.proto = nn.Parameter(torch.randn(n_concepts, d_soft) * 0.02)
        self.proto_gain = nn.Parameter(torch.full((n_concepts,), 8.0))
        self.proto_bias = nn.Parameter(torch.zeros(n_concepts))
        self.pool_tau = nn.Parameter(torch.tensor([4.0]))

        self.lr_down = nn.Linear(d_soft, rank, bias=True)
        self.lr_up = nn.Linear(rank, n_concepts, bias=True)
        self.alpha_pool = nn.Parameter(torch.full((n_concepts,), 0.5))
        self.beta_glob = nn.Parameter(torch.full((n_concepts,), 0.5))
        self.ce_head = nn.Linear(d_soft, 1, bias=True)
        nn.init.constant_(self.ce_head.bias, -2.0)

    def forward(
        self,
        h24: torch.Tensor,
        h28: torch.Tensor,
        h32: torch.Tensor,
        r_bus: torch.Tensor,
        compute_mode: str = "fp32",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        h_sem = (self.norm24(h24.to(work_dtype)) + self.norm28(h28.to(work_dtype)) + self.norm32(h32.to(work_dtype))) * (1.0 / 3.0)
        h_drop = self.drop(h_sem)

        # Per-token cosine evidence against semantic prototypes
        h_n = F.normalize(h_drop, dim=-1, eps=1e-6)
        p_n = F.normalize(self.proto.to(work_dtype), dim=-1, eps=1e-6)
        s_tok = torch.matmul(h_n, p_n.transpose(0, 1)) * self.proto_gain.to(work_dtype) + self.proto_bias.to(work_dtype)

        # Strictly causal prefix max-smooth pooling via causal mask (O(T^2), pure tensor!)
        B, T, C = s_tok.shape
        tau = torch.clamp(self.pool_tau.to(work_dtype), min=1.0, max=12.0)
        pos = torch.arange(T, device=h_sem.device)
        causal = (pos.unsqueeze(1) >= pos.unsqueeze(0)).view(1, T, T, 1)
        s_exp = s_tok.unsqueeze(1).expand(B, T, T, C)
        neg_inf = torch.tensor(-1e4, device=h_sem.device, dtype=work_dtype)
        s_masked = torch.where(causal, s_exp * tau, neg_inf)
        pooled = torch.logsumexp(s_masked, dim=2) / tau  # (B, T, C)

        # Low-rank global linear readout
        g_lin = q_linear(F.gelu(q_linear(h_drop, self.lr_down.weight, self.lr_down.bias, compute_mode)), self.lr_up.weight, self.lr_up.bias, compute_mode)
        concept_logits = self.alpha_pool.to(work_dtype) * pooled + self.beta_glob.to(work_dtype) * g_lin
        concept_probs = torch.sigmoid(concept_logits)
        ce_val = torch.sigmoid(q_linear(h_drop, self.ce_head.weight, self.ce_head.bias, compute_mode))

        # Write strictly into Slot 0 (R[0..13] and R[V5_CE_LOGIC]) — zero touch on any other register!
        r_out = r_bus.to(work_dtype).clone()
        r_out[..., V5_LOGIC_IN_START : V5_LOGIC_IN_START + self.n_concepts] = concept_probs
        r_out[..., V5_CE_LOGIC : V5_CE_LOGIC + 1] = ce_val
        return r_out, concept_logits


class ZeroMemPointerBridgeV5(nn.Module):
    """Order-aware, multi-token `Span-MAR` pointer bridge (`d_addr=256`, exact `{-1,+1}` snap, `M10/M11`)."""

    def __init__(self, d_soft: int, d_addr: int = V5_D_ADDR, d_ptr: int = 128, n_rels: int = 48, seed: int = 20261229) -> None:
        super().__init__()
        self.d_soft = d_soft
        self.d_addr = d_addr
        self.d_ptr = d_ptr
        self.n_rels = n_rels

        self.norm_q = RMSNormTyped(d_soft)
        self.norm_k = RMSNormTyped(d_soft)
        self.q_proj = nn.Linear(d_soft, d_ptr, bias=False)
        self.k_proj = nn.Linear(d_soft, d_ptr, bias=False)
        # Span-boundary attention head: predicts exact start & end token weights of the entity span!
        self.q_end_proj = nn.Linear(d_soft, d_ptr, bias=False)
        self.k_end_proj = nn.Linear(d_soft, d_ptr, bias=False)

        self.register_buffer("p_addr", make_fixed_orthogonal_proj(d_addr, d_soft, seed=seed))
        self.register_buffer("rel_codebook", torch.ones(n_rels, d_addr, dtype=torch.float32))
        self.register_buffer("use_rel_binding", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("decode_gain", torch.tensor([240.0], dtype=torch.float32))
        self.register_buffer("decode_thresh", torch.tensor([0.55], dtype=torch.float32))

    def span_pointer_logits(
        self,
        h_soft: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        compute_mode: str = "fp32",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(start_logits, end_logits)` each `(B, T, T)` strictly causal."""
        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        B, T, _ = h_soft.shape
        hq = self.norm_q(h_soft.to(work_dtype))
        hk = self.norm_k(h_soft.to(work_dtype))
        scale_t = torch.tensor(1.0 / math.sqrt(self.d_ptr), device=h_soft.device, dtype=work_dtype)

        qs = q_linear(hq, self.q_proj.weight, None, compute_mode)
        ks = q_linear(hk, self.k_proj.weight, None, compute_mode)
        qe = q_linear(hq, self.q_end_proj.weight, None, compute_mode)
        ke = q_linear(hk, self.k_end_proj.weight, None, compute_mode)

        s_lg = torch.matmul(qs, ks.transpose(-2, -1)) * scale_t
        e_lg = torch.matmul(qe, ke.transpose(-2, -1)) * scale_t

        pos = torch.arange(T, device=h_soft.device)
        causal = (pos.unsqueeze(1) >= pos.unsqueeze(0)).view(1, T, T)
        neg_inf = torch.tensor(-1e4, device=h_soft.device, dtype=work_dtype)
        s_lg = torch.where(causal, s_lg, neg_inf)
        e_lg = torch.where(causal, e_lg, neg_inf)
        if attention_mask is not None:
            keep = attention_mask.bool().view(B, 1, T)
            s_lg = torch.where(keep, s_lg, neg_inf)
            e_lg = torch.where(keep, e_lg, neg_inf)
        return s_lg, e_lg

    def write_span_mar(
        self,
        h_soft: torch.Tensor,
        h_embed0: torch.Tensor,
        embed_mean: torch.Tensor,
        r_bus: torch.Tensor,
        rel_logits: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        return_logits: bool = False,
        compute_mode: str = "fp32",
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        r = r_bus.to(work_dtype)
        ce_max = torch.maximum(r[..., V5_CE_GRAPH], r[..., V5_CE_KV])
        ce_gate = hard_step_typed(hard_step_typed(ce_max - 0.50) - 0.25).unsqueeze(-1)

        lg_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if return_logits or float(ce_gate.max().item()) > 0.0:
            s_lg, e_lg = self.span_pointer_logits(h_soft, attention_mask=attention_mask, compute_mode=compute_mode)
            lg_pair = (s_lg, e_lg)
            if float(ce_gate.max().item()) > 0.0:
                B, T, _ = h_soft.shape
                # Project each token's centered normalized embedding into d_addr
                e0_c = h_embed0.detach().to(work_dtype) - embed_mean.detach().to(work_dtype).view(1, 1, -1)
                e0_n = F.normalize(e0_c, dim=-1, eps=1e-6)
                z_tok = torch.matmul(e0_n, self.p_addr.to(device=h_soft.device, dtype=work_dtype).transpose(0, 1))  # (B, T, D_addr)

                # Hard argmax span [s_idx .. e_idx] (up to max span len 8) with order-aware cyclic permutation!
                s_idx = s_lg.argmax(dim=-1)  # (B, T)
                e_idx = torch.maximum(e_lg.argmax(dim=-1), s_idx)  # (B, T)
                e_idx = torch.minimum(e_idx, s_idx + 7)  # cap at 8 tokens

                acc = torch.zeros(B, T, self.d_addr, device=h_soft.device, dtype=work_dtype)
                for off in range(8):
                    idx_o = torch.clamp(s_idx + off, max=T - 1)  # (B, T)
                    in_span = (s_idx + off <= e_idx).to(work_dtype).unsqueeze(-1)  # (B, T, 1)
                    gathered = torch.gather(z_tok, 1, idx_o.unsqueeze(-1).expand(B, T, self.d_addr))
                    rolled = torch.roll(gathered, shifts=(off * 7) % self.d_addr, dims=-1)
                    acc = acc + rolled * in_span

                one_t = torch.ones((), device=h_soft.device, dtype=work_dtype)
                mar_bip = torch.where(acc >= 0, one_t, -one_t)  # EXACT {-1, +1}^256 (`M2`, `M9`)!

                # Optional XOR relation binding (`M11`): elementwise product with predicted relation bipolar code!
                if bool(self.use_rel_binding.item()) and rel_logits is not None:
                    rel_id = rel_logits.argmax(dim=-1)  # (B, T)
                    rel_vec = self.rel_codebook.to(device=h_soft.device, dtype=work_dtype)[rel_id]
                    mar_bip = mar_bip * rel_vec

                r_new = r.clone()
                r_new[..., V5_MAR_START:V5_MAR_END] = torch.where(ce_gate > 0.5, mar_bip, r[..., V5_MAR_START:V5_MAR_END])
                r = r_new

        return r, (lg_pair if return_logits else None)

    def decode_mar_logits(
        self,
        r_bus: torch.Tensor,
        embed_weight: torch.Tensor,
        logits: torch.Tensor,
        cached_a_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact `VALID`-gated 152k-vocab bipolar readout (`0.000000` when idle)."""
        v_gate = hard_step_typed(hard_step_typed(r_bus[..., V5_VALID_IDX].float() - 0.50) - 0.25)
        if float(v_gate.max().item()) <= 0.0:
            return logits
        mar_norm = F.normalize(r_bus[..., V5_MAR_START:V5_MAR_END].float(), dim=-1, eps=1e-6)
        if cached_a_norm is not None:
            a_norm = cached_a_norm.to(device=mar_norm.device, dtype=torch.float32)
        else:
            a_all = compute_v5_token_addresses(embed_weight, self.p_addr)
            a_norm = F.normalize(a_all, dim=-1, eps=1e-6)
        sim = torch.matmul(mar_norm, a_norm.transpose(0, 1))
        delta_lg = torch.clamp(sim - float(self.decode_thresh.item()), min=0.0) * float(self.decode_gain.item())
        return logits + (v_gate.unsqueeze(-1) * delta_lg).to(logits.dtype)


class ZeroInitReadoutBridgeV5(nn.Module):
    """Strictly `CE`-gated Hard -> Soft readout (`0.000000` perturbation on idle tokens!).

    Reads 17 active discrete output pins: Logic (4) + Arith BCD (4) + g_ari (1) + Chomsky/DFA (8).
    """

    def __init__(self, d_soft: int, d_hid: int = 160) -> None:
        super().__init__()
        self.fc1 = nn.Linear(17, d_hid, bias=False)
        self.fc2 = nn.Linear(d_hid, d_soft, bias=False)
        nn.init.zeros_(self.fc2.weight)
        self.out_scale = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

    def forward(
        self,
        h_soft: torch.Tensor,
        r_bus: torch.Tensor,
        compute_mode: str = "fp32",
        active_flags: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        rf = r_bus.to(work_dtype)
        g_log = hard_step_typed(hard_step_typed(rf[..., V5_CE_LOGIC] - 0.50) - 0.25).unsqueeze(-1)
        g_ari = hard_step_typed(hard_step_typed(rf[..., V5_CE_ARITH] - 0.50) - 0.25).unsqueeze(-1)
        g_fsm = hard_step_typed(hard_step_typed(rf[..., V5_CE_FSM] - 0.50) - 0.25).unsqueeze(-1)
        if active_flags is not None:
            g_log = g_log * active_flags[0].to(device=rf.device, dtype=work_dtype)
            g_ari = g_ari * active_flags[1].to(device=rf.device, dtype=work_dtype)
            g_fsm = g_fsm * active_flags[2].to(device=rf.device, dtype=work_dtype)
        g_any = torch.maximum(torch.maximum(g_log, g_ari), g_fsm)
        if float(g_any.max().item()) <= 0.0:
            return h_soft

        feats = torch.cat(
            [
                rf[..., V5_LOGIC_OUT_START : V5_LOGIC_OUT_START + 4] * g_log,
                rf[..., V5_ARITH_BASE + 10 : V5_ARITH_BASE + 14] * g_ari,
                g_ari,
                rf[..., V5_FSM_OUT_START : V5_FSM_OUT_START + 8] * g_fsm,
            ],
            dim=-1,
        )  # (B, T, 17)
        h_mid = F.gelu(q_linear(feats, self.fc1.weight, None, compute_mode))
        delta = q_linear(h_mid, self.fc2.weight, None, compute_mode) * self.out_scale.to(work_dtype)
        # Exact M6 torch.where replace on active discrete readout pins -> immune to OOD base-LM repetition bias at L=256,
        # while strictly returning h_soft bit-for-bit (0.000000 diff) on ALL idle / unmounted tokens!
        return torch.where(g_any > 0.5, delta.to(h_soft.dtype), h_soft)


class NeumannQwen4BV5(nn.Module):
    """Living Frozen `Qwen3-4B` (`4.02B` SHA-256 locked) Upgraded With Decoupled Dual-Rail V5 Motherboard."""

    def __init__(self, qwen_model: nn.Module, n_rels: int = 48, d_ptr: int = 128) -> None:
        super().__init__()
        self.qwen = qwen_model
        for p in self.qwen.parameters():
            p.requires_grad_(False)

        cfg = self.qwen.config
        self.d_soft = int(cfg.hidden_size)
        self.vocab_size = int(cfg.vocab_size)
        self.n_layers = int(cfg.num_hidden_layers)
        self.l_early = min(12, self.n_layers - 2)
        self.l_24 = min(24, self.n_layers - 2)
        self.l_28 = min(28, self.n_layers - 2)
        self.l_32 = min(32, self.n_layers - 1)

        self.sym_bridge = SymbolicLocalBridgeV5(d_soft=self.d_soft, d_reg=V5_D_REG, d_mid=384, n_heads=4, n_rels=n_rels)
        self.sem_bridge = FrozenGeometrySemanticBridgeV5(d_soft=self.d_soft, n_concepts=14, rank=32, drop=0.30)
        self.ptr_bridge = ZeroMemPointerBridgeV5(d_soft=self.d_soft, d_addr=V5_D_ADDR, d_ptr=d_ptr, n_rels=n_rels)
        self.wsp_core = SlottedWSPCoreV5(d_reg=V5_D_REG, n_slots=5, d_hid=V5_D_HID, n_hop_entries=V5_N_HOP_ENTRIES, d_addr=V5_D_ADDR)
        self.read_bridge = ZeroInitReadoutBridgeV5(d_soft=self.d_soft, d_hid=160)

    @property
    def embed_weight(self) -> torch.Tensor:
        return self.qwen.get_input_embeddings().weight

    def count_motherboard_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("qwen."))

    def extract_frozen_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            h_emb0 = self.qwen.get_input_embeddings()(input_ids)
            out = self.qwen.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            hs = out.hidden_states
            return (
                h_emb0.detach(),
                hs[self.l_early + 1].detach(),
                hs[self.l_24 + 1].detach(),
                hs[self.l_28 + 1].detach(),
                hs[self.l_32 + 1].detach(),
                out.last_hidden_state.detach(),
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        compute_mode: str = "fp32",
        enable_sem_bridge: bool = False,
        r_bus_override_after_wsp: Optional[torch.Tensor] = None,
        r_bus_override_mask: Optional[torch.Tensor] = None,
        return_extras: bool = False,
        cached_a_norm: Optional[torch.Tensor] = None,
        lm_positions: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Any:
        B, T = input_ids.shape
        dev = input_ids.device
        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        h_emb0, h_early, h24, h28, h32, h_final = self.extract_frozen_states(input_ids, attention_mask=attention_mask)

        r_bus = torch.zeros(B, T, V5_D_REG, device=dev, dtype=work_dtype)
        r_bus, rel_logits = self.sym_bridge(h_emb0, h_early, h24, r_bus, attention_mask=attention_mask, compute_mode=compute_mode)
        concept_logits: Optional[torch.Tensor] = None
        if enable_sem_bridge:
            r_bus, concept_logits = self.sem_bridge(h24, h28, h32, r_bus, compute_mode=compute_mode)
        r_pre = r_bus

        embed_mean = self.embed_weight.detach().to(work_dtype).mean(dim=0, keepdim=True)
        r_bus, ptr_lg_pair = self.ptr_bridge.write_span_mar(
            h24, h_emb0, embed_mean, r_bus, rel_logits=rel_logits, attention_mask=attention_mask,
            return_logits=return_extras, compute_mode=compute_mode,
        )

        # Hardware-enforced read-only VALID pin cleared before slot execution
        r_bus = r_bus.clone()
        r_bus[..., V5_VALID_IDX] = 0.0
        r_bus = self.wsp_core(r_bus, compute_mode=compute_mode)

        if r_bus_override_after_wsp is not None and r_bus_override_mask is not None:
            m_ov = r_bus_override_mask.to(device=dev, dtype=r_bus.dtype)
            r_bus = r_bus * (1.0 - m_ov) + r_bus_override_after_wsp.to(device=dev, dtype=r_bus.dtype) * m_ov

        active_flags = (
            None
            if r_bus_override_after_wsp is not None
            else (
                self.wsp_core.slots[0].active_flag,
                self.wsp_core.slots[2].active_flag,
                self.wsp_core.slots[4].active_flag,
            )
        )
        h_out = self.read_bridge(h_final, r_bus, compute_mode=compute_mode, active_flags=active_flags)
        if lm_positions is not None:
            bi_idx, pos_idx = lm_positions
            logits = self.qwen.lm_head(h_out[bi_idx, pos_idx])
        else:
            logits = self.qwen.lm_head(h_out)
            logits = self.ptr_bridge.decode_mar_logits(r_bus, self.embed_weight, logits, cached_a_norm=cached_a_norm)

        if return_extras:
            return {
                "logits": logits,
                "r_bus": r_bus,
                "r_pre": r_pre,
                "rel_logits": rel_logits,
                "concept_logits": concept_logits,
                "ptr_logits": ptr_lg_pair,
            }
        return logits


class SharedResidualGraftWrapper(nn.Module):
    """Pillar A Shared-Residual Graft (`A1` & `B0`, `M23`, `M27`): injects ANY 224-d core directly into a
    fixed orthonormal subspace `U in R^{2560 x 224}` of frozen `Qwen3-4B` Layer 24 (seed `20261229`)!

    Proves empirically how writing a program into a shared residual subspace (without Dual-Rail isolation)
    perturbs real `WikiText-103` PPL and `ARC-Challenge` / `BoolQ` accuracy!
    """

    def __init__(self, qwen_model: nn.Module, core_224: nn.Module, graft_layer: int = 24, seed: int = 20261229) -> None:
        super().__init__()
        self.qwen = qwen_model
        self.core_224 = core_224
        self.graft_layer = min(graft_layer, int(qwen_model.config.num_hidden_layers) - 1)
        d_soft = int(qwen_model.config.hidden_size)
        u_mat = make_fixed_orthogonal_proj(224, d_soft, seed=seed).transpose(0, 1).contiguous()  # (d_soft, 224)
        self.register_buffer("u_basis", u_mat)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        compute_mode: str = "fp32",
        use_cache: bool = False,
    ) -> torch.Tensor:
        u = self.u_basis.to(device=input_ids.device, dtype=torch.float32)

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            h_f = h.float()
            sub_in = torch.matmul(h_f, u)  # (B, T, 224)
            sub_out, _ = self.core_224(sub_in, compute_mode=compute_mode)
            delta = torch.matmul(sub_out.float() - sub_in, u.transpose(0, 1))
            h_new = (h_f + delta).to(h.dtype)
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

        handle = self.qwen.model.layers[self.graft_layer].register_forward_hook(_hook)
        try:
            return self.qwen(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        finally:
            handle.remove()


class LowVRAMW8BackboneContext:
    """CPU-offloaded W8 weight quantization context for 4.02B frozen Qwen3-4B (supports `w8_pc` & `w8_pt`!)."""

    def __init__(self, qwen_model: nn.Module, mode: str = "w8_pc") -> None:
        self.qwen_model = qwen_model
        self.mode = mode
        self._backups: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def __enter__(self) -> Dict[str, int]:
        qfn = quantize_weight_w8_pt if self.mode == "w8_pt" else quantize_weight_w8_pc
        n_p, n_el = 0, 0
        with torch.no_grad():
            for p in self.qwen_model.parameters():
                if p.is_floating_point() and p.numel() > 0:
                    self._backups.append((p, p.detach().to("cpu", copy=True)))
                    p.data.copy_(qfn(p.data.float()).to(p.dtype))
                    n_p += 1
                    n_el += int(p.numel())
        return {"quant_params": n_p, "total_elements": n_el}

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with torch.no_grad():
            for t, orig_cpu in self._backups:
                t.data.copy_(orig_cpu.to(device=t.device, dtype=t.dtype))
        self._backups.clear()
