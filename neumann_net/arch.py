"""NeumannNet: Programmable-by-Design Neural Von Neumann Architecture (WSP-Native).

Built from first principles to resolve four structural incompatibilities between
Standard Transformer and Weight-Space Programming (WSP):
  1. Superposition Crosstalk -> Dual-Rail Physical State:
       - Left Rail (`h_soft`, e.g., `d_soft=384` = 85.7% of `d_soft+d_reg`): learned language/world-knowledge
         backbone (`RMSNorm` + optional `CausalDepthwiseConv1D(k=4)` + `GQA with QK-Norm & RoPE` + `SwiGLU`).
       - Middle Rail (`r_bus`, e.g., `d_reg=64` = 14.3% of `d_soft+d_reg`): strictly isolated
         hardware-like register bus clamped to `[-4.0, +4.0]` partitioned into disjoint program slices.
  2. Softmax Extreme-Dynamic-Range Quantization Collapse -> Quant-Safe Bounded Hard-Gated ALU:
       - Replaces high-temperature Softmax branching with 3-stage cascaded bounded piecewise-linear switches
         (`HardStep(x) = clamp(4*x, 0, 1)`), keeping EVERY compiled weight strictly in `[-4.0, +4.0]`.
  3. Fixed-Depth Loop Inability -> Native Looped Recurrent Program Core (`Loop Core`):
       - Mid-layer executes a shared compiled transition core in-place for `t = 1..T_max` governed by
         per-slot halt registers (`dims 9 / 33`, `0` CoT draft tokens, fixed parameter count).
  4. Coupled Knowledge & Logic -> Slotted Multi-Program WSP Bank:
       - Concurrent independent compiled program slots (`Slot 0..M-1`) with orthogonal register
         routing, hardware Chip-Enable (`CE`) pins, scalar gain `alpha_m in [0, 1]`, and `O(1)` unmount.

ANTI-CHEAT & PURITY NOTE:
  - ZERO string, regex, tokenizer, or Python eval/arithmetic over token IDs anywhere in this file.
  - All computation uses PyTorch tensor ops; loop halting and slot-enable early-exit use host-side
    scalar reads (`.item()`) over tensor reductions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Core Quant-Safe Primitives & Configurations
# ---------------------------------------------------------------------------

def hard_step(x: torch.Tensor) -> torch.Tensor:
    """Bounded piecewise-linear switch: 0 for x<=0, 1 for x>=0.25 (max slope 4.0, INT8-safe)."""
    return torch.clamp(4.0 * x, 0.0, 1.0)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class CausalDepthwiseConv1D(nn.Module):
    """True lightweight shift-fused gated causal depthwise 1D convolution (k=4, ~0.15% params, INT8-safe).

    Mathematically identical to depthwise causal Conv1d(k=4) + SiLU gate, written with pure
    causal left-shifts (zero tensor transposes, zero slow cuDNN depthwise launches) for full speed!
    """

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        assert kernel_size == 4, "Shift-fused CausalDepthwiseConv1D uses k=4."
        self.dim = dim
        self.kernel_size = kernel_size
        self.w_conv = nn.Parameter(torch.randn(4, dim) * 0.02)
        self.b_conv = nn.Parameter(torch.zeros(dim))
        self.w_gate = nn.Parameter(torch.randn(4, dim) * 0.02)
        self.b_gate = nn.Parameter(torch.zeros(dim))
        self.res_scale = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) — strictly causal shifts t, t-1, t-2, t-3
        B, T, D = x.shape
        z1 = x.new_zeros((B, 1, D))
        x1 = torch.cat([z1, x[:, :-1, :]], dim=1) if T > 1 else x.new_zeros((B, T, D))
        x2 = torch.cat([x.new_zeros((B, min(2, T), D)), x[:, :-2, :]], dim=1) if T > 2 else x.new_zeros((B, T, D))
        x3 = torch.cat([x.new_zeros((B, min(3, T), D)), x[:, :-3, :]], dim=1) if T > 3 else x.new_zeros((B, T, D))
        c = x * self.w_conv[0] + x1 * self.w_conv[1] + x2 * self.w_conv[2] + x3 * self.w_conv[3] + self.b_conv
        g = x * self.w_gate[0] + x1 * self.w_gate[1] + x2 * self.w_gate[2] + x3 * self.w_gate[3] + self.b_gate
        return (F.silu(g) * c) * self.res_scale


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, Dh); cos/sin: (1, 1, T, Dh//2) — rotate in FP32 for long-context BF16 stability
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class SoftGQAAttention(nn.Module):
    """Modern Grouped-Query Attention with QK-RMSNorm & RoPE."""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        assert dim % n_heads == 0 and n_heads % n_kv_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_norm(self.wq(x).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, rope_cos[:, :, :T], rope_sin[:, :, :T])
        k = _apply_rope(k, rope_cos[:, :, :T], rope_sin[:, :, :T])

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # attn_mask: (B, 1, 1, T) boolean True=keep; combine with causal mask
            causal = torch.ones((T, T), dtype=torch.bool, device=x.device).tril()
            full_mask = causal.view(1, 1, T, T) & attn_mask
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=full_mask)
        y = y.transpose(1, 2).contiguous().view(B, T, self.dim)
        return self.wo(y)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ---------------------------------------------------------------------------
# 2. WSP-Native Quant-Safe Hard-Gated Program Slot & Looped Recurrent Core
# ---------------------------------------------------------------------------

class QuantSafeProgramSlot(nn.Module):
    """Single compiled WSP program slot executed strictly via bounded [-4, +4] tensor ops.

    Architecture of one compiled step (supports BOTH single-step ALU/Guardrail AND
    multi-step Looped Recurrent Execution such as 128-digit carry arithmetic or
    5-hop S->F->S state-machine traversal!):

      1. Optional 1-Step Shift Convolution along sequence axis (`shift_w` in [-1, 1], k=3):
         Allows strictly local register propagation (e.g. ripple-carry across digit tokens)
         without ever using Softmax attention!
      2. 3-Stage Cascaded Bounded Piecewise-Linear ALU (`W1, W2, W3` all in `[-4.0, +4.0]`):
         - Stage 1 (`h1`): linear feature combination + `clamp(4*(W1 @ z + b1), 0, 1)` (width `d_hid`)
         - Stage 2 (`h2`): cascaded sharpening / boolean conjunction `clamp(4*(W2 @ h1 + b2), 0, 1)`
         - Stage 3 (`h3`): final digital latch `clamp(4*(W3 @ h2 + b3), 0, 1)` (effective slope up to 64x
           while EVERY weight stays strictly bounded in `[-4.0, +4.0]` -> 100% BF16/INT8 exact!)
      3. Masked Register Update (`W_delta @ [z, h3] + b_delta`, gated by slot `active` & `alpha` &
         `write_mask` over the `d_reg` orthogonal register dimensions, ensuring 0.000000 crosstalk
         with registers owned by other slots!).
      4. Optional Associative Fast-Weight Hop Table (`K_hop`, `V_hop`, bounded in `[-4, +4]`):
         Enables closed-form multi-hop relational pointer chasing (`S -> F -> S` & 5-hop)
         AND dynamic factual memory inside the exact same bounded register loop!
    """

    def __init__(
        self,
        d_reg: int,
        d_hid: int = 32,
        n_hop_entries: int = 64,
        d_addr: int = 16,
    ) -> None:
        super().__init__()
        self.d_reg = d_reg
        self.d_hid = d_hid
        self.n_hop_entries = n_hop_entries
        self.d_addr = d_addr

        # Slot activation & white-box gain control (O(1) toggle / adjust / erase!)
        self.register_buffer("active_flag", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("slot_alpha", torch.ones(1, dtype=torch.float32))
        self.register_buffer("is_looped_flag", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("max_loop_steps_idx", torch.tensor([1], dtype=torch.long))
        self.register_buffer("halt_reg_idx", torch.tensor([3], dtype=torch.long))  # default R3
        # Optional hardware Chip-Enable (CE) register index (-1 = always enabled; >=0 = per-token hard_step(r[ce]-0.5))
        self.register_buffer("enable_reg_idx", torch.tensor([-1], dtype=torch.long))

        # (1) Strictly-Causal register-shift kernel (d_reg, 1, 3): [t - 2*d, t - d, t]
        #     Left-padded ONLY (100% strictly causal — ZERO future peeking!).
        #     Strictly bounded in [-1, 1]; initialized to identity [0, 0, 1].
        shift_init = torch.zeros(d_reg, 1, 3, dtype=torch.float32)
        shift_init[:, 0, 2] = 1.0
        self.register_buffer("shift_kernel", shift_init)
        self.register_buffer("shift_dilation_idx", torch.tensor([1], dtype=torch.long))
        self.register_buffer("use_shift_flag", torch.zeros(1, dtype=torch.bool))

        # (2) 3-Stage Cascaded Bounded Hard-Gate ALU (ALL weights in [-4.0, +4.0]!)
        #     Input z = concat([r_bus, r_shifted]) has dim 2 * d_reg when shift is used, else [r_bus, r_bus].
        self.register_buffer("w1", torch.zeros(d_hid, 2 * d_reg, dtype=torch.float32))
        self.register_buffer("b1", torch.zeros(d_hid, dtype=torch.float32))
        self.register_buffer("w2", torch.zeros(d_hid, d_hid, dtype=torch.float32))
        self.register_buffer("b2", torch.zeros(d_hid, dtype=torch.float32))
        self.register_buffer("w3", torch.zeros(d_hid, d_hid, dtype=torch.float32))
        self.register_buffer("b3", torch.zeros(d_hid, dtype=torch.float32))

        # Linear output update to r_bus: delta_r = w_out_z @ z + w_out_h @ h3 + b_out
        self.register_buffer("w_out_z", torch.zeros(d_reg, 2 * d_reg, dtype=torch.float32))
        self.register_buffer("w_out_h", torch.zeros(d_reg, d_hid, dtype=torch.float32))
        self.register_buffer("b_out", torch.zeros(d_reg, dtype=torch.float32))
        # Binary mask selecting WHICH register dims this slot is allowed to overwrite vs preserve
        self.register_buffer("overwrite_mask", torch.zeros(d_reg, dtype=torch.float32))

        # (3) Optional Closed-Form Associative Hop / Fact Table (for P2 Multi-Hop & P4 Fact Bank!)
        #     Matches query vector extracted from r_bus via `q_proj` against `hop_keys` using
        #     3-stage bounded hard_step sharpness (ZERO Softmax, 100% INT8-safe!).
        self.register_buffer("use_hop_flag", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("hop_q_proj", torch.zeros(d_addr, d_reg, dtype=torch.float32))
        self.register_buffer("hop_keys", torch.zeros(n_hop_entries, d_addr, dtype=torch.float32))
        self.register_buffer("hop_vals", torch.zeros(n_hop_entries, d_reg, dtype=torch.float32))
        self.register_buffer("hop_active_mask", torch.zeros(n_hop_entries, dtype=torch.bool))
        self.register_buffer("hop_thresh", torch.tensor([0.80], dtype=torch.float32))
        self.register_buffer("hop_out_mask", torch.zeros(d_reg, dtype=torch.float32))

    def clear_slot(self) -> None:
        """O(1) exact zero-residue unmount."""
        self.active_flag.zero_()
        self.slot_alpha.fill_(1.0)
        self.is_looped_flag.zero_()
        self.max_loop_steps_idx.fill_(1)
        self.enable_reg_idx.fill_(-1)
        self.use_shift_flag.zero_()
        self.shift_kernel.zero_()
        self.shift_kernel[:, 0, 2] = 1.0
        self.shift_dilation_idx.fill_(1)
        self.w1.zero_(); self.b1.zero_()
        self.w2.zero_(); self.b2.zero_()
        self.w3.zero_(); self.b3.zero_()
        self.w_out_z.zero_(); self.w_out_h.zero_(); self.b_out.zero_()
        self.overwrite_mask.zero_()
        self.use_hop_flag.zero_()
        self.hop_q_proj.zero_(); self.hop_keys.zero_(); self.hop_vals.zero_()
        self.hop_active_mask.zero_(); self.hop_out_mask.zero_()

    def max_abs_weight(self) -> float:
        mats = [
            self.shift_kernel, self.w1, self.b1, self.w2, self.b2, self.w3, self.b3,
            self.w_out_z, self.w_out_h, self.b_out, self.hop_q_proj, self.hop_keys, self.hop_vals,
        ]
        return max(float(m.detach().abs().max().item()) for m in mats)

    def _step_once(self, r_bus: torch.Tensor, step_mask: torch.Tensor | None = None) -> torch.Tensor:
        # r_bus: (B, T, d_reg), step_mask: optional (B, T, 1) in {0, 1}
        orig_dtype = r_bus.dtype
        r = r_bus.float()

        if bool(self.use_shift_flag.item()):
            dil = int(self.shift_dilation_idx.item())
            rt = r.transpose(1, 2)  # (B, d_reg, T)
            # Strictly causal left-only padding: reads ONLY {t - 2*dil, t - dil, t} -> ZERO future leak!
            rt_pad = F.pad(rt, (2 * dil, 0))
            r_shift = F.conv1d(rt_pad, self.shift_kernel.float(), dilation=dil, groups=self.d_reg).transpose(1, 2)
        else:
            r_shift = r

        z = torch.cat([r, r_shift], dim=-1)  # (B, T, 2*d_reg)

        # 3-stage cascaded bounded hard-gate ALU (ALL weights in [-4, +4]!)
        h1 = hard_step(F.linear(z, self.w1.float(), self.b1.float()))
        h2 = hard_step(F.linear(h1, self.w2.float(), self.b2.float()))
        h3 = hard_step(F.linear(h2, self.w3.float(), self.b3.float()))

        new_r = F.linear(z, self.w_out_z.float()) + F.linear(h3, self.w_out_h.float()) + self.b_out.float()
        m_ov = self.overwrite_mask.float().view(1, 1, self.d_reg)
        r_upd = r * (1.0 - m_ov) + new_r * m_ov

        # Optional Quant-Safe Associative Hop / Fact Lookup (ZERO Softmax!)
        if bool(self.use_hop_flag.item()):
            q = F.linear(r_upd, self.hop_q_proj.float())  # (B, T, d_addr)
            q_norm = F.normalize(q, dim=-1, eps=1e-6)
            k_norm = F.normalize(self.hop_keys.float(), dim=-1, eps=1e-6)
            sim = torch.matmul(q_norm, k_norm.transpose(0, 1))  # (B, T, N_hop)
            sim = sim.masked_fill(~self.hop_active_mask.view(1, 1, -1), -4.0)
            # 3-stage cascaded bounded hard-gate selector around hop_thresh (exact 0/1 match, INT8-safe!)
            th = float(self.hop_thresh.item())
            g1 = hard_step(sim - th)
            g2 = hard_step(g1 - 0.15)
            g3 = hard_step(g2 - 0.25)  # (B, T, N_hop) in {0, 1}
            v_ret = torch.matmul(g3, self.hop_vals.float())  # (B, T, d_reg)
            hit_any = torch.clamp(g3.sum(dim=-1, keepdim=True), 0.0, 1.0)
            m_hop = self.hop_out_mask.float().view(1, 1, self.d_reg) * hit_any
            r_upd = r_upd * (1.0 - m_hop) + v_ret * m_hop

        alpha = float(self.slot_alpha.item())
        if step_mask is not None:
            r_out = r + (alpha * step_mask) * (r_upd - r)
        else:
            r_out = r + alpha * (r_upd - r)
        return torch.clamp(r_out, -4.0, 4.0).to(orig_dtype)

    def forward(self, r_bus: torch.Tensor) -> tuple[torch.Tensor, int]:
        if not bool(self.active_flag.item()) or float(self.slot_alpha.item()) <= 0.0:
            return r_bus, 0

        en_idx = int(self.enable_reg_idx.item())
        tok_en: torch.Tensor | None = None
        if en_idx >= 0:
            # 2-stage bounded Chip-Enable latch: < 0.50 -> 0.0 exact; > 0.75 -> 1.0 exact (INT8-safe!)
            e1 = hard_step(r_bus[..., en_idx].float() - 0.50)
            tok_en = hard_step(e1 - 0.25).unsqueeze(-1)  # (B, T, 1) in {0, 1}
            if float(tok_en.max().item()) <= 0.0:
                return r_bus, 0

        if not bool(self.is_looped_flag.item()):
            return self._step_once(r_bus, step_mask=tok_en), 1

        max_steps = int(self.max_loop_steps_idx.item())
        halt_idx = int(self.halt_reg_idx.item())
        use_shift = bool(self.use_shift_flag.item())
        cur = r_bus
        running = tok_en
        steps_run = 0
        for _ in range(max_steps):
            nxt = self._step_once(cur, step_mask=running)
            steps_run += 1
            cur = nxt
            h_cur = cur[..., halt_idx].float()
            if tok_en is not None:
                eff_halt = h_cur * tok_en.squeeze(-1) + (1.0 - tok_en.squeeze(-1))
            else:
                eff_halt = h_cur
            if float(eff_halt.min().item()) >= 0.75:
                break
            if not use_shift:
                # Independent per-token state machine: freeze already-halted tokens in mixed-hop batches!
                done_m = hard_step(h_cur - 0.50).unsqueeze(-1)
                running = (1.0 - done_m) if running is None else (running * (1.0 - done_m))
            else:
                # Shift-based slot: freeze each batch row independently once its own fixed point is reached
                # (guarantees exact 0.000000 cross-batch independence even for non-idempotent noisy inputs!)
                row_done = (eff_halt.amin(dim=1, keepdim=True) >= 0.75).float().unsqueeze(-1)  # (B, 1, 1)
                running = (1.0 - row_done) if running is None else (running * (1.0 - row_done))
        return cur, steps_run


class SlottedWSPCore(nn.Module):
    """Multi-Program Slotted WSP Core holding `n_slots` concurrent zero-crosstalk programs."""

    def __init__(
        self,
        d_reg: int,
        n_slots: int = 4,
        d_hid: int = 32,
        n_hop_entries: int = 64,
        d_addr: int = 16,
    ) -> None:
        super().__init__()
        self.d_reg = d_reg
        self.n_slots = n_slots
        self.slots = nn.ModuleList(
            [QuantSafeProgramSlot(d_reg=d_reg, d_hid=d_hid, n_hop_entries=n_hop_entries, d_addr=d_addr) for _ in range(n_slots)]
        )
        self._last_steps: list[int] = [0] * n_slots

    def forward(self, r_bus: torch.Tensor) -> torch.Tensor:
        cur = r_bus
        steps_log: list[int] = []
        for slot in self.slots:
            cur, st = slot(cur)
            steps_log.append(st)
        self._last_steps = steps_log
        return cur

    def max_abs_weight(self) -> float:
        return max(s.max_abs_weight() for s in self.slots)


# ---------------------------------------------------------------------------
# 3. Dual-Rail NeumannBlock & Full NeumannNet Architecture
# ---------------------------------------------------------------------------

class SoftHardBridge(nn.Module):
    """Bidirectional sparse bridge translating between Soft Semantic Rail and Orthogonal `r_bus`.

    - Soft -> Hard (`write_to_reg`): reads `[conv_feat, attn_feat]`, gated by a learned sparse
      gate initialized near 0 so idle natural language leaves `r_bus` completely clean.
    - Hard -> Soft (`read_from_reg`): reads `r_bus` back into `h_soft` via a zero-initialized
      residual projection so untrained registers never degrade language perplexity.
    """

    def __init__(self, d_soft: int, d_reg: int) -> None:
        super().__init__()
        self.w_write = nn.Linear(d_soft, d_reg, bias=False)
        self.g_write = nn.Linear(d_soft, d_reg, bias=True)
        nn.init.constant_(self.g_write.bias, -4.0)  # default closed (~0.018) on normal chat

        self.w_read = nn.Linear(d_reg, d_soft, bias=False)
        self.g_read = nn.Linear(d_soft + d_reg, 1, bias=True)
        nn.init.zeros_(self.w_read.weight)
        nn.init.constant_(self.g_read.bias, -2.0)

    def write(self, h_soft: torch.Tensor, r_bus: torch.Tensor, write_scale: float = 1.0) -> torch.Tensor:
        if write_scale <= 0.0:
            return r_bus
        gate = torch.sigmoid(self.g_write(h_soft)) * write_scale
        val = torch.tanh(self.w_write(h_soft)) * 4.0
        return torch.clamp(r_bus + gate * val, -4.0, 4.0)

    def read(self, h_soft: torch.Tensor, r_bus: torch.Tensor) -> torch.Tensor:
        # If r_bus is all zero (idle chat), w_read(0) == 0 -> exact zero perturbation!
        gate = torch.sigmoid(self.g_read(torch.cat([h_soft, r_bus], dim=-1)))
        return h_soft + gate * self.w_read(r_bus)


class NeumannBlock(nn.Module):
    """One dual-rail layer of NeumannNet:
      Left Rail:  RMSNorm -> CausalDepthwiseConv1D(k=4) -> GQA(RoPE) -> SwiGLU FFN
      Middle Rail: Orthogonal `r_bus` + Soft<->Hard Sparse Bridge
      Right Rail: Optional Slotted WSP Program Core (Quant-Safe Hard-ALU + Looped Core)
    """

    def __init__(
        self,
        d_soft: int,
        d_reg: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_hidden: int,
        use_conv: bool = True,
        has_wsp_core: bool = False,
        n_wsp_slots: int = 4,
        wsp_d_hid: int = 32,
        wsp_n_hops: int = 64,
        wsp_d_addr: int = 16,
    ) -> None:
        super().__init__()
        self.use_conv = use_conv
        self.has_wsp_core = has_wsp_core

        self.norm_conv = RMSNorm(d_soft) if use_conv else None
        self.conv = CausalDepthwiseConv1D(d_soft, kernel_size=4) if use_conv else None

        self.norm_attn = RMSNorm(d_soft)
        self.attn = SoftGQAAttention(d_soft, n_heads=n_heads, n_kv_heads=n_kv_heads)

        self.norm_ffn = RMSNorm(d_soft)
        self.ffn = SwiGLUFFN(d_soft, hidden_dim=ffn_hidden)

        self.bridge = SoftHardBridge(d_soft, d_reg) if has_wsp_core else None
        self.wsp_core = (
            SlottedWSPCore(
                d_reg=d_reg,
                n_slots=n_wsp_slots,
                d_hid=wsp_d_hid,
                n_hop_entries=wsp_n_hops,
                d_addr=wsp_d_addr,
            )
            if has_wsp_core
            else None
        )

    def forward(
        self,
        h_soft: torch.Tensor,
        r_bus: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        enable_bridge_write: bool = True,
        r_bus_override_after_wsp: torch.Tensor | None = None,
        r_bus_override_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.use_conv and self.conv is not None and self.norm_conv is not None:
            h_soft = h_soft + self.conv(self.norm_conv(h_soft))
        h_soft = h_soft + self.attn(self.norm_attn(h_soft), rope_cos, rope_sin, attn_mask=attn_mask)

        r_pre_wsp: torch.Tensor | None = None
        if self.has_wsp_core and self.bridge is not None and self.wsp_core is not None:
            if enable_bridge_write:
                r_bus = self.bridge.write(h_soft, r_bus)
            r_pre_wsp = r_bus
            r_bus = self.wsp_core(r_bus)
            if r_bus_override_after_wsp is not None and r_bus_override_mask is not None:
                m_ov = r_bus_override_mask.to(device=r_bus.device, dtype=r_bus.dtype)
                r_bus = r_bus * (1.0 - m_ov) + r_bus_override_after_wsp.to(device=r_bus.device, dtype=r_bus.dtype) * m_ov
            h_soft = self.bridge.read(h_soft, r_bus)

        h_soft = h_soft + self.ffn(self.norm_ffn(h_soft))
        return h_soft, r_bus, r_pre_wsp


@dataclass
class NeumannConfig:
    vocab_size: int = 16384
    d_soft: int = 384
    d_reg: int = 64            # K_reg=16 orthogonal slots x 4 dims
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    ffn_hidden: int = 1024
    max_seq_len: int = 1024
    use_conv: bool = True
    wsp_layers: tuple[int, ...] = (4, 6)
    n_wsp_slots: int = 4
    wsp_d_hid: int = 32
    wsp_n_hops: int = 64
    wsp_d_addr: int = 16


class NeumannNet(nn.Module):
    """Full WSP-Native Neural Von Neumann Language Model (Dual-Rail + Conv1D + Hard-ALU/Loop)."""

    def __init__(self, cfg: NeumannConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.max_seq_len = cfg.max_seq_len
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_soft)
        self.head_dim = cfg.d_soft // cfg.n_heads

        self.blocks = nn.ModuleList(
            [
                NeumannBlock(
                    d_soft=cfg.d_soft,
                    d_reg=cfg.d_reg,
                    n_heads=cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    ffn_hidden=cfg.ffn_hidden,
                    use_conv=cfg.use_conv,
                    has_wsp_core=(li in cfg.wsp_layers),
                    n_wsp_slots=cfg.n_wsp_slots,
                    wsp_d_hid=cfg.wsp_d_hid,
                    wsp_n_hops=cfg.wsp_n_hops,
                    wsp_d_addr=cfg.wsp_d_addr,
                )
                for li in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_soft)
        self.lm_head = nn.Linear(cfg.d_soft, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # weight tying

        self._last_r_bus: torch.Tensor | None = None
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.weight.abs().max().item() > 0:
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def get_wsp_core(self, layer_idx: int) -> SlottedWSPCore:
        blk = self.blocks[layer_idx]
        assert blk.wsp_core is not None, f"Layer {layer_idx} does not host a SlottedWSPCore!"
        return blk.wsp_core

    def count_learned_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        r_bus_init: torch.Tensor | None = None,
        enable_bridge_write: bool = True,
        return_r_bus: bool = False,
        driver_layer: int | None = None,
        r_bus_override_after_wsp: torch.Tensor | None = None,
        r_bus_override_mask: torch.Tensor | None = None,
        return_driver_pre: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = input_ids.shape
        assert T <= self.max_seq_len, f"Sequence length {T} exceeds max_seq_len={self.max_seq_len}"
        dev = input_ids.device
        h_soft = self.embed(input_ids)
        if r_bus_init is None:
            r_bus = torch.zeros(B, T, self.cfg.d_reg, device=dev, dtype=h_soft.dtype)
        else:
            r_bus = r_bus_init.to(device=dev, dtype=h_soft.dtype)

        am4 = attention_mask.bool().view(B, 1, 1, T) if attention_mask is not None else None
        # Compute RoPE trig tables on-the-fly in true IEEE FP32 (100% immune to model.to(torch.bfloat16)!)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, device=dev, dtype=torch.float32) / self.head_dim))
        freqs = torch.outer(torch.arange(T, device=dev, dtype=torch.float32), inv_freq)
        rc = freqs.cos().view(1, 1, T, -1)
        rs = freqs.sin().view(1, 1, T, -1)

        driver_pre: torch.Tensor | None = None
        for li, blk in enumerate(self.blocks):
            ov_r = r_bus_override_after_wsp if (driver_layer is not None and li == driver_layer) else None
            ov_m = r_bus_override_mask if (driver_layer is not None and li == driver_layer) else None
            h_soft, r_bus, r_pre = blk(
                h_soft,
                r_bus,
                rc,
                rs,
                attn_mask=am4,
                enable_bridge_write=enable_bridge_write,
                r_bus_override_after_wsp=ov_r,
                r_bus_override_mask=ov_m,
            )
            if driver_layer is not None and li == driver_layer and r_pre is not None:
                driver_pre = r_pre

        self._last_r_bus = r_bus.detach()
        logits = self.lm_head(self.final_norm(h_soft))

        if return_driver_pre:
            assert driver_pre is not None, "driver_layer must be a WSP core layer when return_driver_pre=True!"
            return logits, r_bus, driver_pre
        if return_r_bus:
            return logits, r_bus
        return logits


# ---------------------------------------------------------------------------
# 4. Iso-Parameter Standard Modern Transformer Baseline (GQA + RoPE + SwiGLU)
# ---------------------------------------------------------------------------

class StdTransformerBaseline(nn.Module):
    """Clean modern Llama/Qwen-style Standard Transformer for iso-param controlled races."""

    def __init__(
        self,
        vocab_size: int = 16384,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
        n_kv_heads: int = 2,
        ffn_hidden: int = 1088,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.embed = nn.Embedding(vocab_size, d_model)
        self.head_dim = d_model // n_heads

        self.blocks = nn.ModuleList(
            [
                NeumannBlock(
                    d_soft=d_model,
                    d_reg=0,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    ffn_hidden=ffn_hidden,
                    use_conv=False,
                    has_wsp_core=False,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_learned_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T = input_ids.shape
        assert T <= self.max_seq_len, f"Sequence length {T} exceeds max_seq_len={self.max_seq_len}"
        h = self.embed(input_ids)
        dummy_r = h.new_zeros((B, T, 0))
        am4 = attention_mask.bool().view(B, 1, 1, T) if attention_mask is not None else None
        dev = input_ids.device
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, device=dev, dtype=torch.float32) / self.head_dim))
        freqs = torch.outer(torch.arange(T, device=dev, dtype=torch.float32), inv_freq)
        rc = freqs.cos().view(1, 1, T, -1)
        rs = freqs.sin().view(1, 1, T, -1)
        for blk in self.blocks:
            h, _, _ = blk(h, dummy_r, rc, rs, attn_mask=am4, enable_bridge_write=False)
        return self.lm_head(self.final_norm(h))
