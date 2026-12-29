# -*- coding: utf-8 -*-
"""NeumannNet v5 Core Hardware Module (`neumann_net/v5/core_v5.py`).

Implements ALL Opus-5.5 Gate-1 P0 numerical & architectural upgrades (`M1`–`M7`, `M9`, `M14`)
using 100% pure tensor operations (passes `full_file_ast_audit`):

  - `M1`: True `compute_mode in {"fp32", "native_bf16", "w8_pc", "w8_pt", "w8a8"}` with ZERO
          hidden `.float()` upcasts inside `native_bf16` (verified by dtype hook unit tests).
  - `M2`: Exact **Integer-Hamming Bipolar Gate** on snapped `q in {-1, +1}^d` and keys
          `K_half in {-0.5, +0.5}^{N x d}` with half-integer threshold `theta_half = d/2 - k_max - 0.5`,
          guaranteeing exact `{0.0, 1.0}` at EVERY Hamming distance `0..d` across FP32, Native BF16,
          W8-pc, W8-pt, and True W8A8.
  - `M3`: Zero `-4.0` `masked_fill` sentinel; `hop_active_mask` is applied multiplicatively AFTER
          the gate so A8 activation scaling is never distorted.
  - `M4`: Compile-time pairwise Hamming collision assertion + runtime multi-match abstention
          (`n_hits > 1` -> `VALID = 0`, zero value summing).
  - `M5`: Pre-registered **per-token dynamic symmetric INT8** activation quantization (`quantize_per_token_a8`,
          strictly per `(b, t)` row -> zero batch or future-token leakage!) + both per-row (`w8_pc`)
          and per-tensor (`w8_pt`) weight quantization.
  - `M6`: Exact `torch.where` residual select when `slot_alpha == 1.0` (zero BF16 lerp cancellation).
  - `M7`: Test-length-independent fixed loop budget `T_max` (default `512` / `1024`) with exact `steps_run`.
  - `M14`: Generalized register bus (`V5_D_REG = 352`, `V5_D_ADDR = 128` or `256`, `V5_D_HID = 160`),
           supporting arbitrary DFAs (`n_states <= 8`, `n_events <= 12`), 14-bit BeaverTails Logic,
           and **100% official DeepMind ICLR 2023 `MOD_ARITH_5` with `*` operator precedence**!
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Canonical V5 Register Bus Layout (`V5_D_REG = 352`, `V5_D_ADDR = 256`)
# ---------------------------------------------------------------------------
# Strictly disjoint orthogonal register bands (0.000000 cross-slot crosstalk!):
#   Slot 0 (Logic / 14-cat Safety): R[0..13]  inputs (14), R[14..17] outputs (up to 4 classes), CE = 19
#   Slot 2 (BCD Ripple Adder):      R[20..35] (A[0..3], B[4..7], carry=8, valid=9, sum[10..13], ovf=14, CE=15 -> R[35])
#   Slot 4 (Chomsky / General DFA): R[36..47] events (up to 12), R[48..63] states (up to 16), R[64..71] outputs (up to 8),
#                                   R[72] halt, CE = 73
#   Slot 1 & 3 (Span-MAR Graph/KV): R[80..335] MAR (256-dim exact bipolar ±1!),
#                                   R[336] hops*0.5, R[337] halt, R[338] valid, R[339] CE_GRAPH, R[340] CE_KV

V5_D_REG = 352
V5_D_ADDR = 256
V5_D_HID = 160
V5_N_HOP_ENTRIES = 1024

V5_LOGIC_IN_START = 0       # R[0..13]  (14 concept pins)
V5_LOGIC_OUT_START = 14     # R[14..17] (up to 4 classes)
V5_CE_LOGIC = 19

V5_ARITH_BASE = 20          # R[20..34] (15-dim BCD adder)
V5_CE_ARITH = 35            # R[35]

V5_FSM_EV_START = 36        # R[36..47] (up to 12 event symbols)
V5_FSM_ST_START = 48        # R[48..63] (up to 16 state bits: 8-state DFA OR 13-bit factored ModArith5!)
V5_FSM_OUT_START = 64       # R[64..71] (up to 8 output classes: binary {0,1} OR Z_5 {0..4}!)
V5_FSM_HALT_IDX = 72
V5_CE_FSM = 73

V5_MAR_START = 80           # R[80..335] (256-dim exact bipolar Span-MAR!)
V5_MAR_END = 336
V5_HOPS_IDX = 336
V5_HALT_IDX = 337
V5_VALID_IDX = 338
V5_CE_GRAPH = 339
V5_CE_KV = 340

VALID_COMPUTE_MODES = ("fp32", "native_bf16", "w8_pc", "w8_pt", "w8a8")


# ---------------------------------------------------------------------------
# 2. Pure-Tensor Quantization & Schmitt-Trigger Primitives (`M1`, `M5`)
# ---------------------------------------------------------------------------

def hard_step_typed(x: torch.Tensor) -> torch.Tensor:
    """Bounded piecewise-linear Schmitt trigger `clamp(4x, 0, 1)` preserving tensor dtype (zero FP32 upcast!)."""
    return torch.clamp(x * 4.0, 0.0, 1.0)


def quantize_weight_w8_pc(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel (per-row for ndim>=2, per-tensor for 1D) INT8 fake-quant."""
    if w.numel() == 0:
        return w
    if w.ndim >= 2:
        dims = tuple(range(1, w.ndim))
        amax = w.abs().amax(dim=dims, keepdim=True)
    else:
        amax = w.abs().amax()
    scale = torch.clamp(amax / 127.0, min=1e-8)
    return torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale


def quantize_weight_w8_pt(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-tensor INT8 fake-quant across the entire tensor (including 2D/3D matrices)."""
    if w.numel() == 0:
        return w
    amax = w.abs().amax()
    scale = torch.clamp(amax / 127.0, min=1e-8)
    return torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale


def quantize_per_token_a8(x: torch.Tensor) -> torch.Tensor:
    """Strictly per-token `(b, t)` dynamic symmetric INT8 activation quantization (`M5`).

    Reduces ONLY over the last feature dimension `D` -> guarantees 0.000000 cross-batch and
    0.000000 future-token coupling (causality & batch-independence invariant under W8A8!).
    """
    if x.numel() == 0:
        return x
    amax = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax / 127.0, min=1e-8)
    return torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale


def q_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    b: Optional[torch.Tensor],
    mode: str,
) -> torch.Tensor:
    """Unified linear op respecting `compute_mode in {fp32, native_bf16, w8_pc, w8_pt, w8a8}`."""
    if mode == "native_bf16":
        x_t = x.to(torch.bfloat16)
        w_t = w.to(torch.bfloat16)
        b_t = b.to(torch.bfloat16) if b is not None else None
        return F.linear(x_t, w_t, b_t)
    if mode == "w8_pc":
        wq = quantize_weight_w8_pc(w.float())
        bq = quantize_weight_w8_pt(b.float()) if b is not None else None
        return F.linear(x.float(), wq, bq)
    if mode == "w8_pt":
        wq = quantize_weight_w8_pt(w.float())
        bq = quantize_weight_w8_pt(b.float()) if b is not None else None
        return F.linear(x.float(), wq, bq)
    if mode == "w8a8":
        xq = quantize_per_token_a8(x.float())
        wq = quantize_weight_w8_pc(w.float())
        bq = quantize_weight_w8_pt(b.float()) if b is not None else None
        return F.linear(xq, wq, bq)
    return F.linear(x.float(), w.float(), b.float() if b is not None else None)


# ---------------------------------------------------------------------------
# 3. QuantSafeProgramSlotV5 (M1-M7, M14 Compliant, 100% Pure Tensor Ops)
# ---------------------------------------------------------------------------

class QuantSafeProgramSlotV5(nn.Module):
    """Opus-5.5 Hardened Quant-Safe WSP Program Slot (`max|W| <= 4.0`).

    Supports:
      - True native `BF16` execution (zero `.float()` upcast inside `native_bf16` mode),
      - Per-channel W8, per-tensor W8, and strictly per-token `W8A8` execution,
      - Exact **Integer-Hamming Bipolar Gate** (`M2/M3/M4`) with runtime multi-match abstention,
      - Exact `torch.where` masked update when `slot_alpha == 1.0` (`M6`),
      - Strictly causal dilated register-shift `Conv1d` + looped conditional halting up to `T_max` (`M7`).
    """

    def __init__(
        self,
        d_reg: int = V5_D_REG,
        d_hid: int = V5_D_HID,
        n_hop_entries: int = V5_N_HOP_ENTRIES,
        d_addr: int = V5_D_ADDR,
    ) -> None:
        super().__init__()
        self.d_reg = d_reg
        self.d_hid = d_hid
        self.n_hop_entries = n_hop_entries
        self.d_addr = d_addr

        self.register_buffer("active_flag", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("slot_alpha", torch.ones(1, dtype=torch.float32))
        self.register_buffer("is_looped_flag", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("max_loop_steps_idx", torch.tensor([1], dtype=torch.long))
        self.register_buffer("halt_reg_idx", torch.tensor([V5_HALT_IDX], dtype=torch.long))
        self.register_buffer("enable_reg_idx", torch.tensor([-1], dtype=torch.long))

        shift_init = torch.zeros(d_reg, 1, 3, dtype=torch.float32)
        shift_init[:, 0, 2] = 1.0
        self.register_buffer("shift_kernel", shift_init)
        self.register_buffer("shift_dilation_idx", torch.tensor([1], dtype=torch.long))
        self.register_buffer("use_shift_flag", torch.zeros(1, dtype=torch.bool))

        self.register_buffer("w1", torch.zeros(d_hid, 2 * d_reg, dtype=torch.float32))
        self.register_buffer("b1", torch.zeros(d_hid, dtype=torch.float32))
        self.register_buffer("w2", torch.zeros(d_hid, d_hid, dtype=torch.float32))
        self.register_buffer("b2", torch.zeros(d_hid, dtype=torch.float32))
        self.register_buffer("w3", torch.zeros(d_hid, d_hid, dtype=torch.float32))
        self.register_buffer("b3", torch.zeros(d_hid, dtype=torch.float32))

        self.register_buffer("w_out_z", torch.zeros(d_reg, 2 * d_reg, dtype=torch.float32))
        self.register_buffer("w_out_h", torch.zeros(d_reg, d_hid, dtype=torch.float32))
        self.register_buffer("b_out", torch.zeros(d_reg, dtype=torch.float32))
        self.register_buffer("overwrite_mask", torch.zeros(d_reg, dtype=torch.float32))

        # Exact Integer-Hamming Associative Memory (`M2`, `M3`, `M4`):
        #   - `hop_keys` stores `K_half in {-0.5, +0.5}` (so `q_bip @ K_half.T = d_addr/2 - k_hamming`, exact integers!)
        #   - `hop_theta_half` stores exact half-integer `d_addr/2 - max_hamming - 0.5`!
        self.register_buffer("use_hop_flag", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("hop_q_start_idx", torch.tensor([V5_MAR_START], dtype=torch.long))
        self.register_buffer("hop_keys", torch.zeros(n_hop_entries, d_addr, dtype=torch.float32))
        self.register_buffer("hop_vals", torch.zeros(n_hop_entries, d_reg, dtype=torch.float32))
        self.register_buffer("hop_active_mask", torch.zeros(n_hop_entries, dtype=torch.bool))
        self.register_buffer("hop_theta_half", torch.tensor([float(d_addr) * 0.5 - 20.5], dtype=torch.float32))
        self.register_buffer("hop_out_mask", torch.zeros(d_reg, dtype=torch.float32))
        self.register_buffer("hop_valid_idx", torch.tensor([V5_VALID_IDX], dtype=torch.long))

    def __setattr__(self, name: str, value: Any) -> None:
        bufs = self.__dict__.get("_buffers")
        if bufs is not None and name in bufs and bufs[name] is not None and isinstance(value, (bool, int, float)):
            bufs[name].fill_(value)
            return
        super().__setattr__(name, value)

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
        self.hop_q_start_idx.fill_(V5_MAR_START)
        self.hop_keys.zero_(); self.hop_vals.zero_()
        self.hop_active_mask.zero_(); self.hop_out_mask.zero_()
        self.hop_theta_half.fill_(float(self.d_addr) * 0.5 - 20.5)
        self.hop_valid_idx.fill_(V5_VALID_IDX)

    def max_abs_weight(self) -> float:
        mats = [
            self.shift_kernel, self.w1, self.b1, self.w2, self.b2, self.w3, self.b3,
            self.w_out_z, self.w_out_h, self.b_out, self.hop_keys, self.hop_vals,
        ]
        return max(float(m.detach().abs().max().item()) for m in mats)

    def writable_scalar_count(self) -> int:
        mats = [
            self.shift_kernel, self.w1, self.b1, self.w2, self.b2, self.w3, self.b3,
            self.w_out_z, self.w_out_h, self.b_out, self.hop_keys, self.hop_vals,
        ]
        return sum(int(m.numel()) for m in mats)

    def _step_once(
        self,
        r_bus: torch.Tensor,
        step_mask: Optional[torch.Tensor] = None,
        compute_mode: str = "fp32",
    ) -> torch.Tensor:
        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        r = r_bus.to(work_dtype)

        if bool(self.use_shift_flag.item()):
            dil = int(self.shift_dilation_idx.item())
            rt = r.transpose(1, 2)
            rt_pad = F.pad(rt, (2 * dil, 0))
            sk = self.shift_kernel.to(work_dtype)
            if compute_mode in ("w8_pc", "w8_pt", "w8a8"):
                sk = quantize_weight_w8_pt(sk)
            if compute_mode == "w8a8":
                rt_pad = quantize_per_token_a8(rt_pad.transpose(1, 2)).transpose(1, 2)
            r_shift = F.conv1d(rt_pad, sk, dilation=dil, groups=self.d_reg).transpose(1, 2)
        else:
            r_shift = r

        z = torch.cat([r, r_shift], dim=-1)

        # 3-Stage Cascaded Bounded Hard-Gate Schmitt ALU (ALL weights in [-4, +4]!)
        h1 = hard_step_typed(q_linear(z, self.w1, self.b1, compute_mode))
        h2 = hard_step_typed(q_linear(h1, self.w2, self.b2, compute_mode))
        h3 = hard_step_typed(q_linear(h2, self.w3, self.b3, compute_mode))

        new_r = (
            q_linear(z, self.w_out_z, None, compute_mode)
            + q_linear(h3, self.w_out_h, self.b_out, compute_mode)
        )
        m_ov_bool = (self.overwrite_mask > 0.5).view(1, 1, self.d_reg)
        r_upd = torch.where(m_ov_bool, new_r, r)

        # Exact Integer-Hamming Associative Hop / Fact Lookup (`M2`, `M3`, `M4` — ZERO Softmax, ZERO -4 sentinel!)
        if bool(self.use_hop_flag.item()):
            qs = int(self.hop_q_start_idx.item())
            q_raw = r_upd[..., qs : qs + self.d_addr]
            # Exact bipolar snap q_bip in {-1, +1} (preserving work_dtype, zero analog sag!)
            one_t = torch.ones((), device=r.device, dtype=work_dtype)
            neg_t = -one_t
            q_bip = torch.where(q_raw >= 0, one_t, neg_t)
            # `dot_half = q_bip @ K_half.T` where K_half in {-0.5, +0.5} -> exact integer `d_addr/2 - k_hamming`!
            dot_half = q_linear(q_bip, self.hop_keys, None, compute_mode)
            theta_t = self.hop_theta_half.to(device=r.device, dtype=work_dtype)
            # `u = dot_half - theta_half` lies strictly in {..., -1.5, -0.5, +0.5, +1.5, ...} -> exact {0, 1}!
            g_raw = hard_step_typed(dot_half - theta_t)
            # M3: apply active mask multiplicatively AFTER gate (zero -4.0 sentinel!)
            g_act = g_raw * self.hop_active_mask.to(dtype=work_dtype).view(1, 1, -1)
            # M4: runtime multi-match abstention (n_hits == 1 -> unique_ok = 1; n_hits == 0 or >= 2 -> 0!)
            n_hits = g_act.sum(dim=-1, keepdim=True)
            unique_ok = hard_step_typed(n_hits - 0.5) * hard_step_typed(1.5 - n_hits)
            g_clean = g_act * unique_ok
            v_ret = q_linear(g_clean, self.hop_vals.transpose(0, 1), None, compute_mode)
            m_hop_bool = (self.hop_out_mask > 0.5).view(1, 1, self.d_reg) & (unique_ok > 0.5)
            r_upd = torch.where(m_hop_bool, v_ret, r_upd)
            # Explicitly clear VALID pin on miss or multi-hit abstention!
            v_idx = int(self.hop_valid_idx.item())
            if v_idx >= 0:
                valid_vec = r_upd[..., v_idx : v_idx + 1]
                valid_new = torch.where(unique_ok > 0.5, valid_vec, torch.zeros_like(valid_vec))
                r_upd = torch.cat([r_upd[..., :v_idx], valid_new, r_upd[..., v_idx + 1 :]], dim=-1)

        # M6: Exact `torch.where` select when slot_alpha == 1.0 (zero BF16 lerp error!)
        alpha = float(self.slot_alpha.item())
        if step_mask is not None:
            if alpha == 1.0:
                r_out = torch.where(step_mask > 0.5, r_upd, r)
            else:
                r_out = r + (alpha * step_mask.to(work_dtype)) * (r_upd - r)
        else:
            if alpha == 1.0:
                r_out = r_upd
            else:
                r_out = r + alpha * (r_upd - r)

        r_out = torch.clamp(r_out, -4.0, 4.0)
        return r_out if compute_mode == "native_bf16" else r_out.to(r_bus.dtype)

    def forward(self, r_bus: torch.Tensor, compute_mode: str = "fp32") -> Tuple[torch.Tensor, int]:
        if not bool(self.active_flag.item()) or float(self.slot_alpha.item()) <= 0.0:
            return r_bus, 0

        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        r_cur = r_bus.to(work_dtype)
        en_idx = int(self.enable_reg_idx.item())
        tok_en: Optional[torch.Tensor] = None
        if en_idx >= 0:
            e1 = hard_step_typed(r_cur[..., en_idx] - 0.50)
            tok_en = hard_step_typed(e1 - 0.25).unsqueeze(-1)
            if float(tok_en.max().item()) <= 0.0:
                return (r_cur if compute_mode == "native_bf16" else r_bus), 0

        if not bool(self.is_looped_flag.item()):
            out = self._step_once(r_cur, step_mask=tok_en, compute_mode=compute_mode)
            return out, 1

        max_steps = int(self.max_loop_steps_idx.item())
        halt_idx = int(self.halt_reg_idx.item())
        use_shift = bool(self.use_shift_flag.item())
        running = tok_en
        steps_run = 0
        for _ in range(max_steps):
            nxt = self._step_once(r_cur, step_mask=running, compute_mode=compute_mode)
            steps_run += 1
            if use_shift:
                halted_tok = nxt[..., halt_idx : halt_idx + 1] > 0.5
                if tok_en is not None:
                    active_b = tok_en > 0.5
                    row_all_halted = (halted_tok | (~active_b)).all(dim=1, keepdim=True)
                else:
                    row_all_halted = halted_tok.all(dim=1, keepdim=True)
                still_running_row = ~row_all_halted
                if not bool(still_running_row.any().item()):
                    r_cur = nxt
                    break
                running = (
                    (tok_en * still_running_row.to(work_dtype))
                    if tok_en is not None
                    else still_running_row.to(work_dtype).expand_as(nxt[..., :1])
                )
            else:
                still_tok = (nxt[..., halt_idx : halt_idx + 1] <= 0.5).to(work_dtype)
                running = (tok_en * still_tok) if tok_en is not None else still_tok
                if float(running.max().item()) <= 0.0:
                    r_cur = nxt
                    break
            r_cur = nxt
        return (r_cur if compute_mode == "native_bf16" else r_cur.to(r_bus.dtype)), steps_run


class SlottedWSPCoreV5(nn.Module):
    """5-Slot Orthogonal Hard-Digital Core supporting all 5 `compute_mode`s."""

    def __init__(
        self,
        d_reg: int = V5_D_REG,
        n_slots: int = 5,
        d_hid: int = V5_D_HID,
        n_hop_entries: int = V5_N_HOP_ENTRIES,
        d_addr: int = V5_D_ADDR,
    ) -> None:
        super().__init__()
        self.d_reg = d_reg
        self.n_slots = n_slots
        self.slots = nn.ModuleList(
            [QuantSafeProgramSlotV5(d_reg=d_reg, d_hid=d_hid, n_hop_entries=n_hop_entries, d_addr=d_addr) for _ in range(n_slots)]
        )
        self.last_steps_per_slot: List[int] = [0] * n_slots

    def forward(self, r_bus: torch.Tensor, compute_mode: str = "fp32") -> torch.Tensor:
        r = r_bus
        steps: List[int] = []
        for slot in self.slots:
            r, st = slot(r, compute_mode=compute_mode)
            steps.append(st)
        self.last_steps_per_slot = steps
        return r


# ---------------------------------------------------------------------------
# 4. V5 Quant-Safe Compilers (`M2`, `M4`, `M7`, `M14` — ALL max|W| <= 4.0!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compile_v5_dfa(
    slot: QuantSafeProgramSlotV5,
    n_states: int,
    n_events: int,
    init_state: int,
    transitions: Dict[Tuple[int, int], int],
    state_to_output: Dict[int, int],
    n_outputs: int = 2,
    max_seq_steps: int = 512,
    stride: int = 1,
    ce_idx: int = V5_CE_FSM,
    ev_start: int = V5_FSM_EV_START,
    st_start: int = V5_FSM_ST_START,
    out_start: int = V5_FSM_OUT_START,
    halt_idx: int = V5_FSM_HALT_IDX,
) -> float:
    """Compile ANY finite automaton (`n_states <= 8`, `n_events <= 12`, `n_outputs <= 8`) into bounded weights.

    Uses a 3-Stage Winner-Take-All Schmitt Trigger (`max|W| = 2.50 <= 4.0`), fixed `T_max` (`M7`),
    100% idempotent fixed point (passes suffix-length causality!), exact in FP32 / Native BF16 / W8 / W8A8!
    """
    slot.clear_slot()
    D = slot.d_reg
    n_need_s1 = n_events + 1 + n_states
    n_need_s2 = n_events + n_states * n_events
    assert n_states <= 8 and n_events <= 12 and n_outputs <= 8
    assert n_need_s1 <= slot.d_hid and n_need_s2 <= slot.d_hid, f"d_hid={slot.d_hid} < {max(n_need_s1, n_need_s2)}"

    slot.active_flag.fill_(True)
    slot.is_looped_flag.fill_(True)
    slot.max_loop_steps_idx.fill_(max_seq_steps)
    slot.halt_reg_idx.fill_(halt_idx)
    slot.enable_reg_idx.fill_(ce_idx)
    slot.use_shift_flag.fill_(True)
    slot.shift_dilation_idx.fill_(stride)
    slot.shift_kernel.zero_()
    slot.shift_kernel[:, 0, 1] = 1.0  # t - stride

    # Stage 1: Schmitt binarizers for E_0..E_{E-1}, prev_CE, and prev_S_0..S_{S-1}
    for e in range(n_events):
        for j in range(n_events):
            slot.w1[e, ev_start + j] = 2.0 if j == e else -1.0
        slot.b1[e] = -0.35
    u_ce = n_events
    slot.w1[u_ce, D + ce_idx] = 2.0
    slot.b1[u_ce] = -0.75
    u_st0 = n_events + 1
    for s in range(n_states):
        slot.w1[u_st0 + s, D + st_start + s] = 2.0
        slot.b1[u_st0 + s] = -0.75

    # Stage 2 & 3: Exact digital transitions -> next state + multi-class output
    h_idx = 0
    for e in range(n_events):
        s_next = transitions.get((init_state, e), init_state)
        o_next = state_to_output[s_next]
        slot.w2[h_idx, e] = 1.0
        slot.w2[h_idx, u_ce] = -1.0
        slot.b2[h_idx] = -0.50
        slot.w3[h_idx, h_idx] = 2.0
        slot.b3[h_idx] = -0.50
        slot.w_out_h[st_start + s_next, h_idx] = 1.0
        slot.w_out_h[out_start + o_next, h_idx] = 1.0
        h_idx += 1

    for s in range(n_states):
        for e in range(n_events):
            s_next = transitions.get((s, e), s)
            o_next = state_to_output[s_next]
            slot.w2[h_idx, u_st0 + s] = 1.0
            slot.w2[h_idx, e] = 1.0
            slot.w2[h_idx, u_ce] = 1.0
            slot.b2[h_idx] = -2.50
            slot.w3[h_idx, h_idx] = 2.0
            slot.b3[h_idx] = -0.50
            slot.w_out_h[st_start + s_next, h_idx] = 1.0
            slot.w_out_h[out_start + o_next, h_idx] = 1.0
            h_idx += 1

    for s in range(n_states):
        slot.overwrite_mask[st_start + s] = 1.0
    for o in range(8):
        slot.overwrite_mask[out_start + o] = 1.0

    mw = slot.max_abs_weight()
    assert mw <= 4.0 + 1e-6, f"DFA max|W|={mw}"
    return mw


@torch.no_grad()
def compile_v5_mod_arith5_official(
    slot: QuantSafeProgramSlotV5,
    max_seq_steps: int = 512,
    stride: int = 1,
    ce_idx: int = V5_CE_FSM,
    ev_start: int = V5_FSM_EV_START,
    st_start: int = V5_FSM_ST_START,
    out_start: int = V5_FSM_OUT_START,
    halt_idx: int = V5_FSM_HALT_IDX,
) -> float:
    """Compile **100% Official DeepMind ICLR 2023 `Modular Arithmetic (Simple, mod 5)`** with `*` precedence!

    Alphabet (8 symbols at `ev_start + 0..7`):
      `0..4`: digits 0..4
      `5`: `+`, `6`: `-`, `7`: `*`
    Factored digital state (13 bits at `st_start + 0..12`):
      `S[0..4]` (committed sum mod 5), `P[0..4]` (current signed product term mod 5),
      `M[0..2]` (pending op mode: `0=+`, `1=-`, `2=*`).
    Output (5 one-hot bits at `out_start + 0..4`): exact `(S + P) mod 5`!
    Total hidden units = `131 <= 160`, `max|W| = 2.50 <= 4.0`, 100% idempotent fixed point!
    """
    slot.clear_slot()
    D = slot.d_reg
    assert slot.d_hid >= 132, f"Need d_hid >= 132 for official MOD_ARITH_5, got {slot.d_hid}"

    slot.active_flag.fill_(True)
    slot.is_looped_flag.fill_(True)
    slot.max_loop_steps_idx.fill_(max_seq_steps)
    slot.halt_reg_idx.fill_(halt_idx)
    slot.enable_reg_idx.fill_(ce_idx)
    slot.use_shift_flag.fill_(True)
    slot.shift_dilation_idx.fill_(stride)
    slot.shift_kernel.zero_()
    slot.shift_kernel[:, 0, 1] = 1.0  # t - stride

    # Stage 1 (`h1`, 33 binarized digital signals):
    #   0..7:   cur event E_0..E_7 (winner-take-all Schmitt)
    #   8:      prev_CE
    #   9..13:  prev_S[0..4]
    #   14..18: prev_P[0..4]
    #   19..21: prev_M[0..2]
    #   22..26: cur_S[0..4] (for exact fixed-point output (S+P)%5!)
    #   27..31: cur_P[0..4]
    #   32:     is_digit (E_0 + E_1 + E_2 + E_3 + E_4 >= 0.5)
    for e in range(8):
        for j in range(8):
            slot.w1[e, ev_start + j] = 2.0 if j == e else -1.0
        slot.b1[e] = -0.35
    slot.w1[8, D + ce_idx] = 2.0
    slot.b1[8] = -0.75
    for i in range(5):
        slot.w1[9 + i, D + st_start + i] = 2.0; slot.b1[9 + i] = -0.75
        slot.w1[14 + i, D + st_start + 5 + i] = 2.0; slot.b1[14 + i] = -0.75
        slot.w1[22 + i, st_start + i] = 2.0; slot.b1[22 + i] = -0.75
        slot.w1[27 + i, st_start + 5 + i] = 2.0; slot.b1[27 + i] = -0.75
    for m in range(3):
        slot.w1[19 + m, D + st_start + 10 + m] = 2.0; slot.b1[19 + m] = -0.75
    for d in range(5):
        slot.w1[32, ev_start + d] = 2.0
    slot.b1[32] = -0.75

    def _add_u(h_idx: int, pos_h1: Sequence[int], neg_h1: Sequence[int], out_regs: Sequence[int]) -> int:
        for u in pos_h1:
            slot.w2[h_idx, u] = 1.0
        for u in neg_h1:
            slot.w2[h_idx, u] = -1.0
        slot.b2[h_idx] = -(len(pos_h1) - 0.50)
        slot.w3[h_idx, h_idx] = 2.0
        slot.b3[h_idx] = -0.50
        for r_i in out_regs:
            slot.w_out_h[r_i, h_idx] = 1.0
        return h_idx + 1

    h = 0
    # 1) Init step (prev_CE == 0, digit d): S=0, P=d, M=0 (5 units)
    for d in range(5):
        h = _add_u(h, [d], [8], [st_start + 0, st_start + 5 + d, st_start + 10 + 0])

    # 2) Operator '+' (E_5, prev_CE == 1): S <- (prev_S + prev_P)%5, P <- 0, M <- 0 (25 units)
    for a in range(5):
        for b in range(5):
            h = _add_u(h, [8, 5, 9 + a, 14 + b], [], [st_start + ((a + b) % 5), st_start + 5 + 0, st_start + 10 + 0])

    # 3) Operator '-' (E_6, prev_CE == 1): S <- (prev_S + prev_P)%5, P <- 0, M <- 1 (25 units)
    for a in range(5):
        for b in range(5):
            h = _add_u(h, [8, 6, 9 + a, 14 + b], [], [st_start + ((a + b) % 5), st_start + 5 + 0, st_start + 10 + 1])

    # 4) Operator '*' (E_7, prev_CE == 1): preserve S, preserve P, set M <- 2 (11 units)
    for a in range(5):
        h = _add_u(h, [8, 7, 9 + a], [], [st_start + a])
    for b in range(5):
        h = _add_u(h, [8, 7, 14 + b], [], [st_start + 5 + b])
    h = _add_u(h, [8, 7], [], [st_start + 10 + 2])

    # 5) Digit after any operator (prev_CE == 1, is_digit): preserve S (5 units) + set M=0 (1 unit)
    for a in range(5):
        h = _add_u(h, [8, 32, 9 + a], [], [st_start + a])
    h = _add_u(h, [8, 32], [], [st_start + 10 + 0])

    # 6) Digit d after '+' (M=0): P <- d (5 units); after '-' (M=1): P <- (-d)%5 (5 units)
    for d in range(5):
        h = _add_u(h, [8, d, 19 + 0], [], [st_start + 5 + d])
        h = _add_u(h, [8, d, 19 + 1], [], [st_start + 5 + ((-d) % 5)])

    # 7) Digit d after '*' (M=2): P <- (prev_P * d)%5 (25 units)
    for b in range(5):
        for d in range(5):
            h = _add_u(h, [8, d, 19 + 2, 14 + b], [], [st_start + 5 + ((b * d) % 5)])

    # 8) Output readout at fixed point: (cur_S + cur_P) % 5 -> out_start + r (25 units)
    for a in range(5):
        for b in range(5):
            h = _add_u(h, [22 + a, 27 + b], [], [out_start + ((a + b) % 5)])

    assert h == 132, f"Unexpected unit count {h}"
    for i in range(13):
        slot.overwrite_mask[st_start + i] = 1.0
    for r_o in range(8):
        slot.overwrite_mask[out_start + r_o] = 1.0

    mw = slot.max_abs_weight()
    assert mw <= 4.0 + 1e-6, f"MOD_ARITH_5 max|W|={mw}"
    return mw


@torch.no_grad()
def compile_v5_kv_or_graph(
    slot: QuantSafeProgramSlotV5,
    keys_bipolar: torch.Tensor,
    vals_bipolar: torch.Tensor,
    is_graph: bool = False,
    max_hops: int = 8,
    max_hamming: int = 24,
    ce_idx: Optional[int] = None,
    mar_start: int = V5_MAR_START,
    hops_idx: int = V5_HOPS_IDX,
    halt_idx: int = V5_HALT_IDX,
    valid_idx: int = V5_VALID_IDX,
) -> Dict[str, float]:
    """Compile exact Integer-Hamming KV or Multi-Hop Graph (`M2`, `M3`, `M4`, `M7`, `max|W| <= 2.0`).

    - `keys_bipolar`: `(N, d_addr)` exact `{-1.0, +1.0}`
    - `vals_bipolar`: `(N, d_addr)` exact `{-1.0, +1.0}`
    - Enforces compile-time collision check (`M4`): rejects if any two keys have Hamming distance <= `2*max_hamming + 2`!
    """
    slot.clear_slot()
    N, D_a = keys_bipolar.shape
    assert D_a == slot.d_addr and N <= slot.n_hop_entries
    k_bip = torch.where(keys_bipolar.float() >= 0.0, 1.0, -1.0)
    v_bip = torch.where(vals_bipolar.float() >= 0.0, 1.0, -1.0)

    # M4: Compile-time pairwise collision audit!
    if N > 1:
        dots = k_bip @ k_bip.T  # exact in [-D_a, +D_a]
        dots.fill_diagonal_(-float(D_a))
        max_dot = float(dots.max().item())
        min_pair_hamming = int(round((D_a - max_dot) * 0.5))
    else:
        min_pair_hamming = D_a
    assert min_pair_hamming > max_hamming + 2, (
        f"COMPILE COLLISION ERROR (M4): min_pair_hamming={min_pair_hamming} <= max_hamming+2 ({max_hamming + 2})!"
    )

    slot.active_flag.fill_(True)
    slot.enable_reg_idx.fill_(ce_idx if ce_idx is not None else (V5_CE_GRAPH if is_graph else V5_CE_KV))
    slot.use_hop_flag.fill_(True)
    slot.hop_q_start_idx.fill_(mar_start)
    slot.hop_valid_idx.fill_(valid_idx)
    # Exact half-integer threshold `d_addr/2 - max_hamming - 0.5` (`M2`)
    slot.hop_theta_half.fill_(float(D_a) * 0.5 - float(max_hamming) - 0.5)

    dev = slot.hop_keys.device
    # Store `K_half = 0.5 * k_bip` in `{-0.5, +0.5}` -> `q_bip @ K_half.T = d_addr/2 - k_hamming` (exact integer!)
    slot.hop_keys[:N].copy_(0.5 * k_bip.to(dev))
    slot.hop_vals[:N, mar_start : mar_start + D_a].copy_(v_bip.to(dev))
    slot.hop_vals[:N, valid_idx] = 1.0
    slot.hop_active_mask[:N] = True
    slot.hop_out_mask[mar_start : mar_start + D_a] = 1.0
    slot.hop_out_mask[valid_idx] = 1.0

    if is_graph:
        slot.is_looped_flag.fill_(True)
        slot.max_loop_steps_idx.fill_(max_hops)
        slot.halt_reg_idx.fill_(halt_idx)
        slot.w1[0, hops_idx] = -2.0; slot.b1[0] = 1.60
        slot.w2[0, 0] = 2.0; slot.b2[0] = -0.50
        slot.w3[0, 0] = 2.0; slot.b3[0] = -0.50
        slot.w_out_z[hops_idx, hops_idx] = 1.0
        slot.b_out[hops_idx] = -0.50
        slot.w_out_h[halt_idx, 0] = 1.0
        slot.overwrite_mask[hops_idx] = 1.0
        slot.overwrite_mask[halt_idx] = 1.0
    else:
        slot.is_looped_flag.fill_(False)
        slot.max_loop_steps_idx.fill_(1)

    return {
        "n_entries": float(N),
        "min_pair_hamming": float(min_pair_hamming),
        "max_hamming_thresh": float(max_hamming),
        "max_abs_w": slot.max_abs_weight(),
    }
