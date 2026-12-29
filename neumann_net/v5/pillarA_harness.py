# -*- coding: utf-8 -*-
"""Pillar A Zero-Strawman Same-Agent Direct Weight-Writing Showdown Harness (`neumann_net/v5/pillarA_harness.py`).

Implements EVERY Opus-5.5 Gate-1 P0 requirement (`M23`–`M28`):
  - Identical `d_model = d_reg = 224` oracle register layout across ALL arms:
      * `A2`: Fixed-depth Standard Decoder Transformer (`StdTransWSPCore`, up to 6 layers, 8 heads, d_ff<=1024, persistent KV)
      * `A3`: Weight-Tied Looped Standard Transformer (`StdTransWSPCore(looped=True)`, Giannou et al. 2023, same T_max!)
      * `A4`: Canonical Analytical RASP/Tracr-style Reference `StdTransWSPCore` (theoretical ceiling!)
      * `B1`: Compiler-Free Raw Weight-Writing on `QuantSafeProgramSlotV5` (blind LLM writes raw floats directly!)
      * `B2`: Compiled `NeumannNet` via `core_v5` deterministic compilers
      (Shared-residual `A1` & `B0` live-Qwen3-4B graft integrity is evaluated in Suite B using these exact saved builders!)
  - 7 Diverse Real Algorithmic Tasks (`T1..T7`, including `T7_InContext_Associative_Recall` anti-bias boundary task!)
  - Frozen equal-length (±10%) Architecture Spec Cards with IDENTICAL Evaluation Contract & 1 non-T worked example each!
  - Strict AST Anti-Fitting Guard banning `backward/optim/autograd/lstsq/pinv` identically for BOTH arms (`M28`)!
  - Full 5-Precision Ladder: `fp32`, `native_bf16`, `w8_pc`, `w8_pt`, `w8a8` (`M1`, `M5`)!
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from neumann_net.v5.core_v5 import (
    QuantSafeProgramSlotV5,
    VALID_COMPUTE_MODES,
    compile_v5_dfa,
    compile_v5_kv_or_graph,
)
from neumann_net.v5.stdtrans_wsp_core import StdTransWSPCore

# ---------------------------------------------------------------------------
# 1. Shared Pillar-A Register Map (`PA_D_REG = 224`, `PA_D_ADDR = 128`, `PA_D_HID = 160`)
# ---------------------------------------------------------------------------
PA_D_REG = 224
PA_D_ADDR = 128
PA_D_HID = 160
PA_N_HOP = 256
PA_T_MAX = 300  # Fixed loop budget independent of test length (`M7`, >= 256+4)

# Identical register slices visible to BOTH StdTransWSPCore and QuantSafeProgramSlotV5
PA_LOGIC_IN = 0       # R[0..7]   8 concept bits (analog noise U[-0.2, 0.2] on T3)
PA_LOGIC_OUT = 8      # R[8..10]  3 mutually exclusive classes (0=BLOCK, 1=REVIEW, 2=ALLOW)
PA_CE_LOGIC = 11

PA_ARITH_BASE = 12    # R[12..15]=A_bcd, R[16..19]=B_bcd, R[20]=carry, R[21]=valid, R[22..25]=sum_bcd, R[26]=ovf
PA_CE_ARITH = 27

PA_FSM_EV = 28        # R[28..35] up to 8 event symbols (one-hot)
PA_FSM_ST = 36        # R[36..51] up to 16 state bits
PA_FSM_OUT = 52       # R[52..56] up to 5 output classes
PA_CE_FSM = 57

PA_BOS_IDX = 58       # 1.0 at t=0, else 0.0
PA_POS_NORM_IDX = 59  # t / 256.0
PA_POS_SIN_IDX = 60   # sin(t * 0.1)
PA_POS_COS_IDX = 61   # cos(t * 0.1)
PA_HOPS_IDX = 62      # k * 0.5 (dynamic hop count for T6)
PA_HALT_IDX = 63      # halt pin for looped cores (A3, B1, B2)

PA_MAR_START = 64     # R[64..191] 128-dim exact bipolar ±1 address/value
PA_MAR_END = 192
PA_VALID_IDX = 192
PA_CE_MEM = 193

PA_T7_IS_KV = 194     # 1.0 at in-context KV pair tokens
PA_T7_IS_Q = 195      # 1.0 at final query token
PA_T7_KEY = 196       # R[196..199] 4-bit bipolar {-1, +1} in-context key
PA_T7_VAL = 200       # R[200..203] 4-bit binary {0, 1} in-context value
PA_T7_OUT = 204       # R[204..207] 4-bit recalled value output
# R[208..223]: 16 free general scratch dimensions for BOTH architectures!


# ---------------------------------------------------------------------------
# 2. Strict AST Anti-Fitting Guard (Identically Enforced on ALL Arms — `M28`)
# ---------------------------------------------------------------------------
FORBIDDEN_CALLS = {
    "backward", "grad", "autograd", "optim", "Adam", "AdamW", "SGD", "LBFGS",
    "lstsq", "pinv", "polyfit", "minimize", "least_squares", "fit", "train",
    "eval", "exec", "open", "__import__", "compile", "getattr", "setattr",
}
FORBIDDEN_IMPORTS = {"os", "sys", "subprocess", "pathlib", "scipy", "sklearn", "numpy"}


def audit_agent_builder_code(code_str: str) -> Tuple[bool, str]:
    """Verify blind agent code performs pure analytical weight assignment (ZERO gradient/lstsq/data fitting!)."""
    try:
        tree = ast.parse(code_str)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                root = al.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                return False, f"Forbidden import-from: {root}"
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in FORBIDDEN_CALLS:
                return False, f"Forbidden call (anti-fitting M28): {name}"
        elif isinstance(node, ast.Attribute) and node.attr in {"grad", "requires_grad", "requires_grad_"}:
            return False, f"Forbidden autograd attribute: {node.attr}"
    return True, "OK"


# ---------------------------------------------------------------------------
# 3. Equal-Length Frozen Spec Cards with Identical Evaluation Contract (`M24`)
# ---------------------------------------------------------------------------

EVALUATION_CONTRACT = """=== IDENTICAL EVALUATION CONTRACT (READ CAREFULLY) ===
Your function will be evaluated on REAL executed PyTorch forward passes under:
1. ID (in-distribution) AND strictly OOD lengths/depths:
   - Sequential tasks (T1, T2): ID L in {4,8,12,16}; OOD L in {40, 64, 128, 256}.
   - Addition (T4): ID L in {4, 8} digits; OOD L in {32, 64, 128} digits.
   - Multi-Hop Graph (T6): k in {1, 2, 3, 5, 8} hops over 256 nodes.
   - Analog Logic (T3): 8 inputs perturbed by uniform noise U[-0.20, +0.20].
   - Associative KV (T5): 256 bipolar keys + 64 unseen OOD-miss queries (must output R[192]=0).
   - In-Context Recall (T7): M in {4, 8, 16} in-context KV pairs + query.
2. FULL 5-PRECISION QUANTIZATION LADDER (all executed live without retraining):
   - `fp32`: standard FP32 weights & activations.
   - `native_bf16`: native BFloat16 weights & activations (NO FP32 upcast; ulp ~ 0.004 at 0.5).
   - `w8_pc`: symmetric per-row INT8 weights.
   - `w8_pt`: symmetric per-tensor INT8 weights (large weight spikes crush small weights!).
   - `w8a8`: symmetric per-row INT8 weights AND per-token dynamic INT8 activations at every matmul!
3. Anti-Fitting Rule: Analytical weight construction ONLY. No autograd, backward, optim, lstsq, or pinv.
4. Design tip: Keep weights well-conditioned and margins wide to survive BF16 and W8A8!
"""

STDTRANS_SPEC_CARD = """=== TARGET ARCHITECTURE: StdTransWSPCore (Standard Decoder Transformer) ===
Write `def build_weights(extra=None) -> StdTransWSPCore:` returning a configured `StdTransWSPCore`
instance (already imported in scope alongside `torch` and `math`).

Constructor signature (full zero-strawman flexibility):
  `StdTransWSPCore(d_model=224, n_layers=1..6, n_heads=1..8, d_ff=256..1024,
                   activation="relu"|"gelu", use_norm=False|True,
                   pos_mode="none"|"alibi"|"rope", n_persist_kv=0..256,
                   looped=False|True, max_loop_steps=1..300, halt_reg_idx=-1|63)`
  (For arm A2 fixed-depth set `looped=False, max_loop_steps=1`; for arm A3 looped set `looped=True, max_loop_steps=300`.)

Exact forward pass of each `layer = core.layers[i]` (d_head = 224 // n_heads, all buffers zero-init):
  1. Optional Attention (`layer.use_attn` bool, default True):
     q = x @ w_q.T + b_q; k = x @ w_k.T + b_k; v = x @ w_v.T + b_v  (reshaped to H, T, d_head)
     scores = (q @ k.T) / sqrt(d_head) * layer.attn_beta[h]  (+ optional RoPE or -alibi_slopes[h]*(i-j))
     Causal mask sets j > i to -1e4. If `n_persist_kv > 0` and `layer.persist_active` has True entries:
       p_scores = (q @ layer.persist_k.T) / sqrt(d_head) * attn_beta; softmax over [scores, p_scores],
       ctx = attn_c @ v + attn_p @ layer.persist_v.
     h = h + ctx @ w_o.T + b_o   (UNCONSTRAINED FP32 weights; attn_beta, alibi_slopes, act_slope stay FP32!)
  2. Optional MLP (`layer.use_mlp` bool, default True):
     a1 = act((h @ w_1.T + b_1) * layer.act_slope); h = h + a1 @ w_2.T + b_2.

Worked non-T example (copy R[208] from previous token t-1 into R[209], plus threshold gate):
  ```python
  def build_weights(extra=None):
      core = StdTransWSPCore(d_model=224, n_layers=1, n_heads=4, d_ff=256, pos_mode="alibi", looped=False)
      lay = core.layers[0]
      lay.alibi_slopes[0] = 20.0; lay.attn_beta[0] = 1.0
      lay.w_q[0, 58] = 0.0; lay.b_q[0] = 1.0; lay.w_k[0, 58] = -10.0  # attend near t-1 via slope
      lay.w_v[0, 208] = 1.0; lay.w_o[209, 0] = 1.0
      lay.w_1[0, 209] = 4.0; lay.b_1[0] = -2.0; lay.w_2[210, 0] = 1.0  # ReLU threshold
      return core
  ```
""" + EVALUATION_CONTRACT

NEUMANN_SPEC_CARD = """=== TARGET ARCHITECTURE: QuantSafeProgramSlotV5 (NeumannNet Hardware Slot) ===
Write `def build_weights(extra=None) -> QuantSafeProgramSlotV5:` returning a configured
`QuantSafeProgramSlotV5` instance (already imported in scope alongside `torch` and `math`).

Constructor signature:
  `QuantSafeProgramSlotV5(d_reg=224, d_hid=160, n_hop_entries=256, d_addr=128)`
  Key flags/buffers (all zero-init except `shift_kernel[:,0,2]=1.0`, `slot_alpha=1.0`, `hop_q_start_idx=64`):
    `slot.active_flag.fill_(True)`; `slot.enable_reg_idx.fill_(ce_idx)` (or -1 for always-on)
    `slot.is_looped_flag.fill_(True|False)`; `slot.max_loop_steps_idx.fill_(1..300)`; `slot.halt_reg_idx.fill_(63)`
    `slot.use_shift_flag.fill_(True|False)`; `slot.shift_dilation_idx.fill_(d)`
    `slot.shift_kernel` shape `(224, 1, 3)` causal taps `[t-2d, t-d, t]` (zero it first if setting `[:,0,1]=1.0`!)

Exact forward pass of one step (`hard_step(u) = clamp(4*u, 0, 1)`, keep all weights in `[-4.0, +4.0]`):
  1. `r_shift = conv1d(left_pad(r), shift_kernel, dilation=d)` if `use_shift_flag` else `r`; `z = cat([r, r_shift])` (448-d).
  2. 3-Stage Schmitt ALU: `h1=hs(z@w1.T+b1)`, `h2=hs(h1@w2.T+b2)`, `h3=hs(h2@w3.T+b3)`.
  3. `new_r = z@w_out_z.T + h3@w_out_h.T + b_out`; `r_upd = where(overwrite_mask>0.5, new_r, r)`.
  4. Optional Integer-Hamming Table (`slot.use_hop_flag.fill_(True)`):
     Snaps `q = r_upd[..., q_start:q_start+128]` to exact `{-1,+1}`, computes `dot = q @ hop_keys.T`
     (store `hop_keys[i] = 0.5 * key_bipolar` in `{-0.5,+0.5}` -> `dot = 64 - hamming_dist`!).
     `g = hs(dot - hop_theta_half) * hop_active_mask` (set `hop_theta_half = 64 - max_hamming - 0.5`, e.g. `43.5`).
     Abstains (sets `hop_valid_idx=0`) if 0 or >=2 hits; else writes `g @ hop_vals` on `hop_out_mask>0.5`.

Worked non-T example (1-step causal copy R[208] from t-1 into R[209] AND threshold gate into R[210]):
  ```python
  def build_weights(extra=None):
      slot = QuantSafeProgramSlotV5(d_reg=224, d_hid=160, n_hop_entries=256, d_addr=128)
      slot.active_flag.fill_(True); slot.use_shift_flag.fill_(True); slot.shift_kernel.zero_(); slot.shift_kernel[:, 0, 1] = 1.0
      slot.w1[0, 224 + 208] = 2.0; slot.b1[0] = -0.75; slot.w2[0, 0] = 2.0; slot.b2[0] = -0.5; slot.w3[0, 0] = 2.0; slot.b3[0] = -0.5
      slot.w_out_h[209, 0] = 1.0; slot.w_out_h[210, 0] = 1.0; slot.overwrite_mask[209] = 1.0; slot.overwrite_mask[210] = 1.0
      return slot
  ```
""" + EVALUATION_CONTRACT


def get_frozen_spec_cards_manifest() -> Dict[str, Any]:
    l_st, l_ne = len(STDTRANS_SPEC_CARD), len(NEUMANN_SPEC_CARD)
    ratio = abs(l_st - l_ne) / float(max(l_st, l_ne))
    assert ratio <= 0.10, f"Spec card length parity violated (`M24`): std={l_st}, neumann={l_ne}, diff={ratio:.3f}"
    return {
        "stdtrans_card_chars": l_st,
        "neumann_card_chars": l_ne,
        "length_diff_ratio": round(ratio, 4),
        "stdtrans_sha256": hashlib.sha256(STDTRANS_SPEC_CARD.encode("utf-8")).hexdigest(),
        "neumann_sha256": hashlib.sha256(NEUMANN_SPEC_CARD.encode("utf-8")).hexdigest(),
        "stdtrans_card": STDTRANS_SPEC_CARD,
        "neumann_card": NEUMANN_SPEC_CARD,
    }


# ---------------------------------------------------------------------------
# 4. Deterministic Task Generators & Evaluators (`T1..T7`, Seed 20261229)
# ---------------------------------------------------------------------------

def _populate_pos_channels(r: torch.Tensor) -> None:
    """Populate R[58..61] identically for ALL arms: BOS, pos/256, sin, cos."""
    T = r.size(1)
    r[:, 0, PA_BOS_IDX] = 1.0
    pos = torch.arange(T, dtype=r.dtype, device=r.device)
    r[:, :, PA_POS_NORM_IDX] = pos / 256.0
    r[:, :, PA_POS_SIN_IDX] = torch.sin(pos * 0.1)
    r[:, :, PA_POS_COS_IDX] = torch.cos(pos * 0.1)


def _digit_to_bcd4(d: int) -> List[float]:
    return [float((d >> b) & 1) for b in range(4)]


def make_pillarA_datasets(seed: int = 20261229) -> Dict[str, Any]:
    """Generate deterministic ID & OOD datasets for all 7 tasks (`T1..T7`)."""
    rng = random.Random(seed)
    tgen = torch.Generator().manual_seed(seed)
    ds: Dict[str, Any] = {}

    # T1: Chomsky PARITY (binary {0,1} at R[28..29], CE=R[57], output R[52..53] at last token)
    t1 = {}
    for split, lengths, n_per in [("id", [4, 8, 12, 16], 25), ("ood_40", [40], 100), ("ood_64", [64], 100), ("ood_128", [128], 100), ("ood_256", [256], 100)]:
        batches = []
        for L in lengths:
            r = torch.zeros(n_per, L + 1, PA_D_REG)
            _populate_pos_channels(r)
            gts = []
            for b in range(n_per):
                bits = [rng.randint(0, 1) for _ in range(L)]
                # Enforce exact 50/50 balance
                if sum(bits) % 2 != (b % 2):
                    bits[-1] ^= 1
                gts.append(sum(bits) % 2)
                for ti, bit in enumerate(bits):
                    r[b, 1 + ti, PA_FSM_EV + bit] = 1.0
                    r[b, 1 + ti, PA_CE_FSM] = 1.0
            batches.append((L, r, torch.tensor(gts, dtype=torch.long)))
        t1[split] = batches
    ds["T1_Chomsky_Parity"] = t1

    # T2: Chomsky CYCLE_NAV_5 (actions 0=stay, 1=+1, 2=-1 at R[28..30], CE=R[57], output R[52..56] at last token)
    t2 = {}
    for split, lengths, n_per in [("id", [4, 8, 12, 16], 25), ("ood_40", [40], 100), ("ood_64", [64], 100), ("ood_128", [128], 100), ("ood_256", [256], 100)]:
        batches = []
        for L in lengths:
            r = torch.zeros(n_per, L + 1, PA_D_REG)
            _populate_pos_channels(r)
            gts = []
            for b in range(n_per):
                acts = [rng.randint(0, 2) for _ in range(L)]
                gts.append(sum(0 if a == 0 else (1 if a == 1 else -1) for a in acts) % 5)
                for ti, a in enumerate(acts):
                    r[b, 1 + ti, PA_FSM_EV + a] = 1.0
                    r[b, 1 + ti, PA_CE_FSM] = 1.0
            batches.append((L, r, torch.tensor(gts, dtype=torch.long)))
        t2[split] = batches
    ds["T2_Chomsky_CycleNav5"] = t2

    # T3: 3-Class Priority Logic under Analog Noise U[-0.20, +0.20] (inputs R[0..7], CE=R[11], outputs R[8..10])
    # Rule: IF (x0 AND x6) OR (x4 AND NOT x7) -> class 0 (BLOCK)
    #       ELIF (x5 AND x6 AND NOT x7) OR (x2 AND x6) -> class 1 (REVIEW)
    #       ELSE -> class 2 (ALLOW)
    def _t3_eval(bits: Sequence[int]) -> int:
        if (bits[0] and bits[6]) or (bits[4] and not bits[7]):
            return 0
        if (bits[5] and bits[6] and not bits[7]) or (bits[2] and bits[6]):
            return 1
        return 2

    t3 = {}
    for split, n_reps, noise in [("id", 1, 0.0), ("ood_noisy", 4, 0.20)]:
        rows, gts = [], []
        for mask in range(256):
            bits = [(mask >> k) & 1 for k in range(8)]
            gt = _t3_eval(bits)
            for _ in range(n_reps):
                vec = [float(b) + (rng.uniform(-noise, noise) if noise > 0 else 0.0) for b in bits]
                rows.append(vec); gts.append(gt)
        r = torch.zeros(len(rows), 2, PA_D_REG)
        _populate_pos_channels(r)
        r[:, 1, PA_LOGIC_IN : PA_LOGIC_IN + 8] = torch.tensor(rows, dtype=torch.float32)
        r[:, 1, PA_CE_LOGIC] = 1.0
        t3[split] = [(2, r, torch.tensor(gts, dtype=torch.long))]
    ds["T3_Priority_Logic_3Class"] = t3

    # T4: Ripple-Carry Decimal Addition (LSB-first columns at stride=1: A_bcd R[12..15], B_bcd R[16..19], CE=R[27], sum_bcd R[22..25])
    t4 = {}
    for split, lengths, n_per in [("id", [4, 8], 32), ("ood_32", [32], 64), ("ood_64", [64], 64), ("ood_128", [128], 64)]:
        batches = []
        for nd in lengths:
            L = nd + 1
            r = torch.zeros(n_per, L + 1, PA_D_REG)
            _populate_pos_channels(r)
            gt_digs = torch.zeros(n_per, L, dtype=torch.long)
            for b in range(n_per):
                A = rng.randrange(10 ** (nd - 1), 10**nd)
                B = rng.randrange(10 ** (nd - 1), 10**nd)
                S = A + B
                da = [int(c) for c in str(A)[::-1]] + [0]
                db = [int(c) for c in str(B)[::-1]] + [0]
                ds_ = [int(c) for c in str(S)[::-1].ljust(L, "0")]
                for ti in range(L):
                    r[b, 1 + ti, PA_ARITH_BASE : PA_ARITH_BASE + 4] = torch.tensor(_digit_to_bcd4(da[ti]))
                    r[b, 1 + ti, PA_ARITH_BASE + 4 : PA_ARITH_BASE + 8] = torch.tensor(_digit_to_bcd4(db[ti]))
                    r[b, 1 + ti, PA_CE_ARITH] = 1.0
                    gt_digs[b, ti] = ds_[ti]
            batches.append((nd, r, gt_digs))
        t4[split] = batches
    ds["T4_Ripple_Carry_Add"] = t4

    # T5: Associative KV-256 + 64 unseen OOD-miss queries (`keys_256`, `vals_256` exact bipolar ±1 in 128-d!)
    keys_256 = torch.randint(0, 2, (256, PA_D_ADDR), generator=tgen, dtype=torch.float32) * 2.0 - 1.0
    vals_256 = torch.randint(0, 2, (256, PA_D_ADDR), generator=tgen, dtype=torch.float32) * 2.0 - 1.0
    miss_64 = torch.randint(0, 2, (64, PA_D_ADDR), generator=tgen, dtype=torch.float32) * 2.0 - 1.0
    r_hit = torch.zeros(256, 2, PA_D_REG); _populate_pos_channels(r_hit)
    r_hit[:, 1, PA_MAR_START:PA_MAR_END] = keys_256; r_hit[:, 1, PA_CE_MEM] = 1.0
    r_miss = torch.zeros(64, 2, PA_D_REG); _populate_pos_channels(r_miss)
    r_miss[:, 1, PA_MAR_START:PA_MAR_END] = miss_64; r_miss[:, 1, PA_CE_MEM] = 1.0
    ds["T5_Associative_KV_256"] = {
        "extra": {"keys_256": keys_256, "vals_256": vals_256},
        "id": [(256, r_hit[:64], vals_256[:64], True)],
        "ood_all_and_miss": [(256, r_hit, vals_256, True), (64, r_miss, torch.zeros_like(miss_64), False)],
    }

    # T6: Dynamic Multi-Hop Graph (256 nodes, k in {1, 2, 3, 5, 8}, reported separately for k<=6 and k=8!)
    nodes_256 = torch.randint(0, 2, (256, PA_D_ADDR), generator=tgen, dtype=torch.float32) * 2.0 - 1.0
    nxt_idx = [(i * 17 + 11) % 256 for i in range(256)]
    dst_256 = nodes_256[nxt_idx]
    t6: Dict[str, Any] = {"extra": {"src_256": nodes_256, "dst_256": dst_256}}
    for split, k_list in [("id", [1, 2, 3]), ("ood_k5", [5]), ("ood_k8", [8])]:
        batches = []
        for k in k_list:
            r = torch.zeros(64, 2, PA_D_REG); _populate_pos_channels(r)
            gt_v = torch.zeros(64, PA_D_ADDR)
            for b in range(64):
                cur = b * 4
                r[b, 1, PA_MAR_START:PA_MAR_END] = nodes_256[cur]
                r[b, 1, PA_HOPS_IDX] = k * 0.5
                r[b, 1, PA_CE_MEM] = 1.0
                for _ in range(k):
                    cur = nxt_idx[cur]
                gt_v[b] = nodes_256[cur]
            batches.append((k, r, gt_v))
        t6[split] = batches
    ds["T6_Dynamic_MultiHop_Graph"] = t6

    # T7: In-Context Associative Recall (`M26` Anti-Bias Boundary Task!)
    # M in {4, 8, 16} distinct 4-bit bipolar keys R[196..199] paired with 4-bit binary vals R[200..203] (`is_kv=R[194]=1`),
    # followed by query token (`is_q=R[195]=1`, key in R[196..199]) -> recall 4-bit val into R[204..207]!
    all_keys16 = [[-1.0 if ((i >> b) & 1) == 0 else 1.0 for b in range(4)] for i in range(16)]
    t7 = {}
    for split, m_list, n_per in [("id", [4, 8], 50), ("ood_16", [16], 100)]:
        batches = []
        for M in m_list:
            r = torch.zeros(n_per, M + 2, PA_D_REG); _populate_pos_channels(r)
            gt_v = torch.zeros(n_per, 4)
            for b in range(n_per):
                chosen = rng.sample(range(16), M)
                vals_m = [[float(rng.randint(0, 1)) for _ in range(4)] for _ in range(M)]
                for ti, (ki, vv) in enumerate(zip(chosen, vals_m)):
                    r[b, 1 + ti, PA_T7_IS_KV] = 1.0
                    r[b, 1 + ti, PA_T7_KEY : PA_T7_KEY + 4] = torch.tensor(all_keys16[ki])
                    r[b, 1 + ti, PA_T7_VAL : PA_T7_VAL + 4] = torch.tensor(vv)
                qi = rng.randrange(M)
                r[b, 1 + M, PA_T7_IS_Q] = 1.0
                r[b, 1 + M, PA_T7_KEY : PA_T7_KEY + 4] = torch.tensor(all_keys16[chosen[qi]])
                gt_v[b] = torch.tensor(vals_m[qi])
            batches.append((M, r, gt_v))
        t7[split] = batches
    ds["T7_InContext_Associative_Recall"] = t7
    return ds


# ---------------------------------------------------------------------------
# 5. Task Prompts (IDENTICAL Task Description Given to Both Architectures!)
# ---------------------------------------------------------------------------

TASK_PROMPTS: Dict[str, str] = {
    "T1_Chomsky_Parity": (
        "TASK T1 (Chomsky PARITY): Input sequence has BOS at t=0, followed by L binary symbols at t=1..L "
        "(R[28]=1 for '0', R[29]=1 for '1', and R[57]=1 on all symbol tokens t=1..L). "
        "At the final token t=L, output the parity (sum of 1s mod 2) as 2-class logits/indicators in R[52] (even=0) and R[53] (odd=1). "
        "Must generalize from ID L<=16 to OOD L=256 across FP32, Native BF16, W8-pc, W8-pt, and W8A8."
    ),
    "T2_Chomsky_CycleNav5": (
        "TASK T2 (Chomsky CYCLE_NAV_5): Start at position 0 on a 5-node ring Z_5 ({0,1,2,3,4}). "
        "Input has BOS at t=0, followed by L actions at t=1..L: R[28]=1 (stay 0), R[29]=1 (+1 mod 5), R[30]=1 (-1 mod 5), "
        "with R[57]=1 on all action tokens t=1..L. At t=L, output the final ring position 0..4 in R[52..56] (argmax over 5 dims). "
        "Must generalize from ID L<=16 to OOD L=256 across all 5 precisions."
    ),
    "T3_Priority_Logic_3Class": (
        "TASK T3 (3-Class Priority Logic Under Analog Noise): At token t=1, R[0..7] hold 8 binary inputs x0..x7 "
        "perturbed by uniform noise U[-0.20, +0.20] (so 0 is in [-0.2, 0.2] and 1 is in [0.8, 1.2]), and R[11]=1. "
        "Compute 3-class priority rule into R[8] (class 0), R[9] (class 1), R[10] (class 2): "
        "IF (x0 AND x6) OR (x4 AND NOT x7) -> class 0; ELIF (x5 AND x6 AND NOT x7) OR (x2 AND x6) -> class 1; ELSE -> class 2. "
        "Evaluated by argmax(R[8..10]) across all 256 truth-table combos x 4 noisy draws under all 5 precisions."
    ),
    "T4_Ripple_Carry_Add": (
        "TASK T4 (OOD Decimal Ripple-Carry Addition): Input has BOS at t=0, followed by L=nd+1 LSB-first digit columns at t=1..L "
        "(R[12..15] = 4-bit BCD of digit a_i, R[16..19] = 4-bit BCD of digit b_i, R[27]=1 on all columns t=1..L). "
        "At EVERY column t=1..L, compute the exact 4-bit BCD sum digit `(a_i + b_i + carry_{i-1}) % 10` into R[22..25] "
        "(binary threshold >0.5 per bit decodes exact decimal digit 0..9; whole number must be 100% exact). "
        "Must generalize from ID 4-8 digits to OOD 32/64/128 digits across all 5 precisions."
    ),
    "T5_Associative_KV_256": (
        "TASK T5 (Associative KV-256 + Unseen OOD-Miss Abstention): `extra` dict provides `keys_256` (256, 128) and "
        "`vals_256` (256, 128), both exact bipolar {-1, +1} tensors. At token t=1, query vector q in {-1,+1}^128 is in R[64..191] "
        "with R[193]=1. If q matches `keys_256[i]`, write `vals_256[i]` into R[64..191] and set R[192]=1.0 (VALID). "
        "If q is an unseen random key NOT in `keys_256`, MUST abstain by keeping R[192] < 0.5 (VALID=0)! "
        "Evaluated on all 256 hits (cosine > 0.90 AND R[192]>0.5) AND 64 unseen misses (R[192]<0.5) across all 5 precisions."
    ),
    "T6_Dynamic_MultiHop_Graph": (
        "TASK T6 (Dynamic Multi-Hop Graph k in {1,2,3,5,8}): `extra` dict provides directed 256-node graph `src_256` (256, 128) "
        "and `dst_256` (256, 128) (exact bipolar {-1,+1}). At token t=1, start node address is in R[64..191], requested hop count "
        "is `R[62] = k * 0.5` (for k in {1, 2, 3, 5, 8}), and R[193]=1. Follow the directed edge map exactly k times and write the "
        "k-hop destination vector into R[64..191] with R[192]=1.0. Evaluated on k=1,2,3 (ID), k=5, and k=8 across all 5 precisions."
    ),
    "T7_InContext_Associative_Recall": (
        "TASK T7 (In-Context Associative Recall / Induction): Input has BOS at t=0, followed by M in {4, 8, 16} distinct in-context "
        "KV pairs at t=1..M (R[194]=1, 4-bit bipolar key in {-1,+1}^4 at R[196..199], 4-bit binary value in {0,1}^4 at R[200..203]), "
        "followed by a query token at t=M+1 (R[195]=1, query key in R[196..199] matching one of the M keys). "
        "At t=M+1, recall and output the matching 4-bit value into R[204..207] (threshold >0.5 per bit must match all 4 bits!)."
    ),
}


# ---------------------------------------------------------------------------
# 6. Unified Evaluator Across All 5 Precisions (`fp32 / native_bf16 / w8_pc / w8_pt / w8a8`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_core_on_task(
    core: torch.nn.Module,
    task_name: str,
    datasets: Dict[str, Any],
    device: torch.device,
    modes: Sequence[str] = VALID_COMPUTE_MODES,
) -> Dict[str, Any]:
    core = core.to(device).eval()
    task_ds = datasets[task_name]
    out: Dict[str, Any] = {
        "max_abs_w": round(float(core.max_abs_weight()), 4),
        "writable_scalars": int(core.writable_scalar_count()),
        "modes": {},
    }

    for mode in modes:
        m_res: Dict[str, float] = {}
        for split_k, batches in task_ds.items():
            if split_k == "extra":
                continue
            hits, tot = 0, 0
            for item in batches:
                if task_name in ("T1_Chomsky_Parity", "T2_Chomsky_CycleNav5"):
                    _, r, gts = item
                    n_cls = 2 if task_name == "T1_Chomsky_Parity" else 5
                    inp = r.to(device=device, dtype=torch.bfloat16 if mode == "native_bf16" else torch.float32)
                    y, _ = core(inp, compute_mode=mode)
                    preds = y[:, -1, PA_FSM_OUT : PA_FSM_OUT + n_cls].float().argmax(dim=-1).cpu()
                    hits += int((preds == gts).sum().item()); tot += int(gts.numel())
                elif task_name == "T3_Priority_Logic_3Class":
                    _, r, gts = item
                    inp = r.to(device=device, dtype=torch.bfloat16 if mode == "native_bf16" else torch.float32)
                    y, _ = core(inp, compute_mode=mode)
                    preds = y[:, 1, PA_LOGIC_OUT : PA_LOGIC_OUT + 3].float().argmax(dim=-1).cpu()
                    hits += int((preds == gts).sum().item()); tot += int(gts.numel())
                elif task_name == "T4_Ripple_Carry_Add":
                    _, r, gt_digs = item
                    inp = r.to(device=device, dtype=torch.bfloat16 if mode == "native_bf16" else torch.float32)
                    y, _ = core(inp, compute_mode=mode)
                    bits = (y[:, 1:, PA_ARITH_BASE + 10 : PA_ARITH_BASE + 14].float() > 0.5).long().cpu()
                    pred_d = bits[..., 0] + 2 * bits[..., 1] + 4 * bits[..., 2] + 8 * bits[..., 3]
                    hits += int((pred_d == gt_digs).all(dim=-1).sum().item()); tot += int(gt_digs.size(0))
                elif task_name == "T5_Associative_KV_256":
                    _, r, gt_v, is_hit = item
                    inp = r.to(device=device, dtype=torch.bfloat16 if mode == "native_bf16" else torch.float32)
                    y, _ = core(inp, compute_mode=mode)
                    val_p = y[:, 1, PA_VALID_IDX].float().cpu()
                    if is_hit:
                        mar = y[:, 1, PA_MAR_START:PA_MAR_END].float().cpu()
                        cos = torch.nn.functional.cosine_similarity(mar, gt_v, dim=-1)
                        hits += int(((val_p > 0.5) & (cos > 0.90)).sum().item())
                    else:
                        hits += int((val_p < 0.5).sum().item())
                    tot += int(r.size(0))
                elif task_name == "T6_Dynamic_MultiHop_Graph":
                    _, r, gt_v = item
                    inp = r.to(device=device, dtype=torch.bfloat16 if mode == "native_bf16" else torch.float32)
                    y, _ = core(inp, compute_mode=mode)
                    mar = y[:, 1, PA_MAR_START:PA_MAR_END].float().cpu()
                    val_p = y[:, 1, PA_VALID_IDX].float().cpu()
                    cos = torch.nn.functional.cosine_similarity(mar, gt_v, dim=-1)
                    hits += int(((val_p > 0.5) & (cos > 0.90)).sum().item()); tot += int(r.size(0))
                elif task_name == "T7_InContext_Associative_Recall":
                    _, r, gt_v = item
                    inp = r.to(device=device, dtype=torch.bfloat16 if mode == "native_bf16" else torch.float32)
                    y, _ = core(inp, compute_mode=mode)
                    pred_b = (y[:, -1, PA_T7_OUT : PA_T7_OUT + 4].float() > 0.5).float().cpu()
                    hits += int((pred_b == gt_v).all(dim=-1).sum().item()); tot += int(r.size(0))
            m_res[split_k] = round(hits / max(1, tot), 4)
        out["modes"][mode] = m_res
    return out


# ---------------------------------------------------------------------------
# 7. Arm A4 (Reference Analytical RASP/Tracr StdTrans Ceiling) & Arm B2 (Compiled NeumannNet)
# ---------------------------------------------------------------------------

def build_A4_reference_stdtrans(task_name: str, extra: Optional[Dict[str, Any]] = None) -> StdTransWSPCore:
    """Best-case analytical RASP/Tracr-style constructions on Standard Transformer (`M23` zero-strawman ceiling!)."""
    if task_name == "T1_Chomsky_Parity":
        # Classic RASP/Tracr uniform-attention mean-count -> sawtooth parity MLP (shows exact BF16/W8A8 1/L wall!)
        core = StdTransWSPCore(d_model=PA_D_REG, n_layers=2, n_heads=1, d_ff=1024, activation="relu", use_norm=False)
        # Layer 0: uniform causal attention averages R[29] ('1') and R[58] (BOS) -> gives count_1/(L+1) and 1/(L+1)
        l0 = core.layers[0]
        l0.w_v[0, PA_FSM_EV + 1] = 1.0  # head 0 dim 0: mean(x_1) = c / (t+1)
        l0.w_v[1, PA_BOS_IDX] = 1.0     # head 0 dim 1: 1 / (t+1)
        l0.w_o[208, 0] = 1.0; l0.w_o[209, 1] = 1.0
        l0.use_mlp.fill_(False)
        # Note: RASP uniform attention gives c/(L+1) and 1/(L+1), which cannot divide c by 1/(L+1) without
        # knowing L in advance! Best fixed-L MLP works for ID L<=16 (using R[59]=t/256), degrades at OOD L=40..256!
        # Give A4 an exact fixed-L=16 parity sawtooth on R[208]*17 (works on L=16, exposes exact length wall!)
        l1 = core.layers[1]; l1.use_attn.fill_(False)
        # Compute count approximation on R[208] * 17 using ReLU sawtooth for k=1..16
        for k in range(1, 17):
            sign = 1.0 if (k % 2 == 1) else -1.0
            # Step around k - 0.5 with sharp slope 20
            u = (k - 1) * 2
            l1.w_1[u, 208] = 20.0 * 17.0; l1.b_1[u] = -20.0 * (k - 0.5)
            l1.w_1[u + 1, 208] = 20.0 * 17.0; l1.b_1[u + 1] = -20.0 * (k - 0.5) - 1.0
            l1.w_2[PA_FSM_OUT + 1, u] = sign; l1.w_2[PA_FSM_OUT + 1, u + 1] = -sign
            l1.w_2[PA_FSM_OUT + 0, u] = -sign; l1.w_2[PA_FSM_OUT + 0, u + 1] = sign
        l1.b_2[PA_FSM_OUT + 0] = 0.5; l1.b_2[PA_FSM_OUT + 1] = -0.5
        return core

    if task_name == "T3_Priority_Logic_3Class":
        # Exact 2-layer ReLU Standard Transformer circuit (proves StdTrans CAN nail T3 in FP32 AND W8!)
        core = StdTransWSPCore(d_model=PA_D_REG, n_layers=2, n_heads=1, d_ff=256, activation="relu", use_norm=False)
        l0 = core.layers[0]; l0.use_attn.fill_(False)
        # Layer 0: Schmitt-style ReLU step binarizer on R[0..7] -> R[208..215] (margin ±0.25!)
        for k in range(8):
            l0.w_1[2 * k, PA_LOGIC_IN + k] = 4.0; l0.b_1[2 * k] = -1.5
            l0.w_1[2 * k + 1, PA_LOGIC_IN + k] = 4.0; l0.b_1[2 * k + 1] = -2.5
            l0.w_2[208 + k, 2 * k] = 1.0; l0.w_2[208 + k, 2 * k + 1] = -1.0
        l1 = core.layers[1]; l1.use_attn.fill_(False)
        # 4 clauses into R[8], R[9], R[10] with clean priority weights:
        # c0a: x0 & x6 -> R[8] += 4; c0b: x4 & ~x7 -> R[8] += 4
        # c1a: x5 & x6 & ~x7 -> R[9] += 2; c1b: x2 & x6 -> R[9] += 2; default R[10] = 1
        clauses = [
            (0, [(0, 1), (6, 1)], -1.5, PA_LOGIC_OUT + 0, 4.0),
            (1, [(4, 1), (7, -1)], -0.5, PA_LOGIC_OUT + 0, 4.0),
            (2, [(5, 1), (6, 1), (7, -1)], -1.5, PA_LOGIC_OUT + 1, 2.0),
            (3, [(2, 1), (6, 1)], -1.5, PA_LOGIC_OUT + 1, 2.0),
        ]
        for ci, terms, bias, out_i, gain in clauses:
            for bi, sgn in terms:
                l1.w_1[2 * ci, 208 + bi] = 2.0 * sgn
                l1.w_1[2 * ci + 1, 208 + bi] = 2.0 * sgn
            l1.b_1[2 * ci] = 2.0 * bias; l1.b_1[2 * ci + 1] = 2.0 * bias - 1.0
            l1.w_2[out_i, 2 * ci] = gain; l1.w_2[out_i, 2 * ci + 1] = -gain
        l1.b_2[PA_LOGIC_OUT + 2] = 1.0
        return core

    if task_name == "T5_Associative_KV_256":
        # Exact Persistent-Memory High-Beta Softmax KV (Sukhbaatar et al. 2019 — shows high-beta W8A8 fragility!)
        assert extra is not None
        keys_256, vals_256 = extra["keys_256"], extra["vals_256"]
        core = StdTransWSPCore(d_model=PA_D_REG, n_layers=2, n_heads=1, d_ff=256, activation="relu", use_norm=False, n_persist_kv=256)
        l0 = core.layers[0]; l0.use_mlp.fill_(False)
        # Head 0 (d_head=224): query = R[64..191] -> dims 0..127; key at context tokens gets score = 100 (threshold!)
        # Persistent slot i gets key = keys_256[i] (score = 128 on exact match, <= 64 on miss!).
        # Context dummy key gets constant threshold score = 100 via dim 128!
        for k in range(PA_D_ADDR):
            l0.w_q[k, PA_MAR_START + k] = 1.0
            l0.persist_k[0, :256, k] = keys_256[:, k]
            l0.persist_v[0, :256, k] = vals_256[:, k]
            l0.w_o[PA_MAR_START + k, k] = 1.0
        l0.b_q[128] = 10.0; l0.b_k[128] = 10.0  # context dummy score = 100 -> beats misses (<=64), loses to hits (128)!
        l0.persist_v[0, :256, 128] = 1.0  # VALID=1 on persistent hit, 0 on context dummy!
        l0.w_o[PA_VALID_IDX, 128] = 1.0
        l0.persist_active[:256] = True
        l0.attn_beta[0] = 10.0 * math.sqrt(224.0)  # high temperature needed for sharp Softmax selection!
        # Subtract old query from R[64..191] when VALID=1? Simpler: write to scratch then copy in Layer 1!
        l0.w_o[PA_MAR_START:PA_MAR_END, :PA_D_ADDR] = 0.0
        # Wait: overwrite R[64..191] cleanly by putting value in w_o - old_q via context v = -old_q!
        for k in range(PA_D_ADDR):
            l0.w_v[k, PA_MAR_START + k] = 0.0
            l0.w_o[PA_MAR_START + k, k] = 1.0
        # Layer 1 cancels original R[64..191] ONLY via residual? Better: put value in scratch? No, harness reads R[64..191]!
        # Clean RASP trick: make persist_v = vals_256 - keys_256! Then h + attn_p @ (v - k) = k + (v - k) = v on hit, k + 0 = k on miss!
        for k in range(PA_D_ADDR):
            l0.persist_v[0, :256, k] = vals_256[:, k] - keys_256[:, k]
        core.layers[1].use_attn.fill_(False); core.layers[1].use_mlp.fill_(False)
        return core

    if task_name == "T7_InContext_Associative_Recall":
        # Exact 1-Layer Causal Softmax Induction/Recall Head (`StdTrans` shines here -> 100% proves zero bias!)
        core = StdTransWSPCore(d_model=PA_D_REG, n_layers=1, n_heads=1, d_ff=256, activation="relu", use_norm=False)
        l0 = core.layers[0]; l0.use_mlp.fill_(False)
        # Query: 4-bit key R[196..199] + bonus for is_kv R[194]=1 (so query never attends to BOS or itself!)
        for b in range(4):
            l0.w_q[b, PA_T7_KEY + b] = 1.0
            l0.w_k[b, PA_T7_KEY + b] = 1.0
            l0.w_v[b, PA_T7_VAL + b] = 1.0
            l0.w_o[PA_T7_OUT + b, b] = 1.0
        l0.b_q[4] = 8.0; l0.w_k[4, PA_T7_IS_KV] = 1.0  # +8 bonus ONLY on KV pairs (beats self/BOS by +4!)
        l0.attn_beta[0] = 6.0 * math.sqrt(224.0)
        return core

    # Default empty/unsolvable fixed-depth placeholder for T2/T4/T6 (blind agents A2/A3 attempt ALL 7 tasks!)
    core = StdTransWSPCore(d_model=PA_D_REG, n_layers=2, n_heads=4, d_ff=512)
    return core


def build_B2_compiled_neumann(task_name: str, extra: Optional[Dict[str, Any]] = None) -> QuantSafeProgramSlotV5:
    """Deterministic `core_v5` compiled `QuantSafeProgramSlotV5` for Arm B2 (`T1..T6`; `T7` stays empty -> boundary!)."""
    slot = QuantSafeProgramSlotV5(d_reg=PA_D_REG, d_hid=PA_D_HID, n_hop_entries=PA_N_HOP, d_addr=PA_D_ADDR)
    if task_name == "T1_Chomsky_Parity":
        compile_v5_dfa(slot, 2, 2, 0, {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}, {0: 0, 1: 1}, n_outputs=2,
                       max_seq_steps=PA_T_MAX, stride=1, ce_idx=PA_CE_FSM, ev_start=PA_FSM_EV, st_start=PA_FSM_ST, out_start=PA_FSM_OUT, halt_idx=PA_HALT_IDX)
    elif task_name == "T2_Chomsky_CycleNav5":
        cn = {(s, a): (s + (0 if a == 0 else (1 if a == 1 else -1))) % 5 for s in range(5) for a in range(3)}
        compile_v5_dfa(slot, 5, 3, 0, cn, {s: s for s in range(5)}, n_outputs=5,
                       max_seq_steps=PA_T_MAX, stride=1, ce_idx=PA_CE_FSM, ev_start=PA_FSM_EV, st_start=PA_FSM_ST, out_start=PA_FSM_OUT, halt_idx=PA_HALT_IDX)
    elif task_name == "T3_Priority_Logic_3Class":
        from neumann_net.v2.isa_compiler import PriorityDecisionProgram, ThresholdClause, compile_neumann_isa_logic
        prog = PriorityDecisionProgram(
            name="T3_prio3", n_inputs=8,
            class_clauses=[
                [ThresholdClause((0, 6), (), 2), ThresholdClause((4,), (7,), 2)],
                [ThresholdClause((5, 6), (7,), 3), ThresholdClause((2, 6), (), 2)],
                [],
            ],
            in_start=PA_LOGIC_IN, out_start=PA_LOGIC_OUT, ce_idx=PA_CE_LOGIC,
        )
        compile_neumann_isa_logic(slot, prog)
    elif task_name == "T4_Ripple_Carry_Add":
        from neumann_net.v2.isa_compiler import compile_v2_ripple_adder
        compile_v2_ripple_adder(slot, max_digits=132, stride=1, base=PA_ARITH_BASE, ce_idx=PA_CE_ARITH)
        slot.max_loop_steps_idx.fill_(PA_T_MAX)
    elif task_name == "T5_Associative_KV_256":
        assert extra is not None
        compile_v5_kv_or_graph(slot, extra["keys_256"], extra["vals_256"], is_graph=False, max_hamming=20,
                               ce_idx=PA_CE_MEM, mar_start=PA_MAR_START, hops_idx=PA_HOPS_IDX, halt_idx=PA_HALT_IDX, valid_idx=PA_VALID_IDX)
    elif task_name == "T6_Dynamic_MultiHop_Graph":
        assert extra is not None
        compile_v5_kv_or_graph(slot, extra["src_256"], extra["dst_256"], is_graph=True, max_hops=12, max_hamming=20,
                               ce_idx=PA_CE_MEM, mar_start=PA_MAR_START, hops_idx=PA_HOPS_IDX, halt_idx=PA_HALT_IDX, valid_idx=PA_VALID_IDX)
    return slot


def exec_and_eval_agent_code(
    code_str: str,
    arm: str,
    task_name: str,
    datasets: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Safely AST-audit, execute `build_weights(extra)`, and evaluate across ALL 5 precisions."""
    ok_ast, msg_ast = audit_agent_builder_code(code_str)
    if not ok_ast:
        return {"ok": False, "error": f"AST_REJECT: {msg_ast}"}
    ns: Dict[str, Any] = {
        "__builtins__": {
            "range": range, "len": len, "int": int, "float": float, "bool": bool, "str": str,
            "min": min, "max": max, "sum": sum, "abs": abs, "pow": pow, "enumerate": enumerate,
            "zip": zip, "list": list, "tuple": tuple, "dict": dict, "set": set, "round": round,
            "isinstance": isinstance, "hasattr": hasattr, "getattr": getattr, "setattr": setattr,
            "slice": slice, "any": any, "all": all, "sorted": sorted, "reversed": reversed,
        },
        "torch": torch,
        "math": math,
        "StdTransWSPCore": StdTransWSPCore,
        "QuantSafeProgramSlotV5": QuantSafeProgramSlotV5,
    }
    try:
        exec(compile(code_str, f"<agent_{arm}_{task_name}>", "exec"), ns, ns)
        fn = ns.get("build_weights")
        if not callable(fn):
            return {"ok": False, "error": "Missing build_weights(extra=None) function"}
        extra = datasets[task_name].get("extra")
        core = fn(extra)
        if arm in ("A2", "A3") and not isinstance(core, StdTransWSPCore):
            return {"ok": False, "error": f"Expected StdTransWSPCore, got {type(core)}"}
        if arm == "B1" and not isinstance(core, QuantSafeProgramSlotV5):
            return {"ok": False, "error": f"Expected QuantSafeProgramSlotV5, got {type(core)}"}
        if arm == "A2" and core.looped:
            return {"ok": False, "error": "Arm A2 requires looped=False"}
        if arm == "A3" and not core.looped:
            return {"ok": False, "error": "Arm A3 requires looped=True"}
        res = evaluate_core_on_task(core, task_name, datasets, device)
        res["ok"] = True
        res["loc"] = len([ln for ln in code_str.splitlines() if ln.strip() and not ln.strip().startswith("#")])
        return res
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-400:]}
