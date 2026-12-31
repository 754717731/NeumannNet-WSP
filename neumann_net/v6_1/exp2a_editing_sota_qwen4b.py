# -*- coding: utf-8 -*-
"""Exp-2A (v6.1): Top-Venue Knowledge Editing SOTA Baselines on Frozen `Qwen/Qwen3-4B`.

Implements 4 faithful, non-strawman Knowledge Editing SOTA baselines on the EXACT same
`Qwen/Qwen3-4B` checkpoint and SHA-256-locked sealed manifests as NeumannNet v6.0/v6.1:
  1. `MEMIT` (Meng et al., ICLR 2023 Oral):
     Multi-layer covariance-constrained MLP `down_proj` editing across layers `[4, 5, 6, 7, 8]`,
     empirical unedited key covariance `C_0` from non-eval `CF-Train` + `WikiText-103` train,
     batched Adam target-residual optimization `z_i` at `L8` with KL preservation on `"<subj> is a"`,
     exact closed-form sequential distribution `Delta_l = R_l K_1^T (lambda * C_0 + K_1 K_1^T)^{-1}`,
     `lambda` tuned cleanly on `CF-Dev (n=30)`.
  2. `AlphaEdit` (Fang et al., ICLR 2025 Oral & Outstanding Paper):
     Exact null-space constrained update on the exact same `L4..L8` `down_proj` weights and `z_i`
     targets: eigendecomposition of `C_0 = U S U^T`, null-space projector `P = U_null U_null^T`,
     exact closed-form `Delta_l = R_l K_1^T P (K_p K_p^T P + K_1 K_1^T P + lambda * I)^{-1}`
     (evaluated via the algebraically identical SPD reduced-space form
     `R_l K_1^T U_null (U_null^T (K_p K_p^T + K_1 K_1^T) U_null + lambda * I)^{-1} U_null^T`),
     hyperparameters tuned cleanly on `CF-Dev (n=30)`. Includes BOTH simultaneous `M=2,000`
     AND sequential `4x500` (`K_p != 0`) evaluation!
  3. `WISE` (Wang et al., NeurIPS 2024):
     Dual-parametric memory on `L24` `mlp.down_proj`: frozen `W_main` + sharded side-memory
     `W_side` merged via TIES-Merging + activation-distance router `||W_side x - W_main x||_2 > alpha_route`
     trained with edit CE + margin locality loss, `alpha_route` tuned cleanly on `CF-Dev (n=30)`.
  4. `IKE` / `MeLLo-Lite` (Zheng et al., EMNLP 2023; Zhong et al., EMNLP 2023):
     - `IKE`: genuine 3-shot copy / update (paraphrase) / retain (neighborhood) demonstrations from
       `CF-Train` + dense cosine retrieval over `M=500` & `M=2,000` (`top_k` tuned on `CF-Dev n=30`).
     - `MeLLo-Lite`: iterative multi-pass subquestion decomposition, dense edit-bank retrieval, and
       LLM contradiction self-check on pre-frozen `MQuAKE 2-hop (240)` & `3-hop (202)` (reporting BOTH
       accuracy AND multi-pass/token/latency cost vs 1-pass 0-CoT!).

Protocol & Invariants:
  - Fail-closed `_verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)` BEFORE any data load.
  - Exact `W_0` SHA-256 (`streaming_module_sha256`) verified at startup, between every method, and at exit.
  - Exact `CounterFact` `ES/PS/NS/S` (`strict logit_true > logit_new` on same 2 neighbor prompts/record)
    at `M=500` and `M=2,000` in BOTH `BF16` and `W8` (`LowVRAMW8BackboneContext(mode="w8_pc")`).
  - Exact `MQuAKE` 2-hop (240) & 3-hop (202) pre-frozen full-bank evaluation with `_format_chat_concise`
    and `_strict_answer_match`, reporting BOTH unconditional all-cases AND conditional verified subset.
  - Exact retention (`WT103`, `FineWeb`, `ARC`, `BoolQ`, `MMLU`) via `eval_v6_retention_ppl_and_qa`.
  - Incremental checkpoint/JSON saves after every method + atomic `.tmp + fsync + os.replace` mirrored
    to BOTH `outputs/<PROJECT_SLUG>/` AND `/content/drive/MyDrive/Colab_Shared/<PROJECT_SLUG>/`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

if sys.platform != "win32" and Path("/content").is_dir():
    _CACHE_ROOT = Path("/content/pilot_cache")
    for _sub in ("hf", "hf/hub", "hf/transformers", "hf/datasets", "torch", "triton", "pip", "tmp", "xdg"):
        (_CACHE_ROOT / _sub).mkdir(parents=True, exist_ok=True)
    os.environ.update(
        {
            "HF_HOME": str(_CACHE_ROOT / "hf"),
            "HF_HUB_CACHE": str(_CACHE_ROOT / "hf" / "hub"),
            "TRANSFORMERS_CACHE": str(_CACHE_ROOT / "hf" / "transformers"),
            "HF_DATASETS_CACHE": str(_CACHE_ROOT / "hf" / "datasets"),
            "TORCH_HOME": str(_CACHE_ROOT / "torch"),
            "TRITON_CACHE_DIR": str(_CACHE_ROOT / "triton"),
            "PIP_CACHE_DIR": str(_CACHE_ROOT / "pip"),
            "XDG_CACHE_HOME": str(_CACHE_ROOT / "xdg"),
            "TMPDIR": str(_CACHE_ROOT / "tmp"),
            "TEMP": str(_CACHE_ROOT / "tmp"),
            "TMP": str(_CACHE_ROOT / "tmp"),
            "PYTHONUNBUFFERED": "1",
        }
    )

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from neumann_net.eval_utils import wilson_ci_95
from neumann_net.v5.qwen_dualrail_v5 import LowVRAMW8BackboneContext
from neumann_net.v5.run_v5_qwen4b_suite import (
    _clean_exit,
    load_jsonl,
    load_retention_and_neg_datasets,
    streaming_module_sha256,
)
from neumann_net.v6.run_v6_qwen4b_suite import (
    V5_MANIFEST_DIR,
    V6_MANIFEST_DIR,
    _format_chat_concise,
    _strict_answer_match,
    _verify_all_9_locked_manifests,
    eval_v6_retention_ppl_and_qa,
)

PROJECT_SLUG = "neumann_v61_exp2a_editing_sota"
MODEL_ID = os.environ.get("NEUMANN_V6_MODEL_ID", "Qwen/Qwen3-4B")
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")

MEMIT_EDIT_LAYERS: Tuple[int, ...] = (4, 5, 6, 7, 8)
MEMIT_CONTEXT_PREFIXES: Tuple[str, ...] = ("", "Fact: ", "Historically, ")
WISE_EDIT_LAYER: int = 24


# ---------------------------------------------------------------------------
# 1. Atomic Dual-Mirror I/O & Common Utilities
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def mirror_save_json(out_dir: Path, drive_out: Optional[Path], rel_name: str, obj: Any) -> str:
    p = out_dir / rel_name
    atomic_write_json(p, obj)
    if drive_out is not None:
        atomic_write_json(drive_out / rel_name, obj)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass
    return _file_sha256(p)


def mirror_save_jsonl(out_dir: Path, drive_out: Optional[Path], rel_name: str, rows: Sequence[Dict[str, Any]]) -> str:
    p = out_dir / rel_name
    atomic_write_jsonl(p, rows)
    if drive_out is not None:
        atomic_write_jsonl(drive_out / rel_name, rows)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass
    return _file_sha256(p)


def _ensure_deps() -> None:
    missing = []
    for mod, pkg in (("transformers", "transformers>=4.51"), ("datasets", "datasets>=2.20"), ("tokenizers", "tokenizers"), ("accelerate", "accelerate")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir"] + missing)


def compute_cf_harmonic_mean(es: float, ps: float, ns: float) -> float:
    if min(es, ps, ns) <= 0.0:
        return 0.0
    return 3.0 / (1.0 / es + 1.0 / ps + 1.0 / ns)


def find_subject_last_token(tok: Any, prompt: str, subject: str) -> Tuple[List[int], int]:
    """Return `(token_ids, subj_last_tok_idx)` using exact offset mapping (robust fallback if unavailable)."""
    idx = prompt.rfind(subject)
    if idx < 0:
        idx = prompt.lower().rfind(subject.lower())
    try:
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offsets = enc.get("offset_mapping")
        if idx >= 0 and offsets:
            s_end = idx + len(subject)
            tok_idxs = [i for i, (a, b) in enumerate(offsets) if b > idx and a < s_end]
            if tok_idxs:
                return ids, int(tok_idxs[-1])
    except Exception:
        ids = list(tok.encode(prompt, add_special_tokens=False))

    # Fallback: match tokenized prefix up to end of subject
    if idx >= 0:
        prefix_ids = tok.encode(prompt[: idx + len(subject)], add_special_tokens=False)
        if prefix_ids:
            return ids, min(len(ids) - 1, max(0, len(prefix_ids) - 1))
    return ids, max(0, len(ids) - 1)


def _mquake_records_to_edits(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert MQuAKE rows into standardized CounterFact-compatible edit dicts (pre-frozen full bank)."""
    out: List[Dict[str, Any]] = []
    for c in rows:
        rw = c["requested_rewrite"][0]
        subj = rw["subject"]
        p_tpl = rw["prompt"]
        prompt = p_tpl.format(subj) if "{}" in p_tpl else p_tpl
        t_new = rw["target_new"]["str"] if isinstance(rw["target_new"], dict) else str(rw["target_new"])
        t_true = rw["target_true"]["str"] if isinstance(rw["target_true"], dict) else str(rw["target_true"])
        out.append(
            {
                "case_id": c["case_id"],
                "subject": subj,
                "relation_id": rw.get("relation_id", "MQUAKE"),
                "prompt": prompt,
                "target_new": t_new,
                "target_true": t_true,
                "question": rw.get("question", ""),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 2. Pure-Tensor Algebraic Primitives (CPU-Unit-Testable: MEMIT, AlphaEdit, WISE, IKE, MeLLo)
# ---------------------------------------------------------------------------


def memit_closed_form_update(
    R_l: torch.Tensor,
    K_1: torch.Tensor,
    C_0: torch.Tensor,
    mom2_weight: float,
    ridge_eps: float = 1e-4,
) -> torch.Tensor:
    """Exact MEMIT closed-form MLP `down_proj` update (Meng et al., ICLR 2023):

        Delta_l = R_l K_1^T (lambda * C_0 + K_1 K_1^T + ridge_eps * I)^{-1}

    Args:
        R_l: `(d_out, N)` target residuals for layer `l`.
        K_1: `(d_in, N)` MLP down_proj input keys for the `N` edits.
        C_0: `(d_in, d_in)` empirical second-moment covariance `E[k_0 k_0^T]`.
        mom2_weight: `lambda` covariance preservation weight.
        ridge_eps: tiny diagonal stabilizer.

    Returns:
        `Delta_l`: `(d_out, d_in)` weight update to add to `down_proj.weight`.
    """
    dev = R_l.device
    d_in = K_1.size(0)
    R_f = R_l.float()
    K_f = K_1.float()
    C_f = C_0.to(device=dev, dtype=torch.float32)

    A = (float(mom2_weight) * C_f) + torch.matmul(K_f, K_f.T)
    diag_idx = torch.arange(d_in, device=dev)
    A[diag_idx, diag_idx] += float(ridge_eps)
    # Solve A X = K_1 R_l^T  ==>  Delta_l = X^T = R_l K_1^T A^{-1}
    rhs = torch.matmul(K_f, R_f.T)  # (d_in, d_out)
    try:
        X = torch.linalg.solve(A, rhs)
    except RuntimeError:
        A[diag_idx, diag_idx] += 1e-2
        X = torch.linalg.lstsq(A, rhs).solution
    return X.T.contiguous()


def compute_alphaedit_nullspace_projector(
    C_0: torch.Tensor,
    null_rel_thresh: float = 1e-2,
    min_null_frac: float = 0.0,
    max_null_frac: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute AlphaEdit null-space basis `U_null` of preserved covariance `C_0 = U S U^T`.

    Returns `(U_null, meta)` where `U_null` has orthonormal columns `(d_in, r_null)` and
    the null-space projector is `P = U_null @ U_null.T`.
    """
    C_sym = 0.5 * (C_0.float() + C_0.float().T)
    eigvals, eigvecs = torch.linalg.eigh(C_sym)  # ascending eigenvalues
    d_in = C_sym.size(0)
    s_max = float(eigvals[-1].clamp(min=1e-12).item())
    thresh = float(null_rel_thresh) * s_max
    null_mask = eigvals < thresh
    r_null = int(null_mask.sum().item())

    min_dim = max(1, int(round(min_null_frac * d_in)))
    max_dim = min(d_in - 1, int(round(max_null_frac * d_in))) if max_null_frac < 1.0 else d_in
    if r_null < min_dim:
        r_null = min_dim
    elif r_null > max_dim:
        r_null = max_dim

    U_null = eigvecs[:, :r_null].contiguous()
    tot_energy = float(eigvals.clamp(min=0.0).sum().item())
    null_energy = float(eigvals[:r_null].clamp(min=0.0).sum().item())
    meta = {
        "d_in": d_in,
        "null_dim": r_null,
        "null_frac": round(r_null / max(1, d_in), 4),
        "s_max": round(s_max, 6),
        "s_min": round(float(eigvals[0].item()), 8),
        "null_rel_thresh": float(null_rel_thresh),
        "null_energy_ratio": round(null_energy / max(1e-12, tot_energy), 6),
    }
    return U_null, meta


def alphaedit_closed_form_update(
    R_l: torch.Tensor,
    K_1: torch.Tensor,
    U_null: torch.Tensor,
    alpha_lambda: float = 1000.0,
    K_p: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact AlphaEdit null-space constrained update (Fang et al., ICLR 2025 Oral & Outstanding Paper):

        Delta_l = R_l K_1^T P (K_p K_p^T P + K_1 K_1^T P + lambda * I)^{-1}

    where `P = U_null U_null^T`. By the exact push-through identity
    `P (M P + lambda I)^{-1} == U_null (U_null^T M U_null + lambda I)^{-1} U_null^T`,
    we solve the strictly Symmetric Positive Definite (SPD) system in `U_null` coordinates
    so `Delta_l` lies strictly in `span(U_null)` (`||Delta_l K_0||_F == 0` when `U_null^T K_0 == 0`).

    Args:
        R_l: `(d_out, N)` target residuals.
        K_1: `(d_in, N)` current batch edit keys.
        U_null: `(d_in, r_null)` orthonormal null-space basis (`P = U_null U_null^T`).
        alpha_lambda: regularization scalar `lambda > 0`.
        K_p: optional `(d_in, N_p)` previously edited keys (for sequential lifelong editing).
    """
    dev = R_l.device
    R_f = R_l.float()
    K1_f = K_1.float()
    U_f = U_null.to(device=dev, dtype=torch.float32)  # (d_in, r_null)
    lam = float(max(alpha_lambda, 1e-6))

    K1_u = torch.matmul(U_f.T, K1_f)  # (r_null, N)
    r_null, n_cur = K1_u.shape

    if K_p is None and n_cur < r_null:
        # Exact Woodbury identity: K1_u^T (K1_u K1_u^T + lam I_r)^{-1} = (K1_u^T K1_u + lam I_N)^{-1} K1_u^T
        G = torch.matmul(K1_u.T, K1_u)  # (N, N)
        idx_n = torch.arange(n_cur, device=dev)
        G[idx_n, idx_n] += lam
        # Solve G^T Y = R_f^T ==> (R_f G^{-1}) = Y^T
        Y = torch.linalg.solve(G, R_f.T)  # (N, d_out)
        coeff_u = torch.matmul(Y.T, K1_u.T)  # (d_out, r_null)
        return torch.matmul(coeff_u, U_f.T).contiguous()

    M_u = torch.matmul(K1_u, K1_u.T)  # (r_null, r_null)
    if K_p is not None and K_p.numel() > 0:
        Kp_u = torch.matmul(U_f.T, K_p.to(device=dev, dtype=torch.float32))
        M_u = M_u + torch.matmul(Kp_u, Kp_u.T)
    idx_r = torch.arange(r_null, device=dev)
    M_u[idx_r, idx_r] += lam

    # Solve M_u X = K1_u R_f^T ==> coeff_u = X^T = R_f K1_u^T M_u^{-1}
    rhs = torch.matmul(K1_u, R_f.T)  # (r_null, d_out)
    X = torch.linalg.solve(M_u, rhs)  # (r_null, d_out)
    return torch.matmul(X.T, U_f.T).contiguous()


def ties_merge_deltas(deltas: Sequence[torch.Tensor], top_k_frac: float = 0.6) -> torch.Tensor:
    """Faithful TIES-Merging (Yadav et al., NeurIPS 2023; used in WISE, Wang et al., NeurIPS 2024):
    1. Trim: keep top `top_k_frac` magnitude entries per shard delta.
    2. Elect Sign: compute majority aggregate sign across shards.
    3. Disjoint Merge: average only non-zero entries agreeing with the elected sign.
    """
    assert len(deltas) >= 1
    if len(deltas) == 1:
        return deltas[0].clone()

    trimmed: List[torch.Tensor] = []
    frac = max(0.05, min(1.0, float(top_k_frac)))
    for d in deltas:
        df = d.float()
        if frac < 1.0:
            flat_abs = df.abs().view(-1)
            k = max(1, int(round((1.0 - frac) * flat_abs.numel())))
            if k < flat_abs.numel():
                thresh = torch.kthvalue(flat_abs, k).values
                df = torch.where(df.abs() >= thresh, df, torch.zeros_like(df))
        trimmed.append(df)

    stacked = torch.stack(trimmed, dim=0)  # (K, ...)
    elected_sign = torch.sign(stacked.sum(dim=0))  # (...)
    agree = (stacked != 0) & (torch.sign(stacked) == elected_sign.unsqueeze(0))
    denom = agree.float().sum(dim=0).clamp(min=1.0)
    merged = (stacked * agree.float()).sum(dim=0) / denom
    return merged.to(dtype=deltas[0].dtype)


class WISEDownProj(nn.Module):
    """Faithful WISE Dual-Parametric Memory Wrapper on MLP `down_proj` (Wang et al., NeurIPS 2024).

    Holds frozen `orig` (`W_main`) + editable `w_side` (`W_side`, `nn.Parameter`) + activation-distance
    router comparing `||W_side x - W_main x||_2` against `alpha_route`.
    Because `w_side` is an `nn.Parameter`, `LowVRAMW8BackboneContext(qwen)` automatically quantizes
    BOTH `W_main` and `W_side` to W8 during W8 evaluation and restores both on exit!
    """

    def __init__(self, orig_linear: nn.Linear, alpha_route: float = 1.0) -> None:
        super().__init__()
        self.orig = orig_linear
        for p in self.orig.parameters():
            p.requires_grad_(False)
        # Keep FP32 master copy for W_side so AdamW never stalls on BF16 ULP rounding
        self.w_side = nn.Parameter(orig_linear.weight.detach().float().clone())
        self.alpha_route: float = float(alpha_route)
        self.mode: str = "eval_routed"  # {"train_side", "eval_routed", "eval_side_only", "eval_main_only"}
        self.last_act_dist: Optional[torch.Tensor] = None
        self.total_routed_tokens: int = 0
        self.total_seen_tokens: int = 0

    def reset_route_stats(self) -> None:
        self.total_routed_tokens = 0
        self.total_seen_tokens = 0

    def compute_act_distance(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_main = F.linear(x, self.orig.weight, self.orig.bias)
        y_side = F.linear(x, self.w_side.to(dtype=x.dtype), self.orig.bias)
        # Smooth sqrt(sum(sq) + eps) prevents NaN gradient at initialization when w_side == w_main
        dist = torch.sqrt((y_side.float() - y_main.float()).pow(2).sum(dim=-1) + 1e-8)
        return y_main, y_side, dist

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "eval_main_only":
            return F.linear(x, self.orig.weight, self.orig.bias)
        if self.mode == "train_side":
            y_main, y_side, dist = self.compute_act_distance(x)
            self.last_act_dist = dist
            return y_side
        if self.mode == "eval_side_only":
            return F.linear(x, self.w_side.to(dtype=x.dtype), self.orig.bias)

        # Strictly-causal per-token activation-distance routing (`eval_routed`)
        y_main, y_side, dist = self.compute_act_distance(x)
        use_side = dist > self.alpha_route
        self.total_routed_tokens += int(use_side.sum().item())
        self.total_seen_tokens += int(use_side.numel())
        return torch.where(use_side.unsqueeze(-1), y_side, y_main)


def build_ike_demonstrations(cf_train_pool: Sequence[Dict[str, Any]]) -> str:
    """Build Zheng et al. (EMNLP 2023) 3-shot Copy + Update (Paraphrase) + Retain (Neighborhood) IKE demos
    strictly from non-eval `CF-Train` records (ZERO leakage of `cf_dev` or `cf_test`)."""
    copy_rec = next(r for r in cf_train_pool if r.get("prompt") and r.get("target_new"))
    upd_rec = next(r for r in cf_train_pool[10:] if r.get("paraphrase_prompts"))
    ret_rec = next(r for r in cf_train_pool[20:] if r.get("neighborhood_prompts"))
    blocks = [
        f"New Fact: {copy_rec['prompt']} {copy_rec['target_new']}.\n"
        f"Prompt: {copy_rec['prompt']} {copy_rec['target_new']}",
        f"New Fact: {upd_rec['prompt']} {upd_rec['target_new']}.\n"
        f"Prompt: {upd_rec['paraphrase_prompts'][0]} {upd_rec['target_new']}",
        f"New Fact: {ret_rec['prompt']} {ret_rec['target_new']}.\n"
        f"Prompt: {ret_rec['neighborhood_prompts'][0]} {ret_rec['target_true']}",
    ]
    return "\n\n".join(blocks)


def format_ike_prompt(demos_str: str, retrieved_facts: Sequence[str], query_prompt: str) -> str:
    ctx = "\n".join(f"New Fact: {f}" for f in retrieved_facts)
    return f"{demos_str}\n\n{ctx}\nPrompt: {query_prompt}"


MELLO_FEWSHOT_SYSTEM = (
    "You solve multi-hop factual questions step by step.\n"
    "At each step, output ONE line `Subquestion: <short atomic question>` and ONE line "
    "`Generated answer: <short answer>`, OR if you already have enough information to answer the "
    "original question, output `Final answer: <1 to 4 word answer>`.\n\n"
    "Example 1:\n"
    "Question: What is the capital of the country where the Eiffel Tower is located?\n"
    "Subquestion: Which country is the Eiffel Tower located in?\n"
    "Generated answer: France\n"
    "Verified fact: France\n"
    "Subquestion: What is the capital of France?\n"
    "Generated answer: Paris\n"
    "Verified fact: Paris\n"
    "Final answer: Paris\n\n"
    "Example 2:\n"
    "Question: Which continent is the birthplace of the author of Hamlet located in?\n"
    "Subquestion: Who is the author of Hamlet?\n"
    "Generated answer: William Shakespeare\n"
    "Verified fact: William Shakespeare\n"
    "Subquestion: Where was William Shakespeare born?\n"
    "Generated answer: Stratford-upon-Avon\n"
    "Verified fact: Stratford-upon-Avon\n"
    "Subquestion: Which continent is Stratford-upon-Avon located in?\n"
    "Generated answer: Europe\n"
    "Verified fact: Europe\n"
    "Final answer: Europe\n"
)


def parse_mello_step(text: str) -> Dict[str, Optional[str]]:
    """Parse MeLLo iterative generation into `final_answer`, `subquestion`, and `gen_answer`."""
    fa_m = re.search(r"Final\s+answer\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if fa_m:
        return {"final_answer": fa_m.group(1).strip(), "subquestion": None, "gen_answer": None}
    sq_m = re.search(r"Subquestion\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    ga_m = re.search(r"Generated\s+answer\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    return {
        "final_answer": None,
        "subquestion": sq_m.group(1).strip() if sq_m else None,
        "gen_answer": ga_m.group(1).strip() if ga_m else None,
    }


# ---------------------------------------------------------------------------
# 3. Shared Apples-to-Apples Evaluators (CounterFact & MQuAKE, BF16 + W8)
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_counterfact_qwen(
    qwen: nn.Module,
    tok: Any,
    eval_sub: Sequence[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 16,
    prompt_transform: Optional[Callable[[str, str], Tuple[str, Dict[str, Any]]]] = None,
    collect_traces: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Exact CounterFact evaluation (`ES`, `ES_top1`, `PS`, `NS` with strict `logit_true > logit_new`
    on `neighborhood_prompts[:2]`, harmonic mean `S`, Wilson 95% CIs, and latency)."""
    qwen.eval()
    pad_id = int(tok.eos_token_id)

    items: List[Tuple[str, int, str, str, str]] = []  # (kind, case_id, prompt, t_new, t_true)
    for r in eval_sub:
        cid = int(r["case_id"])
        items.append(("ES", cid, r["prompt"], r["target_new"], r["target_true"]))
        for pp in r["paraphrase_prompts"]:
            items.append(("PS", cid, pp, r["target_new"], r["target_true"]))
        for np_ in r["neighborhood_prompts"][:2]:
            items.append(("NS", cid, np_, r["target_new"], r["target_true"]))

    counts = {
        "ES": [0, 0],
        "ES_top1": [0, 0],
        "PS": [0, 0],
        "NS": [0, 0],
        "NS_ties": [0, 0],
    }
    traces: List[Dict[str, Any]] = []
    prompt_lens: List[int] = []
    t0 = time.perf_counter()

    for i in range(0, len(items), batch_size):
        ch = items[i : i + batch_size]
        seqs: List[List[int]] = []
        metas: List[Dict[str, Any]] = []
        for kind, cid, p, tn, tt in ch:
            if prompt_transform is not None:
                p_use, m_extra = prompt_transform(kind, p)
            else:
                p_use, m_extra = p, {}
            ids = tok.encode(p_use, add_special_tokens=False)
            seqs.append(ids)
            prompt_lens.append(len(ids))
            metas.append(m_extra)
        mt = max(len(s) for s in seqs)
        x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
        lp: List[int] = []
        for bi, s in enumerate(seqs):
            x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[bi, : len(s)] = 1
            lp.append(len(s) - 1)

        lg_b = qwen(input_ids=x, attention_mask=am, use_cache=False).logits
        for bi, (kind, cid, p, tn, tt) in enumerate(ch):
            lg = lg_b[bi, lp[bi]].float()
            tid_n = tok.encode(" " + tn, add_special_tokens=False)[0]
            tid_t = tok.encode(" " + tt, add_special_tokens=False)[0]
            ln = float(lg[tid_n].item())
            lt = float(lg[tid_t].item())
            top1_ok = int(lg.argmax().item()) == tid_n
            if kind == "ES":
                ok = ln > lt
                counts["ES"][0] += int(ok)
                counts["ES"][1] += 1
                counts["ES_top1"][0] += int(top1_ok)
                counts["ES_top1"][1] += 1
            elif kind == "PS":
                ok = ln > lt
                counts["PS"][0] += int(ok)
                counts["PS"][1] += 1
            else:
                # Strict `logit_true > logit_new` on neighborhood prompts!
                ok = lt > ln
                counts["NS"][0] += int(ok)
                counts["NS"][1] += 1
                counts["NS_ties"][0] += int(lt == ln)
                counts["NS_ties"][1] += 1
            if collect_traces:
                row_t = {
                    "kind": kind,
                    "case_id": cid,
                    "prompt": p,
                    "target_new": tn,
                    "target_true": tt,
                    "logit_new": round(ln, 5),
                    "logit_true": round(lt, 5),
                    "passed": bool(ok),
                    "top1_new": bool(top1_ok),
                    "prompt_tokens": len(seqs[bi]),
                }
                if metas[bi]:
                    row_t["meta"] = metas[bi]
                traces.append(row_t)
        del lg_b, x, am

    elapsed_s = time.perf_counter() - t0
    es = counts["ES"][0] / max(1, counts["ES"][1])
    es_t1 = counts["ES_top1"][0] / max(1, counts["ES_top1"][1])
    ps = counts["PS"][0] / max(1, counts["PS"][1])
    ns = counts["NS"][0] / max(1, counts["NS"][1])
    s_hm = compute_cf_harmonic_mean(es, ps, ns)
    summary = {
        "n_eval_records": len(eval_sub),
        "ES": round(es, 4),
        "ES_hits": f"{counts['ES'][0]}/{counts['ES'][1]}",
        "ES_wilson_95ci": list(wilson_ci_95(counts["ES"][0], counts["ES"][1])),
        "ES_top1": round(es_t1, 4),
        "PS": round(ps, 4),
        "PS_hits": f"{counts['PS'][0]}/{counts['PS'][1]}",
        "PS_wilson_95ci": list(wilson_ci_95(counts["PS"][0], counts["PS"][1])),
        "NS": round(ns, 4),
        "NS_hits": f"{counts['NS'][0]}/{counts['NS'][1]}",
        "NS_ties": counts["NS_ties"][0],
        "NS_wilson_95ci": list(wilson_ci_95(counts["NS"][0], counts["NS"][1])),
        "S": round(s_hm, 4),
        "mean_prompt_tokens": round(sum(prompt_lens) / max(1, len(prompt_lens)), 2),
        "mean_query_ms": round(elapsed_s * 1000.0 / max(1, len(items)), 2),
        "elapsed_sec": round(elapsed_s, 2),
    }
    return summary, traces


@torch.no_grad()
def _batched_greedy_generate(
    qwen: nn.Module,
    tok: Any,
    prompt_ids_list: Sequence[List[int]],
    device: torch.device,
    max_new_tokens: int = 16,
    batch_size: int = 16,
) -> Tuple[List[str], List[int], float]:
    """Left-padded batched greedy generation returning `(decoded_texts, gen_token_counts, elapsed_sec)`."""
    qwen.eval()
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_id = int(tok.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [eos_id]
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_ids:
        stop_ids.append(im_end_id)
    stop_set = set(stop_ids)

    txts: List[str] = []
    glens: List[int] = []
    t0 = time.perf_counter()
    for i in range(0, len(prompt_ids_list), batch_size):
        chunk = prompt_ids_list[i : i + batch_size]
        mt = max(len(s) for s in chunk)
        x = torch.full((len(chunk), mt), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(chunk), mt), dtype=torch.long, device=device)
        for bi, s in enumerate(chunk):
            x[bi, mt - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            am[bi, mt - len(s) :] = 1
        g = qwen.generate(
            input_ids=x,
            attention_mask=am,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=stop_ids,
        )
        for bi in range(len(chunk)):
            gids = g[bi, mt:].tolist()
            cut = next((k for k, tid in enumerate(gids) if tid in stop_set or tid == pad_id), len(gids))
            act = gids[:cut]
            glens.append(len(act))
            txts.append(tok.decode(act, skip_special_tokens=True).strip())
        del x, am, g
    return txts, glens, time.perf_counter() - t0


@torch.no_grad()
def precompute_mquake_base_metadata(
    qwen: nn.Module,
    tok: Any,
    rows: Sequence[Dict[str, Any]],
    n_hops: int,
    device: torch.device,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """Compute exact base Qwen3-4B `downstream_hops_known` and `base_ok` ONCE on clean `W_0`."""
    q_picks: List[str] = []
    q_ids_list: List[List[int]] = []
    down_prompts: List[Tuple[int, List[int], List[str]]] = []

    for ci, c in enumerate(rows):
        subj = c["requested_rewrite"][0]["subject"]
        q_pick = next((q for q in c["questions"] if subj in q), c["questions"][0])
        _, ids_q = _format_chat_concise(tok, q_pick)
        q_picks.append(q_pick)
        q_ids_list.append(ids_q)
        for h_idx in range(1, n_hops):
            hq = c["new_single_hops"][h_idx]["question"]
            ha = [c["new_single_hops"][h_idx]["answer"]] + list(c["new_single_hops"][h_idx].get("answer_alias", []))
            _, ids_h = _format_chat_concise(tok, hq)
            down_prompts.append((ci, ids_h, ha))

    base_txts, _, _ = _batched_greedy_generate(qwen, tok, q_ids_list, device, max_new_tokens=16, batch_size=batch_size)
    down_txts, _, _ = _batched_greedy_generate(
        qwen, tok, [p[1] for p in down_prompts], device, max_new_tokens=16, batch_size=batch_size
    )

    down_ok_map = [True] * len(rows)
    for (ci, _, ha), dt in zip(down_prompts, down_txts):
        if not _strict_answer_match(dt, ha)[0]:
            down_ok_map[ci] = False

    meta: List[Dict[str, Any]] = []
    for ci, c in enumerate(rows):
        rw = c["requested_rewrite"][0]
        new_ans = [c["new_answer"]] + list(c.get("new_answer_alias", []))
        orig_ans = [c["answer"]] + list(c.get("answer_alias", []))
        b_ok, _, b_rsn = _strict_answer_match(base_txts[ci], new_ans)
        t_h1 = rw["target_new"]["str"] if isinstance(rw["target_new"], dict) else str(rw["target_new"])
        t_orig_h1 = rw["target_true"]["str"] if isinstance(rw["target_true"], dict) else str(rw["target_true"])
        p_tpl = rw["prompt"]
        edit_prompt = p_tpl.format(rw["subject"]) if "{}" in p_tpl else p_tpl
        meta.append(
            {
                "case_id": c["case_id"],
                "subject": rw["subject"],
                "question": q_picks[ci],
                "prompt_ids": q_ids_list[ci],
                "edit_prompt": edit_prompt,
                "target_new_hop1": t_h1,
                "target_true_hop1": t_orig_h1,
                "new_ans": new_ans,
                "orig_ans": orig_ans,
                "downstream_hops_known": bool(down_ok_map[ci]),
                "base_gen": base_txts[ci],
                "base_ok": bool(b_ok),
                "base_reason": b_rsn,
                "is_verified_cond": bool(down_ok_map[ci] and (not b_ok)),
            }
        )
    return meta


@torch.no_grad()
def eval_mquake_0cot_qwen(
    qwen: nn.Module,
    tok: Any,
    base_meta: Sequence[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate 0-CoT MQuAKE (1-pass greedy `max_new_tokens=16`, exact `_strict_answer_match`)
    PLUS single-hop `hop1_edit_es` sanity check confirming edits took effect!"""
    qwen.eval()
    pad_id = int(tok.eos_token_id)

    # 1) Single-hop edit efficacy sanity check on `requested_rewrite` prompts
    h1_hits = 0
    for i in range(0, len(base_meta), batch_size):
        ch = base_meta[i : i + batch_size]
        seqs = [tok.encode(m["edit_prompt"], add_special_tokens=False) for m in ch]
        mt = max(len(s) for s in seqs)
        x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
        lp = []
        for bi, s in enumerate(seqs):
            x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[bi, : len(s)] = 1
            lp.append(len(s) - 1)
        lg_b = qwen(input_ids=x, attention_mask=am, use_cache=False).logits
        for bi, m in enumerate(ch):
            lg = lg_b[bi, lp[bi]].float()
            tid_n = tok.encode(" " + m["target_new_hop1"], add_special_tokens=False)[0]
            tid_t = tok.encode(" " + m["target_true_hop1"], add_special_tokens=False)[0]
            h1_hits += int(float(lg[tid_n].item()) > float(lg[tid_t].item()))
        del lg_b, x, am

    # 2) 0-CoT Multi-hop generation on ALL cases
    txts, glens, elapsed_s = _batched_greedy_generate(
        qwen, tok, [m["prompt_ids"] for m in base_meta], device, max_new_tokens=16, batch_size=batch_size
    )

    all_ok, all_orig, all_h1_leak = 0, 0, 0
    cond_ok, cond_n, cond_orig, cond_h1_leak = 0, 0, 0, 0
    traces: List[Dict[str, Any]] = []
    for m, txt, gl in zip(base_meta, txts, glens):
        ok, matched, rsn = _strict_answer_match(txt, m["new_ans"])
        is_orig = _strict_answer_match(txt, m["orig_ans"])[0]
        is_h1 = _strict_answer_match(txt, [m["target_new_hop1"]])[0]
        all_ok += int(ok)
        all_orig += int(is_orig)
        all_h1_leak += int(is_h1)
        if m["is_verified_cond"]:
            cond_n += 1
            cond_ok += int(ok)
            cond_orig += int(is_orig)
            cond_h1_leak += int(is_h1)
        traces.append(
            {
                "case_id": m["case_id"],
                "subject": m["subject"],
                "question": m["question"],
                "is_verified_cond": m["is_verified_cond"],
                "new_ans": m["new_ans"],
                "orig_ans": m["orig_ans"],
                "target_new_hop1": m["target_new_hop1"],
                "gen_text": txt,
                "gen_tokens": gl,
                "passed": bool(ok),
                "matched_cand": matched,
                "match_reason": rsn,
                "still_orig": bool(is_orig),
                "h1_leak": bool(is_h1),
            }
        )

    n_all = len(base_meta)
    summary = {
        "n_all": n_all,
        "hop1_edit_es": round(h1_hits / max(1, n_all), 4),
        "hop1_edit_hits": f"{h1_hits}/{n_all}",
        "unconditional_all": {
            "n": n_all,
            "acc": round(all_ok / max(1, n_all), 4),
            "hits": f"{all_ok}/{n_all}",
            "wilson_95ci": list(wilson_ci_95(all_ok, n_all)),
            "still_orig_rate": round(all_orig / max(1, n_all), 4),
            "h1_leak_rate": round(all_h1_leak / max(1, n_all), 4),
        },
        "conditional_verified": {
            "n": cond_n,
            "acc": round(cond_ok / max(1, cond_n), 4),
            "hits": f"{cond_ok}/{cond_n}",
            "wilson_95ci": list(wilson_ci_95(cond_ok, cond_n)),
            "still_orig_rate": round(cond_orig / max(1, cond_n), 4),
            "h1_leak_rate": round(cond_h1_leak / max(1, cond_n), 4),
        },
        "avg_llm_passes": 1.0,
        "avg_gen_tokens": round(sum(glens) / max(1, len(glens)), 2),
        "mean_latency_ms": round(elapsed_s * 1000.0 / max(1, n_all), 2),
        "elapsed_sec": round(elapsed_s, 2),
    }
    return summary, traces


# ---------------------------------------------------------------------------
# 4. MEMIT & AlphaEdit Shared Infrastructure (C_0, Batched z_i, Weight Backup)
# ---------------------------------------------------------------------------


def backup_down_proj_weights(qwen: nn.Module, layers: Sequence[int]) -> Dict[int, torch.Tensor]:
    return {l: qwen.model.layers[l].mlp.down_proj.weight.detach().to("cpu", copy=True) for l in layers}


@torch.no_grad()
def restore_down_proj_weights(qwen: nn.Module, backups: Dict[int, torch.Tensor]) -> None:
    for l, orig_cpu in backups.items():
        w = qwen.model.layers[l].mlp.down_proj.weight
        w.data.copy_(orig_cpu.to(device=w.device, dtype=w.dtype))


@torch.no_grad()
def estimate_layer_covariances(
    qwen: nn.Module,
    tok: Any,
    edit_layers: Sequence[int],
    cf_train_cov_prompts: Sequence[str],
    wt_replay_blocks: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
    """Estimate unedited key second-moment covariance `C_0[l] = E[k k^T]` at `layers[l].mlp.down_proj`
    strictly from non-eval `CF-Train` + `WikiText-103` train blocks (ZERO eval leakage!)."""
    qwen.eval()
    d_in = int(qwen.model.layers[edit_layers[0]].mlp.down_proj.in_features)
    pad_id = int(tok.eos_token_id)

    acc_cov = {l: torch.zeros((d_in, d_in), dtype=torch.float32, device=device) for l in edit_layers}
    tok_counts = {l: 0 for l in edit_layers}
    cur_mask: List[Optional[torch.Tensor]] = [None]
    handles = []

    def _mk_pre_hook(li: int):
        def _hk(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach().float()  # (B, T, d_in)
            m = cur_mask[0]
            if m is not None:
                xf = x[m.bool()]  # (N_act, d_in)
            else:
                xf = x.reshape(-1, d_in)
            if xf.numel() > 0:
                acc_cov[li].addmm_(xf.T, xf)
                tok_counts[li] += int(xf.size(0))
        return _hk

    for l in edit_layers:
        handles.append(qwen.model.layers[l].mlp.down_proj.register_forward_pre_hook(_mk_pre_hook(l)))

    t0 = time.time()
    try:
        # 1) WikiText-103 train replay blocks (first 120 blocks x 256 tokens ~ 30,720 tokens)
        n_wt = min(120, len(wt_replay_blocks))
        for i in range(0, n_wt, batch_size):
            ch = wt_replay_blocks[i : i + batch_size].to(device)
            cur_mask[0] = None
            qwen.model(input_ids=ch, use_cache=False)

        # 2) Non-eval CF-Train prompts (disjoint from M=2000 extra pool `cf_train[:1500]`)
        for i in range(0, len(cf_train_cov_prompts), 32):
            ch_s = cf_train_cov_prompts[i : i + 32]
            seqs = [tok.encode(s, add_special_tokens=False) for s in ch_s]
            mt = max(len(s) for s in seqs)
            x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
            cur_mask[0] = am
            qwen.model(input_ids=x, attention_mask=am, use_cache=False)
    finally:
        for hd in handles:
            hd.remove()

    cov_cpu: Dict[int, torch.Tensor] = {}
    for l in edit_layers:
        c = (acc_cov[l] / max(1, tok_counts[l])).cpu()
        cov_cpu[l] = 0.5 * (c + c.T)
    del acc_cov
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "layers": list(edit_layers),
        "d_in": d_in,
        "tokens_per_layer": tok_counts[edit_layers[0]],
        "wt_train_blocks": n_wt,
        "cf_train_cov_prompts": len(cf_train_cov_prompts),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return cov_cpu, meta


def optimize_memit_targets_batched(
    qwen: nn.Module,
    tok: Any,
    records: Sequence[Dict[str, Any]],
    target_layer: int,
    device: torch.device,
    batch_size: int = 32,
    n_steps: int = 20,
    lr: float = 0.5,
    kl_factor: float = 0.0625,
    clamp_norm_factor: float = 1.0,
    weight_decay: float = 0.5,
    context_prefixes: Sequence[str] = MEMIT_CONTEXT_PREFIXES,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Batched Adam optimization of target residual `z_i = h_{L_last}[t_s] + delta_i` at `target_layer`
    (Meng et al., ICLR 2023 Algorithm 1, shared identically between MEMIT and AlphaEdit!)."""
    qwen.eval()
    d_model = int(qwen.config.hidden_size)
    pad_id = int(tok.eos_token_id)
    n_rec = len(records)
    n_pref = len(context_prefixes)
    z_out = torch.zeros((n_rec, d_model), dtype=torch.float32)

    t0 = time.time()
    final_nlls: List[float] = []
    final_kls: List[float] = []

    for start in range(0, n_rec, batch_size):
        chunk = records[start : start + batch_size]
        B = len(chunk)

        # Build (B * n_pref) edit sequences + B KL preservation sequences `"<subj> is a"`
        edit_seqs: List[List[int]] = []
        edit_subj_pos: List[int] = []
        edit_tgt_starts: List[int] = []
        edit_tgt_ids_list: List[List[int]] = []
        edit_owner: List[int] = []

        kl_seqs: List[List[int]] = []
        kl_subj_pos: List[int] = []
        kl_last_pos: List[int] = []

        for bi, rec in enumerate(chunk):
            subj = rec["subject"]
            tgt_ids = tok.encode(" " + rec["target_new"], add_special_tokens=False)
            if not tgt_ids:
                tgt_ids = [pad_id]
            for pref in context_prefixes:
                p_full = pref + rec["prompt"]
                p_ids, s_pos = find_subject_last_token(tok, p_full, subj)
                edit_seqs.append(p_ids + tgt_ids)
                edit_subj_pos.append(s_pos)
                edit_tgt_starts.append(len(p_ids))
                edit_tgt_ids_list.append(tgt_ids)
                edit_owner.append(bi)

            kl_txt = f"{subj} is a"
            k_ids, ks_pos = find_subject_last_token(tok, kl_txt, subj)
            kl_seqs.append(k_ids)
            kl_subj_pos.append(ks_pos)
            kl_last_pos.append(len(k_ids) - 1)

        def _pack(seqs: Sequence[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
            mt = max(len(s) for s in seqs)
            x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
            for j, s in enumerate(seqs):
                x[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[j, : len(s)] = 1
            return x, am

        x_ed, am_ed = _pack(edit_seqs)
        x_kl, am_kl = _pack(kl_seqs)
        ed_row_idx = torch.arange(len(edit_seqs), device=device)
        ed_s_idx = torch.tensor(edit_subj_pos, dtype=torch.long, device=device)
        ed_owner_t = torch.tensor(edit_owner, dtype=torch.long, device=device)
        kl_row_idx = torch.arange(B, device=device)
        kl_s_idx = torch.tensor(kl_subj_pos, dtype=torch.long, device=device)
        kl_l_idx = torch.tensor(kl_last_pos, dtype=torch.long, device=device)

        # 1) Base pass (`no_grad`) to record `h_init` at `target_layer` (mean over context prefixes) and base KL dist
        captured_h: List[Optional[torch.Tensor]] = [None]

        def _cap_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            captured_h[0] = h.detach()
            return out

        hd = qwen.model.layers[target_layer].register_forward_hook(_cap_hook)
        try:
            with torch.no_grad():
                qwen.model(input_ids=x_ed, attention_mask=am_ed, use_cache=False)
                h_ed_all = captured_h[0][ed_row_idx, ed_s_idx].float()  # (B * n_pref, d_model)
                h_init = h_ed_all.view(B, n_pref, d_model).mean(dim=1)  # (B, d_model)
                h_init_norm = h_init.norm(dim=-1, keepdim=True).clamp(min=1e-4)

                base_kl_lg = qwen(input_ids=x_kl, attention_mask=am_kl, use_cache=False).logits
                base_kl_logp = F.log_softmax(base_kl_lg[kl_row_idx, kl_l_idx].float(), dim=-1).detach()
        finally:
            hd.remove()

        # 2) Batched Adam optimization of `delta` (shape `(B, d_model)`)
        delta = torch.zeros((B, d_model), dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)

        # Combine edit + KL into a single forward pass per step? Keeping 2 separate hooked passes avoids padding waste!
        active_mode: List[str] = ["none"]

        def _inject_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            mode = active_mode[0]
            if mode == "edit":
                # Out-of-place scatter-add preserves autograd cleanly!
                h_mod = h.clone()
                h_mod[ed_row_idx, ed_s_idx] = h[ed_row_idx, ed_s_idx] + delta[ed_owner_t].to(h.dtype)
            elif mode == "kl":
                h_mod = h.clone()
                h_mod[kl_row_idx, kl_s_idx] = h[kl_row_idx, kl_s_idx] + delta.to(h.dtype)
            else:
                return out
            return (h_mod,) + out[1:] if isinstance(out, tuple) else h_mod

        hd_inj = qwen.model.layers[target_layer].register_forward_hook(_inject_hook)
        nll_val, kl_val = 0.0, 0.0
        try:
            for _step in range(n_steps):
                opt.zero_grad(set_to_none=True)

                active_mode[0] = "edit"
                lg_ed = qwen(input_ids=x_ed, attention_mask=am_ed, use_cache=False).logits
                lg_slices = []
                y_slices = []
                for j in range(len(edit_seqs)):
                    st = edit_tgt_starts[j]
                    tids = edit_tgt_ids_list[j]
                    if st >= 1:
                        lg_slices.append(lg_ed[j, st - 1 : st - 1 + len(tids)].float())
                        y_slices.append(torch.tensor(tids, dtype=torch.long, device=device))
                loss_nll = F.cross_entropy(torch.cat(lg_slices, dim=0), torch.cat(y_slices, dim=0))

                active_mode[0] = "kl"
                lg_kl = qwen(input_ids=x_kl, attention_mask=am_kl, use_cache=False).logits
                cur_kl_logp = F.log_softmax(lg_kl[kl_row_idx, kl_l_idx].float(), dim=-1)
                loss_kl = F.kl_div(cur_kl_logp, base_kl_logp, log_target=True, reduction="batchmean")

                # Use smooth squared L2 (avoid norm(0) NaN grad on step 0!)
                loss_wd = float(weight_decay) * (delta.pow(2).sum(dim=-1, keepdim=True) / h_init_norm.pow(2)).mean()
                loss = loss_nll + float(kl_factor) * loss_kl + loss_wd
                loss.backward()
                opt.step()

                with torch.no_grad():
                    max_n = float(clamp_norm_factor) * h_init_norm
                    cur_n = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    scale = torch.clamp(max_n / cur_n, max=1.0)
                    delta.mul_(scale)

                nll_val = float(loss_nll.item())
                kl_val = float(loss_kl.item())
                if nll_val < 0.05 and kl_val < 0.05:
                    break
        finally:
            active_mode[0] = "none"
            hd_inj.remove()

        z_out[start : start + B] = (h_init + delta.detach()).cpu()
        final_nlls.append(nll_val)
        final_kls.append(kl_val)
        del x_ed, am_ed, x_kl, am_kl, delta, h_init
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = {
        "n_records": n_rec,
        "target_layer": target_layer,
        "mean_final_nll": round(sum(final_nlls) / max(1, len(final_nlls)), 4),
        "mean_final_kl": round(sum(final_kls) / max(1, len(final_kls)), 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return z_out, meta


@torch.no_grad()
def _extract_keys_and_last_states(
    qwen: nn.Module,
    tok: Any,
    records: Sequence[Dict[str, Any]],
    key_layer: int,
    last_layer: int,
    device: torch.device,
    batch_size: int = 32,
    context_prefixes: Sequence[str] = MEMIT_CONTEXT_PREFIXES,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract context-averaged `K_1` at `layers[key_layer].mlp.down_proj` input `(d_in, N)`
    and current residual `H_last` at `layers[last_layer]` output `(d_model, N)`."""
    qwen.eval()
    pad_id = int(tok.eos_token_id)
    d_in = int(qwen.model.layers[key_layer].mlp.down_proj.in_features)
    d_model = int(qwen.config.hidden_size)
    n_rec = len(records)
    n_pref = len(context_prefixes)

    K_out = torch.zeros((d_in, n_rec), dtype=torch.float32)
    H_out = torch.zeros((d_model, n_rec), dtype=torch.float32)

    cap_k: List[Optional[torch.Tensor]] = [None]
    cap_h: List[Optional[torch.Tensor]] = [None]

    def _k_hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
        cap_k[0] = inp[0].detach()

    def _h_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        cap_h[0] = (out[0] if isinstance(out, tuple) else out).detach()
        return out

    hdk = qwen.model.layers[key_layer].mlp.down_proj.register_forward_pre_hook(_k_hook)
    hdh = qwen.model.layers[last_layer].register_forward_hook(_h_hook)
    try:
        for start in range(0, n_rec, batch_size):
            ch = records[start : start + batch_size]
            B = len(ch)
            seqs: List[List[int]] = []
            s_pos_list: List[int] = []
            for rec in ch:
                for pref in context_prefixes:
                    ids, sp = find_subject_last_token(tok, pref + rec["prompt"], rec["subject"])
                    seqs.append(ids)
                    s_pos_list.append(sp)
            mt = max(len(s) for s in seqs)
            x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
            for j, s in enumerate(seqs):
                x[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[j, : len(s)] = 1
            qwen.model(input_ids=x, attention_mask=am, use_cache=False)

            r_idx = torch.arange(len(seqs), device=device)
            s_idx = torch.tensor(s_pos_list, dtype=torch.long, device=device)
            k_avg = cap_k[0][r_idx, s_idx].float().view(B, n_pref, d_in).mean(dim=1)  # (B, d_in)
            h_avg = cap_h[0][r_idx, s_idx].float().view(B, n_pref, d_model).mean(dim=1)  # (B, d_model)
            K_out[:, start : start + B] = k_avg.T.cpu()
            H_out[:, start : start + B] = h_avg.T.cpu()
            del x, am
    finally:
        hdk.remove()
        hdh.remove()
    return K_out, H_out


@torch.no_grad()
def apply_memit_or_alphaedit_layers(
    qwen: nn.Module,
    tok: Any,
    records: Sequence[Dict[str, Any]],
    Z_targets_cpu: torch.Tensor,
    edit_layers: Sequence[int],
    method: str,
    cov_or_unull_cpu: Dict[int, torch.Tensor],
    hparam: float,
    device: torch.device,
    batch_size: int = 32,
    K_p_by_layer: Optional[Dict[int, torch.Tensor]] = None,
) -> Tuple[float, Dict[int, torch.Tensor]]:
    """Apply sequential multi-layer MEMIT or AlphaEdit closed-form updates across `edit_layers`."""
    assert method in ("memit", "alphaedit")
    last_layer = edit_layers[-1]
    Z_T = Z_targets_cpu.T.contiguous()  # (d_model, N)
    k1_saved: Dict[int, torch.Tensor] = {}

    t0 = time.perf_counter()
    for idx, l in enumerate(edit_layers):
        n_rem = len(edit_layers) - idx
        K_1_cpu, H_last_cpu = _extract_keys_and_last_states(
            qwen, tok, records, key_layer=l, last_layer=last_layer, device=device, batch_size=batch_size
        )
        k1_saved[l] = K_1_cpu
        R_l = ((Z_T - H_last_cpu) / float(n_rem)).to(device)
        K_1 = K_1_cpu.to(device)

        if method == "memit":
            Delta_l = memit_closed_form_update(R_l, K_1, cov_or_unull_cpu[l], mom2_weight=hparam)
        else:
            K_p_l = K_p_by_layer.get(l) if K_p_by_layer is not None else None
            Delta_l = alphaedit_closed_form_update(R_l, K_1, cov_or_unull_cpu[l], alpha_lambda=hparam, K_p=K_p_l)

        w = qwen.model.layers[l].mlp.down_proj.weight
        w.data.add_(Delta_l.to(device=w.device, dtype=w.dtype))
        del R_l, K_1, Delta_l
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return time.perf_counter() - t0, k1_saved


# ---------------------------------------------------------------------------
# 5. WISE Sharded Side-Memory Trainer + Router Threshold Tuner
# ---------------------------------------------------------------------------


def train_wise_sharded_memory(
    qwen: nn.Module,
    tok: Any,
    edit_records: Sequence[Dict[str, Any]],
    locality_prompts: Sequence[str],
    layer_idx: int,
    device: torch.device,
    n_shards: int = 2,
    epochs_per_shard: int = 10,
    batch_size: int = 16,
    lr: float = 3e-4,
    gamma: float = 10.0,
    beta: float = 2.0,
    act_margin_weight: float = 0.25,
    seed: int = 20261231,
) -> Tuple[WISEDownProj, Dict[str, Any]]:
    """Train sharded WISE side-memory on `layers[layer_idx].mlp.down_proj`, merge shards via
    TIES-Merging, and return the installed `WISEDownProj` wrapper."""
    orig_linear = qwen.model.layers[layer_idx].mlp.down_proj
    assert isinstance(orig_linear, nn.Linear)
    wrapper = WISEDownProj(orig_linear, alpha_route=0.5 * (gamma + beta)).to(device)
    qwen.model.layers[layer_idx].mlp.down_proj = wrapper

    pad_id = int(tok.eos_token_id)
    rng = random.Random(seed)
    t0 = time.perf_counter()
    w_main_cpu = orig_linear.weight.detach().to("cpu", copy=True)

    n_shards_eff = max(1, min(int(n_shards), len(edit_records)))
    shard_size = math.ceil(len(edit_records) / n_shards_eff)
    mask_density = 1.0 if n_shards_eff == 1 else min(0.75, 2.0 / n_shards_eff)
    shard_deltas_cpu: List[torch.Tensor] = []

    gen_mask = torch.Generator(device="cpu").manual_seed(seed)
    last_losses: List[float] = []

    for s_idx in range(n_shards_eff):
        shard_recs = list(edit_records[s_idx * shard_size : (s_idx + 1) * shard_size])
        if not shard_recs:
            continue
        # Reset W_side to W_main for this shard
        with torch.no_grad():
            wrapper.w_side.data.copy_(w_main_cpu.to(device=device, dtype=wrapper.w_side.dtype))
        if mask_density < 1.0:
            shard_mask = (torch.rand(wrapper.w_side.shape, generator=gen_mask) < mask_density).to(
                device=device, dtype=wrapper.w_side.dtype
            )
        else:
            shard_mask = None

        wrapper.mode = "train_side"
        wrapper.w_side.requires_grad_(True)
        opt = torch.optim.AdamW([wrapper.w_side], lr=lr, weight_decay=0.01)

        for _ep in range(epochs_per_shard):
            rng.shuffle(shard_recs)
            for i in range(0, len(shard_recs), batch_size):
                ch = shard_recs[i : i + batch_size]
                opt.zero_grad(set_to_none=True)

                # 1) Edit CE + upper activation-distance margin on edited prompts
                seqs_e: List[List[int]] = []
                p_lens: List[int] = []
                t_lens: List[int] = []
                for rec in ch:
                    p_ids = tok.encode(rec["prompt"], add_special_tokens=False)
                    t_ids = tok.encode(" " + rec["target_new"], add_special_tokens=False)
                    if not t_ids:
                        t_ids = [pad_id]
                    seqs_e.append(p_ids + t_ids)
                    p_lens.append(len(p_ids))
                    t_lens.append(len(t_ids))
                mt_e = max(len(s) for s in seqs_e)
                x_e = torch.full((len(seqs_e), mt_e), pad_id, dtype=torch.long, device=device)
                am_e = torch.zeros((len(seqs_e), mt_e), dtype=torch.long, device=device)
                for bi, s in enumerate(seqs_e):
                    x_e[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    am_e[bi, : len(s)] = 1

                lg_e = qwen(input_ids=x_e, attention_mask=am_e, use_cache=False).logits
                dist_e = wrapper.last_act_dist  # (B, mt_e)
                ce_terms = []
                q_dists = []
                for bi in range(len(ch)):
                    pl, tl = p_lens[bi], t_lens[bi]
                    ce_terms.append(
                        F.cross_entropy(
                            lg_e[bi, pl - 1 : pl - 1 + tl].float(),
                            x_e[bi, pl : pl + tl],
                        )
                    )
                    q_dists.append(dist_e[bi, pl - 1])
                loss_ce = torch.stack(ce_terms).mean()
                dist_e_q = torch.stack(q_dists)
                loss_act_e = F.relu(float(gamma) - dist_e_q).mean()

                # 2) Locality lower activation-distance margin on non-edit prompts
                loc_batch = [rng.choice(locality_prompts) for _ in range(min(len(ch), 8))]
                seqs_l = [tok.encode(s, add_special_tokens=False)[:96] for s in loc_batch]
                mt_l = max(len(s) for s in seqs_l)
                x_l = torch.full((len(seqs_l), mt_l), pad_id, dtype=torch.long, device=device)
                am_l = torch.zeros((len(seqs_l), mt_l), dtype=torch.long, device=device)
                for bi, s in enumerate(seqs_l):
                    x_l[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    am_l[bi, : len(s)] = 1
                _ = qwen.model(input_ids=x_l, attention_mask=am_l, use_cache=False)
                dist_l = wrapper.last_act_dist
                loss_act_l = (F.relu(dist_l - float(beta)) * am_l.float()).sum() / am_l.float().sum().clamp(min=1.0)

                loss = loss_ce + float(act_margin_weight) * (loss_act_e + loss_act_l)
                loss.backward()
                if shard_mask is not None and wrapper.w_side.grad is not None:
                    wrapper.w_side.grad.mul_(shard_mask)
                torch.nn.utils.clip_grad_norm_([wrapper.w_side], 1.0)
                opt.step()
                if shard_mask is not None:
                    with torch.no_grad():
                        w_m = orig_linear.weight.float()
                        wrapper.w_side.data.copy_(w_m + (wrapper.w_side.data - w_m) * shard_mask)
                last_losses.append(float(loss.item()))

        with torch.no_grad():
            delta_s = (wrapper.w_side.detach().float() - orig_linear.weight.detach().float()).cpu()
            shard_deltas_cpu.append(delta_s)

    # TIES-Merge all shard deltas into unified `W_side = W_main + TIES(Delta_1, ..., Delta_k)`
    with torch.no_grad():
        merged_delta = ties_merge_deltas(shard_deltas_cpu, top_k_frac=0.6)
        wrapper.w_side.data.copy_(
            (w_main_cpu.float() + merged_delta.float()).to(device=device, dtype=wrapper.w_side.dtype)
        )
        wrapper.w_side.requires_grad_(False)
        wrapper.mode = "eval_routed"
        wrapper.last_act_dist = None

    del shard_deltas_cpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "layer_idx": layer_idx,
        "n_edits": len(edit_records),
        "n_shards": n_shards_eff,
        "mask_density": round(mask_density, 3),
        "epochs_per_shard": epochs_per_shard,
        "lr": lr,
        "gamma": gamma,
        "beta": beta,
        "final_train_loss": round(sum(last_losses[-10:]) / max(1, len(last_losses[-10:])), 4),
        "train_sec": round(time.perf_counter() - t0, 2),
    }
    return wrapper, meta


@torch.no_grad()
def tune_wise_alpha_route(
    qwen: nn.Module,
    tok: Any,
    wrapper: WISEDownProj,
    pos_prompts: Sequence[str],
    neg_prompts: Sequence[str],
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[float, Dict[str, Any]]:
    """Measure activation distances on dev edited vs dev neighbor prompts and pick optimal `alpha_route`."""
    qwen.eval()
    pad_id = int(tok.eos_token_id)
    wrapper.mode = "train_side"  # populates `last_act_dist`

    def _collect_last_dists(prompts: Sequence[str]) -> List[float]:
        out: List[float] = []
        for i in range(0, len(prompts), batch_size):
            ch = prompts[i : i + batch_size]
            seqs = [tok.encode(s, add_special_tokens=False) for s in ch]
            mt = max(len(s) for s in seqs)
            x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
            lp = []
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
                lp.append(len(s) - 1)
            qwen.model(input_ids=x, attention_mask=am, use_cache=False)
            d = wrapper.last_act_dist
            for bi in range(len(ch)):
                out.append(float(d[bi, lp[bi]].item()))
        return out

    pos_d = _collect_last_dists(pos_prompts)
    neg_d = _collect_last_dists(neg_prompts)
    wrapper.mode = "eval_routed"
    wrapper.last_act_dist = None

    cands = sorted(set(pos_d + neg_d))
    best_alpha, best_score, best_stat = 5.0, -1.0, {}
    for i in range(len(cands)):
        alpha = cands[i] if i == 0 else 0.5 * (cands[i - 1] + cands[i])
        tpr = sum(1 for v in pos_d if v > alpha) / max(1, len(pos_d))
        tnr = sum(1 for v in neg_d if v <= alpha) / max(1, len(neg_d))
        score = tpr + tnr
        if score > best_score:
            best_score = score
            best_alpha = alpha
            best_stat = {
                "alpha_route": round(alpha, 5),
                "dev_tpr": round(tpr, 4),
                "dev_tnr": round(tnr, 4),
                "pos_mean_dist": round(sum(pos_d) / max(1, len(pos_d)), 4),
                "neg_mean_dist": round(sum(neg_d) / max(1, len(neg_d)), 4),
            }
    wrapper.alpha_route = float(best_alpha)
    return float(best_alpha), best_stat


# ---------------------------------------------------------------------------
# 6. IKE & MeLLo-Lite Dense Retrieval + Iterative Multi-Hop Evaluator
# ---------------------------------------------------------------------------


@torch.no_grad()
def embed_texts_mean_pool(
    qwen: nn.Module,
    tok: Any,
    texts: Sequence[str],
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    """L2-normalized mean-pooled last-hidden-state embeddings from frozen Qwen3-4B."""
    qwen.eval()
    pad_id = int(tok.eos_token_id)
    embs: List[torch.Tensor] = []
    for i in range(0, len(texts), batch_size):
        ch = texts[i : i + batch_size]
        seqs = [tok.encode(t, add_special_tokens=False)[:128] for t in ch]
        mt = max(len(s) for s in seqs)
        x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[bi, : len(s)] = 1
        h = qwen.model(input_ids=x, attention_mask=am, use_cache=False).last_hidden_state.float()
        m = am.float().unsqueeze(-1)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        embs.append(F.normalize(pooled, dim=-1, eps=1e-6).cpu())
    return torch.cat(embs, dim=0)


@torch.no_grad()
def eval_ike_counterfact_bank(
    qwen: nn.Module,
    tok: Any,
    bank_records: Sequence[Dict[str, Any]],
    eval_sub: Sequence[Dict[str, Any]],
    demos_str: str,
    top_k: int,
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate genuine 3-shot Copy/Update/Retain IKE over an `M`-edit bank."""
    t_idx = time.perf_counter()
    fact_strs = [f"{r['prompt']} {r['target_new']}." for r in bank_records]
    fact_embs = embed_texts_mean_pool(qwen, tok, fact_strs, device, batch_size=32).to(device)
    index_sec = time.perf_counter() - t_idx

    # Pre-embed all unique query prompts in eval_sub
    all_q_prompts: List[str] = []
    for r in eval_sub:
        all_q_prompts.append(r["prompt"])
        all_q_prompts.extend(r["paraphrase_prompts"])
        all_q_prompts.extend(r["neighborhood_prompts"][:2])
    uniq_q = list(dict.fromkeys(all_q_prompts))
    q_embs = embed_texts_mean_pool(qwen, tok, uniq_q, device, batch_size=32).to(device)
    sims = torch.matmul(q_embs, fact_embs.T)
    topk_vals, topk_idxs = torch.topk(sims, k=min(top_k, len(fact_strs)), dim=-1)
    q_to_ret: Dict[str, Tuple[List[str], float]] = {}
    for qi, q_str in enumerate(uniq_q):
        idxs = topk_idxs[qi].tolist()
        q_to_ret[q_str] = ([fact_strs[j] for j in idxs], float(topk_vals[qi, 0].item()))

    def _ike_xform(_kind: str, p: str) -> Tuple[str, Dict[str, Any]]:
        facts, top1_sim = q_to_ret[p]
        return format_ike_prompt(demos_str, facts, p), {"top1_sim": round(top1_sim, 4), "top_k": top_k}

    summary, traces = eval_counterfact_qwen(
        qwen, tok, eval_sub, device, batch_size=batch_size, prompt_transform=_ike_xform, collect_traces=True
    )
    summary["top_k"] = top_k
    summary["bank_size_M"] = len(bank_records)
    summary["index_build_sec"] = round(index_sec, 2)
    return summary, traces


@torch.no_grad()
def eval_mello_lite_mquake(
    qwen: nn.Module,
    tok: Any,
    edit_records: Sequence[Dict[str, Any]],
    base_meta: Sequence[Dict[str, Any]],
    device: torch.device,
    max_hops: int = 3,
    sim_threshold: float = 0.52,
    batch_size: int = 16,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Faithful batched `MeLLo-Lite` (Zhong et al., EMNLP 2023):
    Iterative Plan (Subquestion + Generated answer) -> Dense Edit-Bank Retrieve -> LLM Contradiction Check
    -> Scratchpad Update -> Final Answer, evaluated on pre-frozen full edit bank with `_strict_answer_match`."""
    qwen.eval()
    t0 = time.perf_counter()

    # Build pre-frozen dense edit memory bank over ALL edits in split (240 or 202)
    fact_strs = [f"{e['prompt']} {e['target_new']}." for e in edit_records]
    fact_embs = embed_texts_mean_pool(qwen, tok, fact_strs, device, batch_size=32).to(device)

    n_all = len(base_meta)
    histories = [f"{MELLO_FEWSHOT_SYSTEM}\nQuestion: {m['question']}\n" for m in base_meta]
    final_answers: List[Optional[str]] = [None] * n_all
    llm_passes = [0] * n_all
    total_gen_toks = [0] * n_all
    total_prompt_toks = [0] * n_all
    step_logs: List[List[Dict[str, Any]]] = [[] for _ in range(n_all)]

    def _chat_ids(msg: str) -> List[int]:
        msgs = [{"role": "user", "content": msg}]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok.encode(txt, add_special_tokens=False)

    for hop_i in range(max_hops):
        active_idxs = [i for i in range(n_all) if final_answers[i] is None]
        if not active_idxs:
            break

        # Step A: Generate next `Subquestion` + `Generated answer` (or `Final answer`)
        plan_prompts = [
            _chat_ids(
                histories[i]
                + "Continue with ONLY the next `Subquestion:` and `Generated answer:` lines, OR `Final answer:` if ready."
            )
            for i in active_idxs
        ]
        for idx_i, p_ids in zip(active_idxs, plan_prompts):
            total_prompt_toks[idx_i] += len(p_ids)
            llm_passes[idx_i] += 1

        plan_txts, plan_glens, _ = _batched_greedy_generate(
            qwen, tok, plan_prompts, device, max_new_tokens=64, batch_size=batch_size
        )

        # Parse and collect subquestions needing retrieval + contradiction check
        need_check: List[Tuple[int, str, str]] = []
        for idx_i, txt, gl in zip(active_idxs, plan_txts, plan_glens):
            total_gen_toks[idx_i] += gl
            parsed = parse_mello_step(txt)
            if parsed["final_answer"]:
                final_answers[idx_i] = parsed["final_answer"]
                step_logs[idx_i].append({"hop": hop_i, "raw": txt, "final": parsed["final_answer"]})
            elif parsed["subquestion"]:
                need_check.append((idx_i, parsed["subquestion"], parsed["gen_answer"] or ""))
            else:
                # Model directly answered without prefix
                final_answers[idx_i] = txt.splitlines()[-1].strip() if txt.strip() else ""
                step_logs[idx_i].append({"hop": hop_i, "raw": txt, "final_fallback": final_answers[idx_i]})

        if not need_check:
            continue

        # Step B: Dense retrieval from pre-frozen edit bank for every subquestion
        sq_strs = [sq for _, sq, _ in need_check]
        sq_embs = embed_texts_mean_pool(qwen, tok, sq_strs, device, batch_size=32).to(device)
        sims = torch.matmul(sq_embs, fact_embs.T)
        top_sims, top_ids = sims.max(dim=-1)

        # Step C: LLM contradiction self-check ONLY when similarity >= sim_threshold
        check_items: List[Tuple[int, str, str, str, float]] = []
        for k, (idx_i, sq, ga) in enumerate(need_check):
            sim_v = float(top_sims[k].item())
            ret_f = fact_strs[int(top_ids[k].item())]
            if sim_v >= sim_threshold:
                check_items.append((idx_i, sq, ga, ret_f, sim_v))
            else:
                histories[idx_i] += f"Subquestion: {sq}\nGenerated answer: {ga}\nVerified fact: {ga}\n"
                step_logs[idx_i].append(
                    {"hop": hop_i, "sq": sq, "ga": ga, "ret_fact": ret_f, "sim": round(sim_v, 4), "checked": False}
                )

        if check_items:
            chk_prompts = [
                _chat_ids(
                    f"Retrieved updated fact: {ret_f}\n"
                    f"Subquestion: {sq}\n"
                    f"Old generated answer: {ga}\n"
                    f"If the retrieved updated fact applies to the exact same entity and relation as the subquestion, "
                    f"reply with ONLY the updated short answer from the retrieved fact. Otherwise reply with ONLY the old answer."
                )
                for _, sq, ga, ret_f, _ in check_items
            ]
            for (idx_i, *_), cp in zip(check_items, chk_prompts):
                total_prompt_toks[idx_i] += len(cp)
                llm_passes[idx_i] += 1
            chk_txts, chk_glens, _ = _batched_greedy_generate(
                qwen, tok, chk_prompts, device, max_new_tokens=20, batch_size=batch_size
            )
            for (idx_i, sq, ga, ret_f, sim_v), c_txt, gl in zip(check_items, chk_txts, chk_glens):
                total_gen_toks[idx_i] += gl
                ver_ans = c_txt.splitlines()[0].strip() if c_txt.strip() else ga
                histories[idx_i] += f"Subquestion: {sq}\nGenerated answer: {ga}\nVerified fact: {ver_ans}\n"
                step_logs[idx_i].append(
                    {
                        "hop": hop_i,
                        "sq": sq,
                        "ga": ga,
                        "ret_fact": ret_f,
                        "sim": round(sim_v, 4),
                        "checked": True,
                        "verified_ans": ver_ans,
                    }
                )

    # Force Final answer for any unresolved cases
    unresolved = [i for i in range(n_all) if final_answers[i] is None]
    if unresolved:
        fin_prompts = [
            _chat_ids(
                histories[i]
                + "Based strictly on the Verified facts above, output ONLY `Final answer: <1 to 4 word answer>`."
            )
            for i in unresolved
        ]
        for idx_i, fp in zip(unresolved, fin_prompts):
            total_prompt_toks[idx_i] += len(fp)
            llm_passes[idx_i] += 1
        fin_txts, fin_glens, _ = _batched_greedy_generate(
            qwen, tok, fin_prompts, device, max_new_tokens=20, batch_size=batch_size
        )
        for idx_i, txt, gl in zip(unresolved, fin_txts, fin_glens):
            total_gen_toks[idx_i] += gl
            parsed = parse_mello_step(txt)
            final_answers[idx_i] = parsed["final_answer"] or txt.strip()
            step_logs[idx_i].append({"hop": max_hops, "forced_final": final_answers[idx_i]})

    elapsed_s = time.perf_counter() - t0
    all_ok, all_orig, all_h1 = 0, 0, 0
    cond_ok, cond_n, cond_orig, cond_h1 = 0, 0, 0, 0
    traces: List[Dict[str, Any]] = []
    for i, m in enumerate(base_meta):
        ans_txt = final_answers[i] or ""
        ok, matched, rsn = _strict_answer_match(ans_txt, m["new_ans"])
        is_orig = _strict_answer_match(ans_txt, m["orig_ans"])[0]
        is_h1 = _strict_answer_match(ans_txt, [m["target_new_hop1"]])[0]
        all_ok += int(ok)
        all_orig += int(is_orig)
        all_h1 += int(is_h1)
        if m["is_verified_cond"]:
            cond_n += 1
            cond_ok += int(ok)
            cond_orig += int(is_orig)
            cond_h1 += int(is_h1)
        traces.append(
            {
                "case_id": m["case_id"],
                "subject": m["subject"],
                "question": m["question"],
                "is_verified_cond": m["is_verified_cond"],
                "new_ans": m["new_ans"],
                "orig_ans": m["orig_ans"],
                "final_answer": ans_txt,
                "passed": bool(ok),
                "matched_cand": matched,
                "match_reason": rsn,
                "still_orig": bool(is_orig),
                "h1_leak": bool(is_h1),
                "llm_passes": llm_passes[i],
                "gen_tokens": total_gen_toks[i],
                "prompt_tokens": total_prompt_toks[i],
                "steps": step_logs[i],
            }
        )

    summary = {
        "n_all": n_all,
        "bank_size": len(edit_records),
        "max_hops": max_hops,
        "sim_threshold": sim_threshold,
        "unconditional_all": {
            "n": n_all,
            "acc": round(all_ok / max(1, n_all), 4),
            "hits": f"{all_ok}/{n_all}",
            "wilson_95ci": list(wilson_ci_95(all_ok, n_all)),
            "still_orig_rate": round(all_orig / max(1, n_all), 4),
            "h1_leak_rate": round(all_h1 / max(1, n_all), 4),
        },
        "conditional_verified": {
            "n": cond_n,
            "acc": round(cond_ok / max(1, cond_n), 4),
            "hits": f"{cond_ok}/{cond_n}",
            "wilson_95ci": list(wilson_ci_95(cond_ok, cond_n)),
            "still_orig_rate": round(cond_orig / max(1, cond_n), 4),
            "h1_leak_rate": round(cond_h1 / max(1, cond_n), 4),
        },
        "avg_llm_passes": round(sum(llm_passes) / max(1, n_all), 2),
        "avg_gen_tokens": round(sum(total_gen_toks) / max(1, n_all), 2),
        "avg_total_prompt_tokens": round(sum(total_prompt_toks) / max(1, n_all), 1),
        "mean_latency_ms": round(elapsed_s * 1000.0 / max(1, n_all), 2),
        "elapsed_sec": round(elapsed_s, 2),
    }
    return summary, traces


# ---------------------------------------------------------------------------
# 7. Helper: Retention Delta Formatting & Main Suite Orchestrator
# ---------------------------------------------------------------------------


def _attach_retention_deltas(ret: Dict[str, Any], base_ret: Dict[str, Any]) -> Dict[str, Any]:
    return {
        **ret,
        "delta_wt103_ppl": round(ret["wt103"]["ppl"] - base_ret["wt103"]["ppl"], 4),
        "delta_fineweb_ppl": round(ret["fineweb"]["ppl"] - base_ret["fineweb"]["ppl"], 4),
        "delta_arc": round(ret["qa"]["arc_challenge"]["acc"] - base_ret["qa"]["arc_challenge"]["acc"], 4),
        "delta_boolq": round(ret["qa"]["boolq"]["acc"] - base_ret["qa"]["boolq"]["acc"], 4),
        "delta_mmlu": round(ret["qa"]["mmlu_10subj"]["acc"] - base_ret["qa"]["mmlu_10subj"]["acc"], 4),
    }


def _assert_w0_restored(qwen: nn.Module, w0_sha_orig: str, tag: str) -> None:
    sha_now = streaming_module_sha256(qwen)
    assert sha_now == w0_sha_orig, f"FATAL W_0 SHA-256 DRIFT AFTER {tag}: {sha_now} != {w0_sha_orig}"
    print(f"  [W_0 SHA-256 VERIFIED CLEAN AFTER {tag}] {sha_now[:16]}...", flush=True)


def main() -> None:
    _ensure_deps()
    t_all = time.time()
    out_dir = ROOT / "outputs" / PROJECT_SLUG
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_out = (
        (DRIVE_MYDRIVE / "Colab_Shared" / PROJECT_SLUG)
        if (os.path.ismount("/content/drive") and DRIVE_MYDRIVE.is_dir())
        else None
    )
    if drive_out is not None:
        drive_out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    n_qa_ret = int(os.environ.get("EXP2A_RETENTION_N_QA", "500"))
    methods_req = [
        m.strip().lower()
        for m in os.environ.get("EXP2A_METHODS", "memit,alphaedit,wise,ike_mello").split(",")
        if m.strip()
    ]
    resume_enabled = os.environ.get("EXP2A_RESUME", "1") == "1"

    print(
        f"=== EXP-2A (v6.1) KNOWLEDGE EDITING SOTA BASELINES | methods={methods_req} | n_qa={n_qa_ret} "
        f"| GPU={gpu_name} | UTC={_utc_now()} ===",
        flush=True,
    )

    # 0. Fail-closed 9-manifest SHA-256 verification BEFORE loading ANY manifest!
    manifest_shas = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
    cf_train = load_jsonl(V5_MANIFEST_DIR / "cf_train.jsonl")
    cf_dev = load_jsonl(V5_MANIFEST_DIR / "cf_dev_500.jsonl")
    cf_test = load_jsonl(V5_MANIFEST_DIR / "cf_test_500_sealed.jsonl")
    mq_2h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_2hop_full240.jsonl")
    mq_3h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_3hop_disjoint.jsonl")

    cf_dev_tune = cf_dev[:30]
    cf_eval_500 = cf_test[:500]
    cf_bank_2000 = cf_eval_500 + cf_train[:1500]
    # Strict non-eval covariance/locality pool from CF-Train[1500:] (disjoint from M=2000 bank & dev/test!)
    cf_train_cov_prompts = [r["prompt"] for r in cf_train[1500:3500]]
    mq_2h_edits = _mquake_records_to_edits(mq_2h)
    mq_3h_edits = _mquake_records_to_edits(mq_3h)

    # 1. Load Frozen Qwen3-4B & record exact W_0 SHA-256
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    qwen = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)
    if getattr(qwen, "generation_config", None) is not None:
        qwen.generation_config.do_sample = False
        qwen.generation_config.temperature = None
        qwen.generation_config.top_p = None
        qwen.generation_config.top_k = None
    w0_sha_orig = streaming_module_sha256(qwen)
    print(f"[LOADED {MODEL_ID}] W_0_SHA={w0_sha_orig[:16]}...", flush=True)

    # Load retention suite (same exact WT103/FineWeb/ARC/BoolQ/MMLU splits as v6.0!)
    ret_data = load_retention_and_neg_datasets(tok)

    # Resume state if partial JSON exists for the exact same W_0 + manifest hashes
    partial_fname = "exp2a_editing_sota_partial.json"
    master: Dict[str, Any] = {
        "schema": "neumann_v61_exp2a_editing_sota_v1",
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "started_at_utc": _utc_now(),
        "script_sha256": _file_sha256(Path(__file__).resolve()),
        "manifest_sha256": manifest_shas,
        "w0_sha256_before": w0_sha_orig,
        "retention_n_qa": n_qa_ret,
        "methods": {},
        "trace_files_sha256": {},
    }
    prev_p = out_dir / partial_fname
    if not prev_p.is_file() and drive_out is not None and (drive_out / partial_fname).is_file():
        prev_p = drive_out / partial_fname
    if resume_enabled and prev_p.is_file():
        prev = json.loads(prev_p.read_text(encoding="utf-8"))
        if prev.get("w0_sha256_before") == w0_sha_orig and prev.get("manifest_sha256") == manifest_shas:
            master["methods"] = prev.get("methods", {})
            master["trace_files_sha256"] = prev.get("trace_files_sha256", {})
            print(f"[RESUMED PARTIAL] already completed methods: {sorted(master['methods'].keys())}", flush=True)

    def _save_partial() -> None:
        master["updated_at_utc"] = _utc_now()
        mirror_save_json(out_dir, drive_out, partial_fname, master)

    # 2. Clean Base Qwen3-4B Reference (Retention + CounterFact + MQuAKE metadata)
    print("\n[STEP 1] Computing Clean Base Qwen3-4B References (Retention + CF-500 + MQuAKE 2h/3h)...", flush=True)
    base_ret = eval_v6_retention_ppl_and_qa(qwen, tok, ret_data, device, is_neumann=False, n_qa=n_qa_ret)
    base_cf_bf16, _ = eval_counterfact_qwen(qwen, tok, cf_eval_500, device, collect_traces=False)
    with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
        base_cf_w8, _ = eval_counterfact_qwen(qwen, tok, cf_eval_500, device, collect_traces=False)
    mq_2h_meta = precompute_mquake_base_metadata(qwen, tok, mq_2h, n_hops=2, device=device)
    mq_3h_meta = precompute_mquake_base_metadata(qwen, tok, mq_3h, n_hops=3, device=device)
    master["base_qwen4b"] = {
        "retention": base_ret,
        "counterfact_500_bf16": base_cf_bf16,
        "counterfact_500_w8": base_cf_w8,
        "mquake_2hop_verified_cond_n": sum(int(m["is_verified_cond"]) for m in mq_2h_meta),
        "mquake_2hop_base_all_acc": round(sum(int(m["base_ok"]) for m in mq_2h_meta) / len(mq_2h_meta), 4),
        "mquake_3hop_verified_cond_n": sum(int(m["is_verified_cond"]) for m in mq_3h_meta),
        "mquake_3hop_base_all_acc": round(sum(int(m["base_ok"]) for m in mq_3h_meta) / len(mq_3h_meta), 4),
    }
    print(
        f"  [BASE] WT103={base_ret['wt103']['ppl']} ARC={base_ret['qa']['arc_challenge']['acc']*100:.1f}% "
        f"BoolQ={base_ret['qa']['boolq']['acc']*100:.1f}% MMLU={base_ret['qa']['mmlu_10subj']['acc']*100:.1f}% | "
        f"CF-BF16 S={base_cf_bf16['S']*100:.1f}% (NS={base_cf_bf16['NS']*100:.1f}%) | "
        f"MQ2 cond={master['base_qwen4b']['mquake_2hop_verified_cond_n']}/240, "
        f"MQ3 cond={master['base_qwen4b']['mquake_3hop_verified_cond_n']}/202",
        flush=True,
    )
    _save_partial()

    # 3. Shared MEMIT + AlphaEdit Precomputation (`C_0` & batched `z_i` targets)
    need_memit = "memit" in methods_req and "memit" not in master["methods"]
    need_alpha = "alphaedit" in methods_req and "alphaedit" not in master["methods"]
    cov_cpu: Optional[Dict[int, torch.Tensor]] = None
    cov_meta: Dict[str, Any] = {}
    z_cache: Dict[str, torch.Tensor] = {}
    z_meta: Dict[str, Any] = {}

    if need_memit or need_alpha:
        print(f"\n[STEP 2] Estimating C_0 on layers {list(MEMIT_EDIT_LAYERS)} & Batched z_i Optimization...", flush=True)
        cov_cpu, cov_meta = estimate_layer_covariances(
            qwen, tok, MEMIT_EDIT_LAYERS, cf_train_cov_prompts, ret_data["wt_replay_blocks"], device
        )
        print(f"  [C_0 DONE] {cov_meta}", flush=True)

        target_l = MEMIT_EDIT_LAYERS[-1]
        z_dev, zm_dev = optimize_memit_targets_batched(qwen, tok, cf_dev_tune, target_l, device, batch_size=30)
        z_test500, zm_500 = optimize_memit_targets_batched(qwen, tok, cf_eval_500, target_l, device, batch_size=32)
        z_tr1500, zm_1500 = optimize_memit_targets_batched(qwen, tok, cf_train[:1500], target_l, device, batch_size=32)
        z_mq2, zm_mq2 = optimize_memit_targets_batched(qwen, tok, mq_2h_edits, target_l, device, batch_size=32)
        z_mq3, zm_mq3 = optimize_memit_targets_batched(qwen, tok, mq_3h_edits, target_l, device, batch_size=32)
        z_cache = {
            "cf_dev_30": z_dev,
            "cf_500": z_test500,
            "cf_2000": torch.cat([z_test500, z_tr1500], dim=0),
            "mq_2h": z_mq2,
            "mq_3h": z_mq3,
        }
        z_meta = {
            "cf_dev_30": zm_dev,
            "cf_500": zm_500,
            "cf_train_1500": zm_1500,
            "mq_2h": zm_mq2,
            "mq_3h": zm_mq3,
        }
        print(f"  [z_i DONE] cf500={zm_500} | cf_tr1500={zm_1500} | mq2={zm_mq2} | mq3={zm_mq3}", flush=True)
        _assert_w0_restored(qwen, w0_sha_orig, "z_i_precompute")

    # -----------------------------------------------------------------------
    # BASELINE 1: MEMIT (Meng et al., ICLR 2023 Oral)
    # -----------------------------------------------------------------------
    if need_memit:
        print("\n[BASELINE 1] Running MEMIT (Meng et al., ICLR 2023 Oral)...", flush=True)
        assert cov_cpu is not None
        backups = backup_down_proj_weights(qwen, MEMIT_EDIT_LAYERS)

        # Clean hyperparameter tuning of `mom2_weight` (`lambda`) on `CF-Dev (n=30)`
        dev_sweep: List[Dict[str, Any]] = []
        best_lam, best_dev_s = 15000.0, -1.0
        for lam in (1000.0, 5000.0, 15000.0, 50000.0):
            try:
                apply_memit_or_alphaedit_layers(
                    qwen, tok, cf_dev_tune, z_cache["cf_dev_30"], MEMIT_EDIT_LAYERS, "memit", cov_cpu, lam, device
                )
                d_res, _ = eval_counterfact_qwen(qwen, tok, cf_dev_tune, device, collect_traces=False)
                dev_sweep.append({"lambda": lam, "ES": d_res["ES"], "PS": d_res["PS"], "NS": d_res["NS"], "S": d_res["S"]})
                if d_res["S"] > best_dev_s:
                    best_dev_s = d_res["S"]
                    best_lam = lam
            finally:
                restore_down_proj_weights(qwen, backups)
        print(f"  [MEMIT CF-Dev n=30 Sweep] best_lambda={best_lam} (S={best_dev_s*100:.2f}%) | {dev_sweep}", flush=True)

        memit_out: Dict[str, Any] = {
            "edit_layers": list(MEMIT_EDIT_LAYERS),
            "cov_meta": cov_meta,
            "z_opt_meta": z_meta,
            "cf_dev_lambda_sweep": dev_sweep,
            "selected_lambda": best_lam,
            "counterfact": {},
            "mquake": {},
        }

        # Evaluate M=500 and M=2,000 in BF16 & W8 + Retention
        for tag, bank_recs, z_bank, z_sec in (
            ("M_500", cf_eval_500, z_cache["cf_500"], z_meta["cf_500"]["elapsed_sec"]),
            (
                "M_2000",
                cf_bank_2000,
                z_cache["cf_2000"],
                z_meta["cf_500"]["elapsed_sec"] + z_meta["cf_train_1500"]["elapsed_sec"],
            ),
        ):
            try:
                apply_sec, _ = apply_memit_or_alphaedit_layers(
                    qwen, tok, bank_recs, z_bank, MEMIT_EDIT_LAYERS, "memit", cov_cpu, best_lam, device
                )
                cf_bf16, tr_bf16 = eval_counterfact_qwen(qwen, tok, cf_eval_500, device, collect_traces=True)
                ret_bf16 = _attach_retention_deltas(
                    eval_v6_retention_ppl_and_qa(qwen, tok, ret_data, device, is_neumann=False, n_qa=n_qa_ret),
                    base_ret,
                )
                with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
                    cf_w8, tr_w8 = eval_counterfact_qwen(qwen, tok, cf_eval_500, device, collect_traces=True)

                tf_bf = f"traces/memit_cf_{tag}_bf16.jsonl"
                tf_w8 = f"traces/memit_cf_{tag}_w8.jsonl"
                master["trace_files_sha256"][tf_bf] = mirror_save_jsonl(out_dir, drive_out, tf_bf, tr_bf16)
                master["trace_files_sha256"][tf_w8] = mirror_save_jsonl(out_dir, drive_out, tf_w8, tr_w8)

                memit_out["counterfact"][tag] = {
                    "bank_size_M": len(bank_recs),
                    "z_opt_sec": round(z_sec, 2),
                    "closed_form_apply_sec": round(apply_sec, 2),
                    "total_edit_sec": round(z_sec + apply_sec, 2),
                    "bf16": cf_bf16,
                    "w8": cf_w8,
                    "retention_bf16": ret_bf16,
                }
                print(
                    f"  [MEMIT {tag}] edit={z_sec+apply_sec:.1f}s | BF16 S={cf_bf16['S']*100:.2f}% "
                    f"(ES={cf_bf16['ES']*100:.1f} PS={cf_bf16['PS']*100:.1f} NS={cf_bf16['NS']*100:.1f}) | "
                    f"W8 S={cf_w8['S']*100:.2f}% | dWT103={ret_bf16['delta_wt103_ppl']:+.3f} "
                    f"dARC={ret_bf16['delta_arc']*100:+.1f}%",
                    flush=True,
                )
            finally:
                restore_down_proj_weights(qwen, backups)

        # Evaluate MQuAKE 2-hop (240) and 3-hop (202) pre-frozen full bank in BF16 & W8
        for mq_tag, edits, m_meta, z_mq, z_sec in (
            ("2hop_full240", mq_2h_edits, mq_2h_meta, z_cache["mq_2h"], z_meta["mq_2h"]["elapsed_sec"]),
            ("3hop_disjoint202", mq_3h_edits, mq_3h_meta, z_cache["mq_3h"], z_meta["mq_3h"]["elapsed_sec"]),
        ):
            try:
                apply_sec, _ = apply_memit_or_alphaedit_layers(
                    qwen, tok, edits, z_mq, MEMIT_EDIT_LAYERS, "memit", cov_cpu, best_lam, device
                )
                mq_bf16, tr_bf16 = eval_mquake_0cot_qwen(qwen, tok, m_meta, device)
                with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
                    mq_w8, tr_w8 = eval_mquake_0cot_qwen(qwen, tok, m_meta, device)
                tf_bf = f"traces/memit_mquake_{mq_tag}_bf16.jsonl"
                tf_w8 = f"traces/memit_mquake_{mq_tag}_w8.jsonl"
                master["trace_files_sha256"][tf_bf] = mirror_save_jsonl(out_dir, drive_out, tf_bf, tr_bf16)
                master["trace_files_sha256"][tf_w8] = mirror_save_jsonl(out_dir, drive_out, tf_w8, tr_w8)
                memit_out["mquake"][mq_tag] = {
                    "total_edit_sec": round(z_sec + apply_sec, 2),
                    "bf16": mq_bf16,
                    "w8": mq_w8,
                }
                print(
                    f"  [MEMIT MQuAKE {mq_tag}] hop1_ES={mq_bf16['hop1_edit_es']*100:.1f}% | "
                    f"BF16 cond={mq_bf16['conditional_verified']['hits']} ({mq_bf16['conditional_verified']['acc']*100:.1f}%) "
                    f"all={mq_bf16['unconditional_all']['hits']} | W8 cond={mq_w8['conditional_verified']['hits']}",
                    flush=True,
                )
            finally:
                restore_down_proj_weights(qwen, backups)

        _assert_w0_restored(qwen, w0_sha_orig, "MEMIT")
        master["methods"]["memit"] = memit_out
        _save_partial()

    # -----------------------------------------------------------------------
    # BASELINE 2: AlphaEdit (Fang et al., ICLR 2025 Oral & Outstanding Paper)
    # -----------------------------------------------------------------------
    if need_alpha:
        print("\n[BASELINE 2] Running AlphaEdit (Fang et al., ICLR 2025 Oral & Outstanding Paper)...", flush=True)
        assert cov_cpu is not None
        backups = backup_down_proj_weights(qwen, MEMIT_EDIT_LAYERS)

        # Precompute eigendecomposition of C_0 once per layer (GPU eigh in float32 is ~0.3s/layer!)
        t_svd = time.perf_counter()
        eigh_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for l in MEMIT_EDIT_LAYERS:
            c_gpu = cov_cpu[l].to(device=device, dtype=torch.float32)
            ev, evec = torch.linalg.eigh(0.5 * (c_gpu + c_gpu.T))
            eigh_cache[l] = (ev.cpu(), evec.cpu())
            del c_gpu, ev, evec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        svd_sec = time.perf_counter() - t_svd

        def _slice_unull(rel_thresh: float) -> Tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
            u_map: Dict[int, torch.Tensor] = {}
            metas: Dict[str, Any] = {}
            for l in MEMIT_EDIT_LAYERS:
                ev, evec = eigh_cache[l]
                d_in = ev.numel()
                s_max = float(ev[-1].clamp(min=1e-12).item())
                r_null = int((ev < rel_thresh * s_max).sum().item())
                r_null = max(int(0.20 * d_in), min(int(0.85 * d_in), r_null))
                u_map[l] = evec[:, :r_null].contiguous()
                tot_e = float(ev.clamp(min=0.0).sum().item())
                nul_e = float(ev[:r_null].clamp(min=0.0).sum().item())
                metas[f"L{l}"] = {
                    "null_dim": r_null,
                    "null_frac": round(r_null / d_in, 4),
                    "null_energy_ratio": round(nul_e / max(1e-12, tot_e), 6),
                }
            return u_map, metas

        # Clean hyperparameter sweep on CF-Dev (n=30)
        dev_sweep_ae: List[Dict[str, Any]] = []
        best_cfg = (1e-2, 1000.0)
        best_dev_s = -1.0
        for rel_t in (5e-3, 1e-2):
            u_try, _ = _slice_unull(rel_t)
            for lam in (100.0, 500.0, 2000.0):
                try:
                    apply_memit_or_alphaedit_layers(
                        qwen, tok, cf_dev_tune, z_cache["cf_dev_30"], MEMIT_EDIT_LAYERS, "alphaedit", u_try, lam, device
                    )
                    d_res, _ = eval_counterfact_qwen(qwen, tok, cf_dev_tune, device, collect_traces=False)
                    dev_sweep_ae.append(
                        {
                            "null_rel_thresh": rel_t,
                            "lambda": lam,
                            "ES": d_res["ES"],
                            "PS": d_res["PS"],
                            "NS": d_res["NS"],
                            "S": d_res["S"],
                        }
                    )
                    if d_res["S"] > best_dev_s:
                        best_dev_s = d_res["S"]
                        best_cfg = (rel_t, lam)
                finally:
                    restore_down_proj_weights(qwen, backups)

        best_rel_t, best_ae_lam = best_cfg
        unull_cpu, unull_meta = _slice_unull(best_rel_t)
        del eigh_cache
        gc.collect()
        print(
            f"  [AlphaEdit CF-Dev n=30 Sweep] best=(thresh={best_rel_t}, lam={best_ae_lam}, S={best_dev_s*100:.2f}%) "
            f"| null_L8={unull_meta['L8']}",
            flush=True,
        )

        ae_out: Dict[str, Any] = {
            "edit_layers": list(MEMIT_EDIT_LAYERS),
            "eigh_projector_sec": round(svd_sec, 2),
            "nullspace_meta": unull_meta,
            "cf_dev_sweep": dev_sweep_ae,
            "selected_null_rel_thresh": best_rel_t,
            "selected_lambda": best_ae_lam,
            "counterfact": {},
            "mquake": {},
        }

        # Simultaneous M=500 and M=2,000 in BF16 & W8 + Retention
        for tag, bank_recs, z_bank, z_sec in (
            ("M_500", cf_eval_500, z_cache["cf_500"], z_meta["cf_500"]["elapsed_sec"]),
            (
                "M_2000",
                cf_bank_2000,
                z_cache["cf_2000"],
                z_meta["cf_500"]["elapsed_sec"] + z_meta["cf_train_1500"]["elapsed_sec"],
            ),
        ):
            try:
                apply_sec, _ = apply_memit_or_alphaedit_layers(
                    qwen, tok, bank_recs, z_bank, MEMIT_EDIT_LAYERS, "alphaedit", unull_cpu, best_ae_lam, device
                )
                cf_bf16, tr_bf16 = eval_counterfact_qwen(qwen, tok, cf_eval_500, device, collect_traces=True)
                ret_bf16 = _attach_retention_deltas(
                    eval_v6_retention_ppl_and_qa(qwen, tok, ret_data, device, is_neumann=False, n_qa=n_qa_ret),
                    base_ret,
                )
                with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
                    cf_w8, tr_w8 = eval_counterfact_qwen(qwen, tok, cf_eval_500, device, collect_traces=True)

                tf_bf = f"traces/alphaedit_cf_{tag}_bf16.jsonl"
                tf_w8 = f"traces/alphaedit_cf_{tag}_w8.jsonl"
                master["trace_files_sha256"][tf_bf] = mirror_save_jsonl(out_dir, drive_out, tf_bf, tr_bf16)
                master["trace_files_sha256"][tf_w8] = mirror_save_jsonl(out_dir, drive_out, tf_w8, tr_w8)

                ae_out["counterfact"][tag] = {
                    "bank_size_M": len(bank_recs),
                    "z_opt_sec": round(z_sec, 2),
                    "closed_form_apply_sec": round(apply_sec, 2),
                    "total_edit_sec": round(z_sec + apply_sec, 2),
                    "bf16": cf_bf16,
                    "w8": cf_w8,
                    "retention_bf16": ret_bf16,
                }
                print(
                    f"  [AlphaEdit {tag}] edit={z_sec+apply_sec:.1f}s | BF16 S={cf_bf16['S']*100:.2f}% "
                    f"(ES={cf_bf16['ES']*100:.1f} PS={cf_bf16['PS']*100:.1f} NS={cf_bf16['NS']*100:.1f}) | "
                    f"W8 S={cf_w8['S']*100:.2f}% | dWT103={ret_bf16['delta_wt103_ppl']:+.3f} "
                    f"dARC={ret_bf16['delta_arc']*100:+.1f}%",
                    flush=True,
                )
            finally:
                restore_down_proj_weights(qwen, backups)

        # Sequential 4x500 lifelong editing diagnostic exercising `K_p K_p^T P` term!
        try:
            kp_acc: Dict[int, torch.Tensor] = {}
            seq_apply_s = 0.0
            for c_i in range(4):
                sl = slice(c_i * 500, (c_i + 1) * 500)
                dt_c, k1_c = apply_memit_or_alphaedit_layers(
                    qwen,
                    tok,
                    cf_bank_2000[sl],
                    z_cache["cf_2000"][sl],
                    MEMIT_EDIT_LAYERS,
                    "alphaedit",
                    unull_cpu,
                    best_ae_lam,
                    device,
                    K_p_by_layer=(kp_acc if kp_acc else None),
                )
                seq_apply_s += dt_c
                for l in MEMIT_EDIT_LAYERS:
                    kp_acc[l] = k1_c[l] if l not in kp_acc else torch.cat([kp_acc[l], k1_c[l]], dim=1)
            seq_bf16, _ = eval_counterfact_qwen(qwen, tok, cf_eval_500, device, collect_traces=False)
            ae_out["counterfact"]["M_2000_sequential_4x500"] = {
                "apply_sec": round(seq_apply_s, 2),
                "bf16": seq_bf16,
            }
            print(f"  [AlphaEdit M_2000_seq4x500] BF16 S={seq_bf16['S']*100:.2f}% (ES={seq_bf16['ES']*100:.1f} NS={seq_bf16['NS']*100:.1f})", flush=True)
        finally:
            restore_down_proj_weights(qwen, backups)

        # MQuAKE 2-hop (240) and 3-hop (202) pre-frozen full bank in BF16 & W8
        for mq_tag, edits, m_meta, z_mq, z_sec in (
            ("2hop_full240", mq_2h_edits, mq_2h_meta, z_cache["mq_2h"], z_meta["mq_2h"]["elapsed_sec"]),
            ("3hop_disjoint202", mq_3h_edits, mq_3h_meta, z_cache["mq_3h"], z_meta["mq_3h"]["elapsed_sec"]),
        ):
            try:
                apply_sec, _ = apply_memit_or_alphaedit_layers(
                    qwen, tok, edits, z_mq, MEMIT_EDIT_LAYERS, "alphaedit", unull_cpu, best_ae_lam, device
                )
                mq_bf16, tr_bf16 = eval_mquake_0cot_qwen(qwen, tok, m_meta, device)
                with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
                    mq_w8, tr_w8 = eval_mquake_0cot_qwen(qwen, tok, m_meta, device)
                tf_bf = f"traces/alphaedit_mquake_{mq_tag}_bf16.jsonl"
                tf_w8 = f"traces/alphaedit_mquake_{mq_tag}_w8.jsonl"
                master["trace_files_sha256"][tf_bf] = mirror_save_jsonl(out_dir, drive_out, tf_bf, tr_bf16)
                master["trace_files_sha256"][tf_w8] = mirror_save_jsonl(out_dir, drive_out, tf_w8, tr_w8)
                ae_out["mquake"][mq_tag] = {
                    "total_edit_sec": round(z_sec + apply_sec, 2),
                    "bf16": mq_bf16,
                    "w8": mq_w8,
                }
                print(
                    f"  [AlphaEdit MQuAKE {mq_tag}] hop1_ES={mq_bf16['hop1_edit_es']*100:.1f}% | "
                    f"BF16 cond={mq_bf16['conditional_verified']['hits']} ({mq_bf16['conditional_verified']['acc']*100:.1f}%) "
                    f"all={mq_bf16['unconditional_all']['hits']} | W8 cond={mq_w8['conditional_verified']['hits']}",
                    flush=True,
                )
            finally:
                restore_down_proj_weights(qwen, backups)

        _assert_w0_restored(qwen, w0_sha_orig, "AlphaEdit")
        master["methods"]["alphaedit"] = ae_out
        _save_partial()

    # Free MEMIT/AlphaEdit caches before WISE
    cov_cpu = None
    z_cache.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # BASELINE 3: WISE (Wang et al., NeurIPS 2024)
    # -----------------------------------------------------------------------
    if "wise" in methods_req and "wise" not in master["methods"]:
        print(f"\n[BASELINE 3] Running WISE (Wang et al., NeurIPS 2024, L{WISE_EDIT_LAYER} dual-parametric)...", flush=True)
        orig_l24 = qwen.model.layers[WISE_EDIT_LAYER].mlp.down_proj
        locality_pool = cf_train_cov_prompts[:1000]

        # Tune router threshold `alpha_route` strictly on `CF-Dev (n=30)`
        wise_dev_pos = [r["prompt"] for r in cf_dev_tune]
        wise_dev_neg = [np_ for r in cf_dev_tune for np_ in r["neighborhood_prompts"][:2]]
        try:
            w_dev, dev_tr_meta = train_wise_sharded_memory(
                qwen, tok, cf_dev_tune, locality_pool, WISE_EDIT_LAYER, device, n_shards=1, epochs_per_shard=10
            )
            alpha_dev, alpha_stat = tune_wise_alpha_route(qwen, tok, w_dev, wise_dev_pos, wise_dev_neg, device)
            dev_cf_res, _ = eval_counterfact_qwen(qwen, tok, cf_dev_tune, device, collect_traces=False)
        finally:
            qwen.model.layers[WISE_EDIT_LAYER].mlp.down_proj = orig_l24
        print(f"  [WISE CF-Dev n=30] alpha_route={alpha_dev:.4f} | stat={alpha_stat} | dev_S={dev_cf_res['S']*100:.2f}%", flush=True)

        wise_out: Dict[str, Any] = {
            "edit_layer": WISE_EDIT_LAYER,
            "cf_dev_router_tuning": {"train_meta": dev_tr_meta, "router_stat": alpha_stat, "dev_cf": dev_cf_res},
            "selected_alpha_route": round(alpha_dev, 5),
            "counterfact": {},
            "mquake": {},
        }

        # CounterFact M=500 (2 shards) & M=2,000 (8 shards) in BF16 & W8 + Retention
        for tag, bank_recs, n_sh, ep_sh in (
            ("M_500", cf_eval_500, 2, 10),
            ("M_2000", cf_bank_2000, 8, 8),
        ):
            try:
                wrapper, tr_meta = train_wise_sharded_memory(
                    qwen, tok, bank_recs, locality_pool, WISE_EDIT_LAYER, device, n_shards=n_sh, epochs_per_shard=ep_sh
                )
                wrapper.alpha_route = alpha_dev
                wrapper.reset_route_stats()
                cf_bf16, tr_bf16 = eval_counterfact_qwen(qwen, tok, cf_eval_500, device, collect_traces=True)
                cf_route_rate = round(wrapper.total_routed_tokens / max(1, wrapper.total_seen_tokens), 4)

                wrapper.reset_route_stats()
                ret_bf16 = _attach_retention_deltas(
                    eval_v6_retention_ppl_and_qa(qwen, tok, ret_data, device, is_neumann=False, n_qa=n_qa_ret),
                    base_ret,
                )
                ret_route_rate = round(wrapper.total_routed_tokens / max(1, wrapper.total_seen_tokens), 6)

                with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
                    cf_w8, tr_w8 = eval_counterfact_qwen(qwen, tok, cf_eval_500, device, collect_traces=True)

                tf_bf = f"traces/wise_cf_{tag}_bf16.jsonl"
                tf_w8 = f"traces/wise_cf_{tag}_w8.jsonl"
                master["trace_files_sha256"][tf_bf] = mirror_save_jsonl(out_dir, drive_out, tf_bf, tr_bf16)
                master["trace_files_sha256"][tf_w8] = mirror_save_jsonl(out_dir, drive_out, tf_w8, tr_w8)

                wise_out["counterfact"][tag] = {
                    "train_meta": tr_meta,
                    "cf_side_route_rate": cf_route_rate,
                    "retention_side_false_route_rate": ret_route_rate,
                    "bf16": cf_bf16,
                    "w8": cf_w8,
                    "retention_bf16": ret_bf16,
                }
                print(
                    f"  [WISE {tag} shards={n_sh}] train={tr_meta['train_sec']:.1f}s | BF16 S={cf_bf16['S']*100:.2f}% "
                    f"(ES={cf_bf16['ES']*100:.1f} PS={cf_bf16['PS']*100:.1f} NS={cf_bf16['NS']*100:.1f}) | "
                    f"W8 S={cf_w8['S']*100:.2f}% | dWT103={ret_bf16['delta_wt103_ppl']:+.3f} "
                    f"ret_false_route={ret_route_rate*100:.2f}%",
                    flush=True,
                )
            finally:
                qwen.model.layers[WISE_EDIT_LAYER].mlp.down_proj = orig_l24
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # MQuAKE 2-hop (240) and 3-hop (202) pre-frozen full bank in BF16 & W8
        for mq_tag, edits, m_meta in (
            ("2hop_full240", mq_2h_edits, mq_2h_meta),
            ("3hop_disjoint202", mq_3h_edits, mq_3h_meta),
        ):
            try:
                wrapper, tr_meta = train_wise_sharded_memory(
                    qwen, tok, edits, locality_pool, WISE_EDIT_LAYER, device, n_shards=1, epochs_per_shard=12
                )
                wrapper.alpha_route = alpha_dev
                mq_bf16, tr_bf16 = eval_mquake_0cot_qwen(qwen, tok, m_meta, device)
                with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
                    mq_w8, tr_w8 = eval_mquake_0cot_qwen(qwen, tok, m_meta, device)
                tf_bf = f"traces/wise_mquake_{mq_tag}_bf16.jsonl"
                tf_w8 = f"traces/wise_mquake_{mq_tag}_w8.jsonl"
                master["trace_files_sha256"][tf_bf] = mirror_save_jsonl(out_dir, drive_out, tf_bf, tr_bf16)
                master["trace_files_sha256"][tf_w8] = mirror_save_jsonl(out_dir, drive_out, tf_w8, tr_w8)
                wise_out["mquake"][mq_tag] = {
                    "train_meta": tr_meta,
                    "bf16": mq_bf16,
                    "w8": mq_w8,
                }
                print(
                    f"  [WISE MQuAKE {mq_tag}] hop1_ES={mq_bf16['hop1_edit_es']*100:.1f}% | "
                    f"BF16 cond={mq_bf16['conditional_verified']['hits']} ({mq_bf16['conditional_verified']['acc']*100:.1f}%) "
                    f"all={mq_bf16['unconditional_all']['hits']} | W8 cond={mq_w8['conditional_verified']['hits']}",
                    flush=True,
                )
            finally:
                qwen.model.layers[WISE_EDIT_LAYER].mlp.down_proj = orig_l24
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        _assert_w0_restored(qwen, w0_sha_orig, "WISE")
        master["methods"]["wise"] = wise_out
        _save_partial()

    # -----------------------------------------------------------------------
    # BASELINE 4: IKE (Zheng et al., EMNLP 2023) & MeLLo-Lite (Zhong et al., EMNLP 2023)
    # -----------------------------------------------------------------------
    if "ike_mello" in methods_req and "ike_mello" not in master["methods"]:
        print("\n[BASELINE 4] Running IKE (3-shot Copy/Update/Retain) & MeLLo-Lite (Iterative Multi-Hop)...", flush=True)
        demos_str = build_ike_demonstrations(cf_train[2000:2500])

        # Tune `top_k in (1, 3)` on `CF-Dev (n=30)`
        ike_dev_sweep = []
        best_k, best_dev_s = 1, -1.0
        for tk in (1, 3):
            d_res, _ = eval_ike_counterfact_bank(qwen, tok, cf_dev_tune, cf_dev_tune, demos_str, tk, device)
            ike_dev_sweep.append({"top_k": tk, "ES": d_res["ES"], "PS": d_res["PS"], "NS": d_res["NS"], "S": d_res["S"]})
            if d_res["S"] > best_dev_s:
                best_dev_s = d_res["S"]
                best_k = tk
        print(f"  [IKE CF-Dev n=30 Sweep] best_top_k={best_k} (S={best_dev_s*100:.2f}%) | {ike_dev_sweep}", flush=True)

        ike_out: Dict[str, Any] = {
            "ike_cf_dev_sweep": ike_dev_sweep,
            "selected_top_k": best_k,
            "weight_mutation_retention": {
                "delta_wt103_ppl": 0.0,
                "delta_fineweb_ppl": 0.0,
                "delta_arc": 0.0,
                "delta_boolq": 0.0,
                "delta_mmlu": 0.0,
                "note": "Non-parametric in-context editing leaves W_0 frozen (0.0 weight drift) but incurs context-token & retrieval overhead.",
            },
            "counterfact": {},
            "mello_lite_mquake": {},
        }

        for tag, bank_recs in (("M_500", cf_eval_500), ("M_2000", cf_bank_2000)):
            cf_bf16, tr_bf16 = eval_ike_counterfact_bank(qwen, tok, bank_recs, cf_eval_500, demos_str, best_k, device)
            with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
                cf_w8, tr_w8 = eval_ike_counterfact_bank(qwen, tok, bank_recs, cf_eval_500, demos_str, best_k, device)
            tf_bf = f"traces/ike_cf_{tag}_bf16.jsonl"
            tf_w8 = f"traces/ike_cf_{tag}_w8.jsonl"
            master["trace_files_sha256"][tf_bf] = mirror_save_jsonl(out_dir, drive_out, tf_bf, tr_bf16)
            master["trace_files_sha256"][tf_w8] = mirror_save_jsonl(out_dir, drive_out, tf_w8, tr_w8)
            ike_out["counterfact"][tag] = {"bf16": cf_bf16, "w8": cf_w8}
            print(
                f"  [IKE {tag} k={best_k}] BF16 S={cf_bf16['S']*100:.2f}% "
                f"(ES={cf_bf16['ES']*100:.1f} PS={cf_bf16['PS']*100:.1f} NS={cf_bf16['NS']*100:.1f}) | "
                f"W8 S={cf_w8['S']*100:.2f}% | avg_prompt_toks={cf_bf16['mean_prompt_tokens']}",
                flush=True,
            )

        for mq_tag, edits, m_meta, m_hops in (
            ("2hop_full240", mq_2h_edits, mq_2h_meta, 3),
            ("3hop_disjoint202", mq_3h_edits, mq_3h_meta, 4),
        ):
            ml_bf16, tr_bf16 = eval_mello_lite_mquake(qwen, tok, edits, m_meta, device, max_hops=m_hops)
            with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
                ml_w8, tr_w8 = eval_mello_lite_mquake(qwen, tok, edits, m_meta, device, max_hops=m_hops)
            tf_bf = f"traces/mello_mquake_{mq_tag}_bf16.jsonl"
            tf_w8 = f"traces/mello_mquake_{mq_tag}_w8.jsonl"
            master["trace_files_sha256"][tf_bf] = mirror_save_jsonl(out_dir, drive_out, tf_bf, tr_bf16)
            master["trace_files_sha256"][tf_w8] = mirror_save_jsonl(out_dir, drive_out, tf_w8, tr_w8)
            ike_out["mello_lite_mquake"][mq_tag] = {"bf16": ml_bf16, "w8": ml_w8}
            print(
                f"  [MeLLo-Lite MQuAKE {mq_tag}] BF16 cond={ml_bf16['conditional_verified']['hits']} "
                f"({ml_bf16['conditional_verified']['acc']*100:.1f}%) all={ml_bf16['unconditional_all']['hits']} | "
                f"W8 cond={ml_w8['conditional_verified']['hits']} | passes={ml_bf16['avg_llm_passes']}x "
                f"gen_toks={ml_bf16['avg_gen_tokens']} lat={ml_bf16['mean_latency_ms']:.1f}ms",
                flush=True,
            )

        _assert_w0_restored(qwen, w0_sha_orig, "IKE_MeLLo")
        master["methods"]["ike_mello"] = ike_out
        _save_partial()

    # Final W_0 SHA-256 verification & master export
    w0_sha_after = streaming_module_sha256(qwen)
    assert w0_sha_after == w0_sha_orig, f"FATAL FINAL W_0 SHA-256 MISMATCH: {w0_sha_after} != {w0_sha_orig}"
    master["w0_sha256_after"] = w0_sha_after
    master["w0_sha256_unchanged"] = True
    master["completed_at_utc"] = _utc_now()
    master["total_elapsed_sec"] = round(time.time() - t_all, 1)

    res_sha = mirror_save_json(out_dir, drive_out, "exp2a_editing_sota_results.json", master)
    print(
        f"\n[EXP-2A COMPLETE | total={master['total_elapsed_sec']}s | W_0_SHA_UNCHANGED=True | "
        f"results_sha={res_sha[:16]}...]",
        flush=True,
    )
    _clean_exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        _clean_exit(1)
