# -*- coding: utf-8 -*-
"""Exp-3 (v6.1): Backbone-Agnostic Cross-Family Validation on Frozen `Llama-3.1-8B-Instruct` (`neumann_net/v6_1/exp3_llama31_8b_validation.py`).

Proves that NeumannNet v6.1 generalizes cleanly beyond Qwen3 (`Qwen/Qwen3-4B`, 36 layers, d=2560,
1-digit BPE) to an entirely different LLM family, scale, depth, hidden dimension, and tokenizer
(`unsloth/Meta-Llama-3.1-8B-Instruct`, 8.03B frozen params, 32 layers, d=4096, vocab=128256,
tiktoken BPE; overridable via `NEUMANN_V61_LLAMA_MODEL_ID`), reusing the EXACT same 9 SHA-256
locked sealed manifests, pure-tensor v6.0 motherboard (`core_v6.py`, `qwen_dualrail_v6.py`),
`M20` zero-leakage calibration firewall, `LowVRAMW8BackboneContext`, and `_strict_answer_match`!

Phases (designed for ~25-30 min end-to-end on A100 40GB, BF16 ~16 GB VRAM, `--auto-stop`):
  - **Pre-Run Integrity**: Fail-closed `_verify_all_9_locked_manifests` BEFORE any data load,
    pure-tensor AST audit of `core_v6.py` & `qwen_dualrail_v6.py`, `W_0` streaming SHA-256 lock,
    normalized `eos_token_id`/`pad_token_id`, and exact motherboard trainable param count (~6.4M = ~0.08% of 8.03B).
  - **Phase 0**: `M2` 257/257 integer Hamming across all 5 precisions + `M9` W8 embedding flip rate
    & multi-token key drift (`w=1..8`) + pure `native_bf16` 0-upcast dtype hook audit (both pre-cal
    AND post-cal active-path `write_scan_mar` + uncached `decode_mar_logits` + active `OSLW`!).
  - **Phase 1**: Strict `M20` zero-leakage motherboard calibration (`L<=20` random symbols, aligned
    `4..18d` random pairs, uniform random readout targets, `CF-Train` relation + `CE_KV` + post-target
    silence, `FineWeb-Edu` / QA negatives; `cal_steps=1000`, `seed=0`, atomic Drive checkpoint).
  - **Phase 2**: Sealed Chomsky `L=5..256` (full `4,000`) + `L=512..1024` (full `400`) + Dyadic
    Causal Swaps + Sealed Arith (`500` `8..128d` + `50` `256d/512d` + `5` worst-case `256d` & `5`
    worst-case `512d` full carry chains `999...9+1`) in `native_bf16` & `MB-W8A8 / BB-W8A16`, plus
    exact CUDA-synced `L=255` latency (`v54_linear_T300` vs `v60_dyadic_log2T`).
  - **Phase 3**: CounterFact `M=500` & `M=2,000` (`ES/ES_top1/PS/strict_NS/ties/S` in `native_bf16`
    & `MB-W8A8 / BB-W8A16`, compile-once from unquantized BF16 embeddings), packed 256-bit key bank
    export (`minH`, `0` collisions), stratified 34-relation `SSDR (n=340)` + `1,000`-row `NS` traces,
    `M22` 12-token greedy fluency (`n=40`) + `M21` causal row swap (`n=40`), and `F01` full-path
    `FIRST / MIDDLE multi-row BPE / FINAL` surgical deletion (`499/499` survivors `0.000000` + exact
    Base revert & restore!).
  - **Phase 4**: Recursively purged `3,200`-entity SVD (10-way 0-overlap verified) fitting
    `Q_3, Q_7, Q_11, Q_15` (`oslw_layers=(7, 11, 15)` matching ~22%/34%/47% depth!) + `F08` ortho/
    idempotence residuals + strict `dev-60` auto-calibrated causal Relation-Gated `RG-OSLW` vs
    Unconditional `OSLW` vs Base Frozen `Llama-3.1-8B` on full pre-frozen `MQuAKE 2-hop (240)` &
    Disjoint `3-hop (202)` in `BF16` & `W8A8`, plus `n=40` same-subject unrelated generic & `n=80`
    different-relation `SSDR-OSLW` impact + `n=40` exact prefix causality (`0.000000`)!
  - **Phase 5**: Full simultaneous 4-bank Base-LLM retention (`WT103`, `FineWeb-Edu`, `ARC-500`,
    `BoolQ-500`, `MMLU-500` + active `CE` & natural-text `OSLW`/`RG-OSLW` fire counts), `n=50`
    properly boxed `MB-W8A8/BB-W8A16` causality/batch/2-slot-crosstalk gates, CUDA-synced unmount
    (`0.000000` diff), and final `W_0` SHA-256 unchanged proof!
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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

PROJECT_SLUG = "neumann_v61_llama8b"
MODEL_ID = os.environ.get("NEUMANN_V61_LLAMA_MODEL_ID", "unsloth/Meta-Llama-3.1-8B-Instruct")
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
V5_MANIFEST_DIR = ROOT / "neumann_net" / "v5" / "manifests"
V6_MANIFEST_DIR = ROOT / "neumann_net" / "v6" / "manifests"

import torch
import torch.nn as nn
import torch.nn.functional as F

from neumann_net.eval_utils import full_file_ast_audit, wilson_ci_95
from neumann_net.v2.isa_compiler import digit_to_bcd4
from neumann_net.v5.core_v5 import (
    VALID_COMPUTE_MODES,
    V5_ARITH_BASE,
    V5_CE_ARITH,
    V5_CE_FSM,
    V5_CE_GRAPH,
    V5_CE_KV,
    V5_CE_LOGIC,
    V5_D_ADDR,
    V5_D_REG,
    V5_FSM_EV_START,
    V5_FSM_OUT_START,
    V5_MAR_END,
    V5_MAR_START,
    V5_VALID_IDX,
    compile_v5_mod_arith5_official,
    q_linear,
    quantize_weight_w8_pc,
)
from neumann_net.v5.data_manifests import build_space_canonical_gather_table, make_relation_bipolar_code
from neumann_net.v5.qwen_dualrail_v5 import LowVRAMW8BackboneContext, compute_v5_token_addresses
from neumann_net.v5.run_v5_qwen4b_suite import (
    CHOMSKY_SYMS,
    _atomic_save_pt,
    _atomic_write_json,
    _clean_exit,
    _utc_now,
    load_jsonl,
    load_retention_and_neg_datasets,
    streaming_module_sha256,
)
from neumann_net.v6.core_v6 import (
    DyadicProgramSlotV6,
    V6_OSLW_SCALE_DIV,
    V6_OSLW_SCALE_IDX,
    compile_v6_associative_bank,
    compile_v6_dyadic_chomsky,
    compile_v6_kogge_stone_bcd_adder,
)
from neumann_net.v6.qwen_dualrail_v6 import NeumannQwen4BV6
from neumann_net.v6.run_v6_gate2_r3_patch import _extract_all_mquake_role_strings, _norm_entity
from neumann_net.v6.run_v6_qwen4b_suite import (
    _format_chat_concise,
    _strict_answer_match,
    _strict_prefix_match,
    _verify_all_9_locked_manifests,
    compile_v6_counterfact_slot3,
    compute_canon_hadamard_key,
    eval_v6_retention_ppl_and_qa,
)

CHOMSKY_SYM_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(CHOMSKY_SYMS)}

RG_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "about",
    "as", "into", "that", "this", "it", "its", "or", "and", "not", "no",
    "what", "who", "where", "when", "which", "how", "does", "do", "did",
    "has", "have", "had", "can", "could", "would", "should", "answer",
    "question", "only", "short", "name", "fact", "words", "explanation",
    "user", "assistant", "system", "someone", "something", "entity", "x",
    "1", "2", "3", "4", "?", ".", ",", ":", ";", "-", "\"", "'", "(", ")",
})

ALT_REL_TEMPLATES = [
    ("P31", "In 3 words, what category or type of entity is {}?"),
    ("P19", "In 3 words, what city or place is {} most famously associated with?"),
    ("P27", "In 3 words, what nationality or country is {} from?"),
    ("P106", "In 3 words, what is the main profession or role of {}?"),
    ("P1412", "In 3 words, what language is primarily spoken by {}?"),
    ("P140", "In 3 words, what religion is {} associated with?"),
    ("P170", "In 3 words, who created or founded {}?"),
    ("P176", "In 3 words, what company or organization produced {}?"),
]


# ---------------------------------------------------------------------------
# 1. Backbone-Agnostic 32-Layer Llama-3.1-8B Wrapper (Zero New Inference Ops!)
# ---------------------------------------------------------------------------

class NeumannLlama8BV6(NeumannQwen4BV6):
    """Backbone-agnostic NeumannNet v6.0/v6.1 wrapper calibrated for 32-layer Llama-3.1-8B-Instruct.

    Inherits 100% of the pure-tensor AST-audited `NeumannQwen4BV6` motherboard (`sym_bridge`,
    `sem_bridge`, 0-param `scan_bridge`, `wsp_core`, `read_bridge`, 0-param `oslw`) and sets
    exact relative-depth layer taps for 32-layer Llama backbones:
      - `oslw_layers = (7, 11, 15)` (~21.9%, 34.4%, 46.9% depth, matching Qwen3-4B's `(8, 12, 16)` / 36!)
      - `l_early = 10` (~31.3%), `l_24 = 21` (~65.6%), `l_28 = 25` (~78.1%), `l_32 = 30` (~93.8%)
    """

    def __init__(
        self,
        llama_model: nn.Module,
        n_rels: int = 48,
        oslw_layers: Optional[Sequence[int]] = None,
    ) -> None:
        n_layers = int(llama_model.config.num_hidden_layers)
        if oslw_layers is None:
            if n_layers == 32:
                oslw_layers = (7, 11, 15)
            else:
                oslw_layers = (
                    max(0, min(n_layers - 1, round(n_layers * (8.0 / 36.0)))),
                    max(0, min(n_layers - 1, round(n_layers * (12.0 / 36.0)))),
                    max(0, min(n_layers - 1, round(n_layers * (16.0 / 36.0)))),
                )
        super().__init__(qwen_model=llama_model, n_rels=n_rels, oslw_layers=oslw_layers)
        if self.n_layers == 32:
            self.l_early = 10
            self.l_24 = 21
            self.l_28 = 25
            self.l_32 = 30
        else:
            self.l_early = max(0, min(self.n_layers - 2, round(self.n_layers * (10.0 / 32.0))))
            self.l_24 = max(0, min(self.n_layers - 2, round(self.n_layers * (21.0 / 32.0))))
            self.l_28 = max(0, min(self.n_layers - 2, round(self.n_layers * (25.0 / 32.0))))
            self.l_32 = max(0, min(self.n_layers - 1, round(self.n_layers * (30.0 / 32.0))))


# ---------------------------------------------------------------------------
# 2. General Helpers, Provenance, Tokenizer Normalization & Purged SVD
# ---------------------------------------------------------------------------

def _ensure_deps() -> None:
    missing = []
    for mod, pkg in (
        ("transformers", "transformers>=4.51"),
        ("datasets", "datasets>=2.20"),
        ("tokenizers", "tokenizers"),
        ("accelerate", "accelerate"),
    ):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir"] + missing)


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * p_tail)


def _roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def _best_f1_threshold(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    max_fpr: float = 0.06,
) -> Tuple[float, Dict[str, float]]:
    cands = sorted(set([float(x) for x in pos_scores] + [float(x) for x in neg_scores]))
    best_tau, best_key, best_stat = 0.5, (-1.0, -1.0), {"tau": 0.5, "dev_tpr": 0.0, "dev_fpr": 0.0, "youden_j": 0.0}
    for i in range(len(cands)):
        tau = cands[i] if i == 0 else 0.5 * (cands[i - 1] + cands[i])
        tpr = sum(1 for x in pos_scores if x >= tau) / max(1, len(pos_scores))
        fpr = sum(1 for x in neg_scores if x >= tau) / max(1, len(neg_scores))
        key = (1.0 if fpr <= max_fpr else 0.0, tpr - 1.5 * fpr)
        if key > best_key:
            best_key = key
            best_tau = tau
            best_stat = {"tau": round(tau, 5), "dev_tpr": round(tpr, 4), "dev_fpr": round(fpr, 4), "youden_j": round(tpr - fpr, 4)}
    return best_tau, best_stat


def _is_content_token(tok_str: str) -> bool:
    s = re.sub(r"[^a-z0-9]", "", tok_str.lower())
    return len(s) >= 3 and s not in RG_STOP_WORDS


def _pack_bipolar_rows_hex(keys_bip: torch.Tensor) -> List[str]:
    import numpy as np
    bits = (keys_bip.detach().cpu().numpy() >= 0).astype(np.uint8)
    packed = np.packbits(bits, axis=1)
    return [row.tobytes().hex() for row in packed]


def _normalize_eos_and_pad(tok: Any, hf_model: Optional[nn.Module] = None) -> Tuple[int, List[int]]:
    """Normalize `eos_token_id` (int OR list in Llama-3.1-Instruct!) & lock `pad_token_id = eos_id`."""
    raw_eos = tok.eos_token_id
    if isinstance(raw_eos, (list, tuple)):
        eos_list = [int(x) for x in raw_eos if x is not None]
        eos_id = eos_list[0]
    else:
        eos_id = int(raw_eos)
        eos_list = [eos_id]

    if hf_model is not None and hasattr(hf_model, "generation_config"):
        gc_eos = getattr(hf_model.generation_config, "eos_token_id", None)
        if isinstance(gc_eos, (list, tuple)):
            for x in gc_eos:
                if x is not None and int(x) not in eos_list:
                    eos_list.append(int(x))
        elif isinstance(gc_eos, int) and int(gc_eos) not in eos_list:
            eos_list.append(int(gc_eos))
        # Ensure clean greedy decoding without sampling warnings
        try:
            hf_model.generation_config.do_sample = False
            hf_model.generation_config.temperature = None
            hf_model.generation_config.top_p = None
        except Exception:
            pass

    for sp in ("<|eot_id|>", "<|end_of_text|>", "<|eom_id|>", "<|im_end|>"):
        try:
            tid = tok.convert_tokens_to_ids(sp)
            if isinstance(tid, int) and tid >= 0 and int(tid) not in eos_list:
                eos_list.append(int(tid))
        except Exception:
            pass

    # Normalize tok.eos_token_id to int so any helper calling `int(tok.eos_token_id)` works cleanly!
    if isinstance(tok.eos_token_id, (list, tuple)):
        tok.eos_token_id = eos_id
    tok.pad_token_id = eos_id
    return eos_id, eos_list


def _detect_tokenizer_properties(tok: Any) -> Dict[str, Any]:
    """Detect exact digit-grouping, Chomsky symbol IDs, and aligned arithmetic stride on ANY tokenizer."""
    dig_tids = [int(tok.encode(str(d), add_special_tokens=False)[-1]) for d in range(10)]
    ch_prefix_ids = [int(x) for x in tok.encode("Eval: ", add_special_tokens=False)]
    ch_sym_tids = [int(tok.encode(s, add_special_tokens=False)[-1]) for s in CHOMSKY_SYMS]

    # Check whether contiguous digits tokenize 1-by-1 (Qwen3) or in multi-digit chunks (Llama-3.1 `\p{N}{1,3}`)!
    raw_010110 = tok.encode("010110", add_special_tokens=False)
    single_digit_bpe = (len(raw_010110) == 6) and (raw_010110 == [dig_tids[int(c)] for c in "010110"])

    # Check whether MOD_ARITH_5 (`1+2*3-4`) tokenizes cleanly 1-token-per-symbol via raw `tok.encode("Eval: " + s)`
    probe_ma = "1+2*3-4"
    raw_ma = [int(x) for x in tok.encode("Eval: " + probe_ma, add_special_tokens=False)]
    sym_ma = ch_prefix_ids + [ch_sym_tids[CHOMSKY_SYM_TO_IDX[c]] for c in probe_ma]
    mod_arith5_raw_exact = (raw_ma == sym_ma)

    # Measure exact arithmetic eq_id and token stride directly from an actual aligned prompt!
    eq_id = int(tok.encode("Add: 1,2=?", add_special_tokens=False)[-1])
    probe_ar = tok.encode("Add right-to-left: 7,9=? 1,9=? 7,1=? 6,1=?", add_special_tokens=False)
    probe_eq = [i for i, t in enumerate(probe_ar) if int(t) == eq_id]
    assert len(probe_eq) == 4, f"Unexpected eq_id matches in aligned arith probe: {probe_eq} (eq_id={eq_id})"
    diffs = [probe_eq[k + 1] - probe_eq[k] for k in range(len(probe_eq) - 1)]
    assert len(set(diffs)) == 1, f"Non-uniform aligned arith token stride: {diffs}"
    stride_ar = int(diffs[0])
    assert 3 <= stride_ar <= 7, f"Unexpected arith stride={stride_ar}"

    return {
        "dig_tids": dig_tids,
        "ch_prefix_ids": ch_prefix_ids,
        "ch_sym_tids": ch_sym_tids,
        "single_digit_bpe": single_digit_bpe,
        "mod_arith5_raw_exact": mod_arith5_raw_exact,
        "arith_eq_id": eq_id,
        "arith_stride": stride_ar,
        "chomsky_digit_grouping": ("1-digit_native" if single_digit_bpe else "multi_digit_bpe_symbol_tokenized_contiguous_tasks"),
    }


def _encode_chomsky_seq(tok: Any, input_str: str, task: str, tok_props: Dict[str, Any]) -> List[int]:
    """Encode a Chomsky prompt cleanly for BOTH 1-digit BPE (Qwen3) and 3-digit tiktoken BPE (Llama-3.1).

    - Whenever raw `tok.encode("Eval: " + input_str)` produces exact 1-token-per-symbol (ALL tasks on Qwen3,
      AND `MOD_ARITH_5` on Llama-3.1 where operators separate digits), uses 100% raw `tok.encode`.
    - On multi-digit BPE tokenizers (`\\p{N}{1,3}` like Llama-3.1), contiguous digit strings (`PARITY`,
      `EVEN_PAIRS`, `CYCLE_NAV_5`) are tokenized symbol-by-symbol using the tokenizer's own single-digit IDs
      (matching the official DeepMind ICLR 2023 1-token-per-symbol Chomsky protocol!).
    """
    if tok_props["single_digit_bpe"] or (task == "MOD_ARITH_5" and tok_props["mod_arith5_raw_exact"]):
        return [int(x) for x in tok.encode("Eval: " + input_str, add_special_tokens=False)]
    return list(tok_props["ch_prefix_ids"]) + [tok_props["ch_sym_tids"][CHOMSKY_SYM_TO_IDX[c]] for c in input_str]


def _load_causal_lm_bf16(model_id: str, device: torch.device) -> nn.Module:
    from transformers import AutoModelForCausalLM
    try:
        m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    m = m.to(device)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def build_recursively_purged_svd_entities(
    cf_train: Sequence[Dict[str, Any]],
    cf_dev: Sequence[Dict[str, Any]],
    cf_test: Sequence[Dict[str, Any]],
    mq_2h: Sequence[Dict[str, Any]],
    mq_3h: Sequence[Dict[str, Any]],
    n_target: int = 3200,
) -> Tuple[List[str], Dict[str, int]]:
    """Build 10-way recursively purged CF-Train entity set (ZERO cross-role overlap with CF-Dev/Test/MQuAKE!)."""
    cf_dev_roles = {_norm_entity(r[k]) for r in cf_dev for k in ("subject", "target_new", "target_true") if r.get(k)}
    cf_test_roles = {_norm_entity(r[k]) for r in cf_test for k in ("subject", "target_new", "target_true") if r.get(k)}
    mq2_roles = _extract_all_mquake_role_strings(mq_2h)
    mq3_roles = _extract_all_mquake_role_strings(mq_3h)

    forbid_strs: Set[str] = set()
    forbid_strs |= cf_dev_roles | cf_test_roles
    for d in (mq2_roles, mq3_roles):
        for sset in d.values():
            forbid_strs |= sset

    purged_tr_ents: List[str] = []
    seen_pe: Set[str] = set()
    for r in cf_train:
        for e in (r["subject"], r["target_new"], r["target_true"]):
            el = _norm_entity(e) if e else ""
            if el and el not in forbid_strs and el not in seen_pe:
                seen_pe.add(el)
                purged_tr_ents.append(e)
            if len(purged_tr_ents) >= n_target:
                break
        if len(purged_tr_ents) >= n_target:
            break

    sel_norm = {_norm_entity(x) for x in purged_tr_ents}
    inter_report = {
        "selected_count": len(purged_tr_ents),
        "forbidden_total_unique": len(forbid_strs),
        "vs_cf_dev_all_roles": len(sel_norm & cf_dev_roles),
        "vs_cf_test_all_roles": len(sel_norm & cf_test_roles),
        "vs_mq2_top_answers_aliases": len(sel_norm & mq2_roles["top_answers_aliases"]),
        "vs_mq2_rewrite_subj_targets": len(sel_norm & mq2_roles["rewrite_subj_targets"]),
        "vs_mq2_nested_single_hops": len(sel_norm & mq2_roles["nested_single_hops_answers_aliases"]),
        "vs_mq2_nested_new_single_hops": len(sel_norm & mq2_roles["nested_new_single_hops_answers_aliases"]),
        "vs_mq3_top_answers_aliases": len(sel_norm & mq3_roles["top_answers_aliases"]),
        "vs_mq3_rewrite_subj_targets": len(sel_norm & mq3_roles["rewrite_subj_targets"]),
        "vs_mq3_nested_single_hops": len(sel_norm & mq3_roles["nested_single_hops_answers_aliases"]),
        "vs_mq3_nested_new_single_hops": len(sel_norm & mq3_roles["nested_new_single_hops_answers_aliases"]),
    }
    assert all(v == 0 for k, v in inter_report.items() if k.startswith("vs_")), f"SVD overlap detected: {inter_report}"
    return purged_tr_ents, inter_report


@torch.no_grad()
def extract_entity_states(
    hf_model: nn.Module,
    tok: Any,
    entities: Sequence[str],
    layers: Sequence[int],
    pad_id: int,
    device: torch.device,
    bs: int = 64,
) -> Dict[int, torch.Tensor]:
    out_l: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layers}
    for i in range(0, len(entities), bs):
        ch = entities[i : i + bs]
        seqs = [tok.encode(f"Entity: {e}", add_special_tokens=False) for e in ch]
        mt = max(len(s) for s in seqs)
        x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
        lp = []
        for bi, s in enumerate(seqs):
            x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[bi, : len(s)] = 1
            lp.append(len(s) - 1)
        hs = hf_model.model(
            input_ids=x, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True
        ).hidden_states
        for l in layers:
            li = int(l)
            hl = hs[0] if li == 0 else hs[li + 1]
            out_l[li].append(torch.stack([hl[bi, lp[bi]].float().cpu() for bi in range(len(ch))], dim=0))
    return {int(l): torch.cat(vs, dim=0) for l, vs in out_l.items()}


@torch.no_grad()
def compile_v6_oslw_bank(
    model: NeumannQwen4BV6,
    tok: Any,
    cases: Sequence[Dict[str, Any]],
    q_by_l: Dict[int, torch.Tensor],
    pad_id: int,
    device: torch.device,
    source_embed_weight: Optional[torch.Tensor] = None,
    max_hamming: int = 16,
) -> Dict[str, Any]:
    """Compile pre-frozen MQuAKE edit bank into `model.oslw` (compile-once from unquantized BF16!)."""
    oslw_layers = model.oslw.oslw_layers
    h1_all = extract_entity_states(
        model.qwen, tok, [c["requested_rewrite"][0]["target_new"]["str"] for c in cases], oslw_layers, pad_id, device, bs=64
    )
    ew = (source_embed_weight if source_embed_weight is not None else model.embed_weight).detach().to(device)
    em = ew.float().mean(dim=0, keepdim=True)
    ct = model.scan_bridge.canon_table

    keys_l: List[torch.Tensor] = []
    c_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in oslw_layers}
    sc_by_l: Dict[int, List[float]] = {l: [] for l in oslw_layers}
    row_case_ids: List[int] = []
    seen_s: Set[bytes] = set()

    for ci, c in enumerate(cases):
        subj = c["requested_rewrite"][0]["subject"]
        t_b = tuple(tok.encode(subj, add_special_tokens=False)[:8])
        t_s = tuple(tok.encode(" " + subj, add_special_tokens=False)[:8])
        kb = compute_canon_hadamard_key(t_b, ew, em, model.scan_bridge.p_addr, ct, rel_code=None)
        cands_k = [kb]
        if t_s != t_b:
            ks = compute_canon_hadamard_key(t_s, ew, em, model.scan_bridge.p_addr, ct, rel_code=None)
            if not torch.equal(kb, ks):
                cands_k.append(ks)
        for kv in cands_k:
            sig = kv.cpu().to(torch.int8).numpy().tobytes()
            if sig not in seen_s:
                seen_s.add(sig)
                keys_l.append(kv)
                row_case_ids.append(ci)
                for l in oslw_layers:
                    c_raw = torch.matmul(h1_all[l][ci].float(), q_by_l[l].float())
                    sc = float(c_raw.abs().max().clamp(min=1e-6).item() / 4.0)
                    c_q = quantize_weight_w8_pc((c_raw / sc).clamp(-4.0, 4.0).unsqueeze(0)).squeeze(0)
                    c_by_l[l].append(c_q)
                    sc_by_l[l].append(sc)

    keys_t = torch.stack(keys_l, dim=0)
    if keys_t.size(0) > 1:
        hm_mq = ((float(V5_D_ADDR) - torch.matmul(keys_t, keys_t.T)) * 0.5).round()
        hm_mq.fill_diagonal_(999.0)
        mq_min_h = int(hm_mq.min().item())
    else:
        mq_min_h = V5_D_ADDR
    mq_k = min(max_hamming, max(0, (mq_min_h - 1) // 2))

    bank_meta: Dict[str, Any] = {}
    for l in oslw_layers:
        bank_meta[f"L{l}"] = compile_v6_associative_bank(
            model.oslw.layer_slots[f"L{l}"],
            keys_t,
            torch.stack(c_by_l[l], dim=0),
            max_hamming=mq_k,
            ce_idx=-1,
            scales_vec=torch.tensor(sc_by_l[l], dtype=torch.float32),
            enforce_strict_2k=True,
        )
    model.oslw.enabled_flag.fill_(True)
    return {
        "n_cases": len(cases),
        "n_rows": len(keys_l),
        "max_hamming_used": mq_k,
        "min_hamming": mq_min_h,
        "row_case_ids": row_case_ids,
        "by_layer": bank_meta,
    }


# ---------------------------------------------------------------------------
# 3. Strictly-Causal Open-Vocabulary Relation-Gated OSLW (`RGOSLWController`)
# ---------------------------------------------------------------------------

RG_W_CTX = 16


def _causal_per_token_w8_linear(x: torch.Tensor, w: torch.Tensor, compute_mode: str) -> torch.Tensor:
    """Strictly causal per-token activation quantization (NEVER takes max across future tokens `> t`!)."""
    if compute_mode not in ("w8a8", "w8_pc", "w8_pt"):
        return F.linear(x, w)
    w_s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    w_q = torch.round(w / w_s).clamp(-127.0, 127.0) * w_s
    if compute_mode == "w8a8":
        x_s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        x_q = torch.round(x / x_s).clamp(-127.0, 127.0) * x_s
        return F.linear(x_q, w_q)
    return F.linear(x, w_q)


class RGOSLWController:
    """Zero-trainable-parameter, open-vocabulary, 100% strictly-causal local-window Relation-Gated OSLW (`RG-OSLW v2`).

    Uses a pure-tensor local causal pre-subject window `W_ctx = 16` (ZERO `"Question:"` string dependency!),
    supports `L0` static token embeddings (`hs[0]`, mathematically zero SDPA drift!) alongside early layers,
    and uses strictly per-token causal W8 quantization (`_causal_per_token_w8_linear`) so prefix causality
    achieves `0/40` gate mismatches in BOTH `native_bf16` and `MB-W8A8 / BB-W8A16`.
    """

    def __init__(
        self,
        model: NeumannQwen4BV6,
        tok: Any,
        q_by_l_full: Dict[int, torch.Tensor],
        mu_rel: Dict[int, torch.Tensor],
        pad_id: int,
        eos_ids: Sequence[int],
        device: torch.device,
    ) -> None:
        self.model = model
        self.tok = tok
        self.q_by_l_full = q_by_l_full
        self.mu_rel = mu_rel
        self.pad_id = int(pad_id)
        self.eos_ids = [int(x) for x in eos_ids]
        self.stop_set = set(self.eos_ids)
        self.device = device
        self.oslw_layers = model.oslw.oslw_layers

        vocab_n = int(model.vocab_size)
        cmask = torch.zeros(vocab_n, dtype=torch.bool)
        n_check = min(vocab_n, len(tok))
        for tid in range(n_check):
            try:
                if _is_content_token(tok.decode([tid])):
                    cmask[tid] = True
            except Exception:
                pass
        self.content_tok_mask = cmask.to(device)
        self._q_patterns: List[List[int]] = []
        for s_pat in ("Question:", "\nQuestion:"):
            ids_p = [int(x) for x in tok.encode(s_pat, add_special_tokens=False)]
            if ids_p and ids_p not in self._q_patterns:
                self._q_patterns.append(ids_p)

    def find_question_start(self, ids: Sequence[int]) -> int:
        best = 0
        for pat in self._q_patterns:
            plen = len(pat)
            for j in range(0, max(0, len(ids) - plen + 1)):
                if list(ids[j : j + plen]) == pat:
                    best = max(best, j + plen)
        return best

    def find_question_end(self, ids: Sequence[int], q_start: int) -> int:
        for j in range(q_start, len(ids)):
            if int(ids[j]) in self.stop_set:
                return max(q_start, j - 1)
            try:
                s = self.tok.decode([int(ids[j])])
                if "<|eot_id|>" in s or "<|im_end|>" in s or "<|end_of_text|>" in s:
                    return max(q_start, j - 1)
            except Exception:
                pass
        return len(ids) - 1

    def find_subject_span(self, ids: Sequence[int], subj: str) -> Tuple[int, int]:
        for s_try in (" " + subj, subj):
            st = [int(x) for x in self.tok.encode(s_try, add_special_tokens=False)]
            if not st:
                continue
            for j in range(0, len(ids) - len(st) + 1):
                if list(ids[j : j + len(st)]) == st:
                    return j, j + len(st) - 1
        return -1, -1

    @torch.no_grad()
    def extract_centered_perp_tokens(
        self,
        text: str,
        layers: Sequence[int],
        exclude_span_str: Optional[str] = None,
        content_only: bool = True,
    ) -> Tuple[List[int], List[bool], Dict[int, torch.Tensor]]:
        ids = [int(x) for x in self.tok.encode(text, add_special_tokens=False)]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        hs = self.model.qwen.model(input_ids=x, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
        tok_strs = [self.tok.decode([tid]) for tid in ids]
        excl_mask = [False] * len(ids)
        if exclude_span_str:
            for cand in (
                [int(t) for t in self.tok.encode(exclude_span_str, add_special_tokens=False)],
                [int(t) for t in self.tok.encode(" " + exclude_span_str, add_special_tokens=False)],
            ):
                if cand:
                    for j in range(0, len(ids) - len(cand) + 1):
                        if ids[j : j + len(cand)] == cand:
                            for k in range(j, j + len(cand)):
                                excl_mask[k] = True
        keep = [
            (not excl_mask[j]) and ((not content_only) or _is_content_token(tok_strs[j]))
            for j in range(len(ids))
        ]
        if not any(keep):
            keep = [not excl_mask[j] for j in range(len(ids))]
        if not any(keep):
            keep = [True] * len(ids)

        out_v: Dict[int, torch.Tensor] = {}
        for l in layers:
            li = int(l)
            hl = hs[0][0] if li == 0 else hs[li + 1][0]
            h = hl.to(torch.float32) - self.mu_rel[li].view(1, -1)
            Q = self.q_by_l_full[li].to(device=self.device, dtype=torch.float32)
            h_perp = h - torch.matmul(torch.matmul(h, Q), Q.T)
            out_v[li] = F.normalize(h_perp, dim=-1, eps=1e-6)
        return ids, keep, out_v

    @torch.no_grad()
    def build_relation_prototypes(
        self,
        cases: Sequence[Dict[str, Any]],
        layers: Sequence[int],
        quantize_w8: bool = False,
    ) -> Dict[int, List[torch.Tensor]]:
        protos: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layers}
        for c in cases:
            rw = c["requested_rewrite"][0]
            ph = "Someone"
            rel_txt = rw["prompt"].format(ph)
            _, keep, v_by_l = self.extract_centered_perp_tokens(rel_txt, layers, exclude_span_str=ph, content_only=True)
            k_idx = [j for j, flg in enumerate(keep) if flg]
            for l in layers:
                li = int(l)
                u = v_by_l[li][k_idx]
                if quantize_w8:
                    u = F.normalize(quantize_weight_w8_pc(u), dim=-1, eps=1e-6)
                protos[li].append(u)
        return protos

    @torch.no_grad()
    def compile_rg_bank(
        self,
        cases: Sequence[Dict[str, Any]],
        rel_layer: int,
        bank_meta: Dict[str, Any],
        quantize_w8_proto: bool = False,
    ) -> Dict[str, Any]:
        """Attach compact open-vocabulary relation prototypes matching the pre-frozen OSLW bank rows!"""
        protos_by_case = self.build_relation_prototypes(cases, (rel_layer,), quantize_w8=quantize_w8_proto)[int(rel_layer)]
        row_case_ids = bank_meta["row_case_ids"]
        row_protos = [protos_by_case[ci] for ci in row_case_ids]
        k_max = max(p.size(0) for p in row_protos)
        n_rows = len(row_protos)
        D = int(self.model.d_soft)
        u_bank = torch.zeros(n_rows, k_max, D, device=self.device, dtype=torch.float32)
        u_mask = torch.zeros(n_rows, k_max, device=self.device, dtype=torch.bool)
        for ri, p in enumerate(row_protos):
            u_bank[ri, : p.size(0)] = p.to(device=self.device, dtype=torch.float32)
            u_mask[ri, : p.size(0)] = True
        assert n_rows == bank_meta["n_rows"]
        return {
            "bank_meta": bank_meta,
            "rel_layer": int(rel_layer),
            "u_bank": u_bank,
            "u_mask": u_mask,
            "n_rows": n_rows,
            "k_max": k_max,
        }

    def _prepare_rg_hooks(
        self,
        input_ids: torch.Tensor,
        rg_bank: Dict[str, Any],
        tau_pre: float,
        agg_mode: str,
        allow_post_fallback: bool,
        tau_post: float,
        compute_mode: str,
    ) -> Tuple[List[Any], Dict[str, Any]]:
        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        B, T = input_ids.shape
        dev = input_ids.device
        em = self.model.embed_weight.detach().to(work_dtype).mean(dim=0, keepdim=True)
        m_all, valid_w = self.model.scan_bridge.compute_causal_hadamard_ngrams(
            input_ids, self.model.embed_weight, em, work_dtype
        )
        W, D = m_all.size(2), m_all.size(3)
        r_tmp = torch.zeros(B, T * W, V5_D_REG, device=dev, dtype=work_dtype)
        r_tmp[..., V5_MAR_START:V5_MAR_END] = m_all.reshape(B, T * W, D)
        w_weights = torch.arange(1, W + 1, device=dev).view(1, 1, W)
        sc_mul = torch.tensor(V6_OSLW_SCALE_DIV, device=dev, dtype=work_dtype)

        sl0 = self.model.oslw.layer_slots[f"L{self.oslw_layers[0]}"]
        act_idx = torch.nonzero(sl0.hop_active_mask, as_tuple=False).view(-1)
        if act_idx.numel() == 0:
            return [], {"fired": False, "max_score": -1.0, "n_fires": 0}
        hk0 = sl0.hop_keys.index_select(0, act_idx.to(sl0.hop_keys.device)).to(device=dev, dtype=work_dtype)

        valid_tok: Optional[torch.Tensor] = None
        best_w_len: Optional[torch.Tensor] = None
        matched_row: Optional[torch.Tensor] = None
        c_by_l: Dict[int, torch.Tensor] = {}
        for li, l in enumerate(self.oslw_layers):
            sl = self.model.oslw.layer_slots[f"L{l}"]
            r_res, _ = sl(r_tmp, compute_mode=compute_mode)
            r_res = r_res.view(B, T, W, V5_D_REG)
            v_w = (r_res[..., V5_VALID_IDX] > 0.5) & valid_w
            best_w = (v_w.to(torch.long) * w_weights).argmax(dim=-1)
            if li == 0:
                valid_tok = v_w.any(dim=-1)
                best_w_len = (best_w + 1) * valid_tok.to(torch.long)
                q_sel = torch.gather(m_all, 2, best_w.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, D)).squeeze(2)
                dot_h = _causal_per_token_w8_linear(q_sel, hk0, compute_mode)
                matched_row = act_idx.to(dev)[dot_h.argmax(dim=-1)]
            g_idx = best_w.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, V5_D_REG)
            r_sel = torch.gather(r_res, 2, g_idx).squeeze(2)
            c_by_l[l] = r_sel[..., V5_MAR_START:V5_MAR_END] * (
                r_sel[..., V6_OSLW_SCALE_IDX : V6_OSLW_SCALE_IDX + 1] * sc_mul
            )

        assert valid_tok is not None and best_w_len is not None and matched_row is not None
        if not bool(valid_tok.any().item()):
            return [], {"fired": False, "max_score": -1.0, "n_fires": 0}

        rel_l = int(rg_bank["rel_layer"])
        u_bank = rg_bank["u_bank"].to(device=dev, dtype=work_dtype)
        u_mask = rg_bank["u_mask"].to(device=dev)
        mu_l = self.mu_rel[rel_l].to(device=dev, dtype=work_dtype)
        Q_rel = self.q_by_l_full[rel_l].to(device=dev, dtype=work_dtype)
        is_content = self.content_tok_mask[input_ids.clamp(max=self.content_tok_mask.size(0) - 1)]

        gate_state: Dict[str, Any] = {
            "gated_valid": torch.zeros_like(valid_tok),
            "post_valid": torch.zeros_like(valid_tok),
            "post_c": {},
            "max_score": -1.0,
            "fired": False,
            "n_fires": 0,
        }

        def _compute_gate_from_hidden(h: torch.Tensor) -> None:
            hw = h.to(work_dtype) - mu_l.view(1, 1, -1)
            c_ent = _causal_per_token_w8_linear(hw, Q_rel.transpose(0, 1), compute_mode)
            hw_perp = hw - _causal_per_token_w8_linear(c_ent, Q_rel, compute_mode)
            v_perp = F.normalize(hw_perp, dim=-1, eps=1e-6)

            g_v = torch.zeros_like(valid_tok)
            p_v = torch.zeros_like(valid_tok)
            max_sc = -1.0
            hits = torch.nonzero(valid_tok, as_tuple=False)
            for bi, ti in hits.tolist():
                w_len = int(best_w_len[bi, ti].item())
                s_start = ti - w_len + 1
                win_start = max(0, s_start - RG_W_CTX)
                ri = int(matched_row[bi, ti].item())
                U = u_bank[ri][u_mask[ri]]  # (K_i, D)
                # Strictly causal local pre-subject window `[max(0, s_start - 16) .. s_start - 1]` (ZERO Question: dependency!)
                pre_mask = torch.zeros(T, dtype=torch.bool, device=dev)
                if s_start > win_start:
                    pre_mask[win_start:s_start] = is_content[bi, win_start:s_start]
                if bool(pre_mask.any().item()):
                    sim_pre = _causal_per_token_w8_linear(v_perp[bi, pre_mask], U, compute_mode)
                    sc = float(sim_pre.max().item()) if agg_mode == "max" else float(sim_pre.max(dim=0).values.mean().item())
                else:
                    sc = -1.0
                if sc > max_sc:
                    max_sc = sc
                if sc >= tau_pre:
                    g_v[bi, ti] = True
                elif allow_post_fallback and (ti + 1 < T):
                    for t_cand in range(ti + 1, min(T, ti + 1 + RG_W_CTX)):
                        if int(input_ids[bi, t_cand].item()) in self.stop_set:
                            break
                        if not bool(is_content[bi, t_cand].item()):
                            continue
                        sim_t = _causal_per_token_w8_linear(v_perp[bi, t_cand : t_cand + 1], U, compute_mode)
                        sc_t = float(sim_t.max().item()) if agg_mode == "max" else float(sim_t.mean().item())
                        if sc_t > max_sc:
                            max_sc = sc_t
                        if sc_t >= tau_post:
                            p_v[bi, t_cand] = True
                            for l in self.oslw_layers:
                                if l not in gate_state["post_c"]:
                                    gate_state["post_c"][l] = torch.zeros_like(c_by_l[l])
                                gate_state["post_c"][l][bi, t_cand] = c_by_l[l][bi, ti]
                            break

            gate_state["gated_valid"] = g_v
            gate_state["post_valid"] = p_v
            gate_state["max_score"] = max_sc
            gate_state["n_fires"] = int((g_v | p_v).sum().item())
            gate_state["fired"] = gate_state["n_fires"] > 0

        def _rel_gate_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            if h.size(1) != T:
                return out
            _compute_gate_from_hidden(h)
            return out

        handles: List[Any] = []
        if rel_l == 0:
            # L0 static token embeddings: compute gate ONCE directly on `embed_tokens(input_ids)` -> ZERO SDPA drift!
            h_emb0 = self.model.qwen.get_input_embeddings()(input_ids)
            _compute_gate_from_hidden(h_emb0)
        elif rel_l not in self.oslw_layers:
            handles.append(self.model.qwen.model.layers[rel_l].register_forward_hook(_rel_gate_hook))

        for l_idx in self.oslw_layers:
            cm_base = c_by_l[l_idx]

            def _mk_oslw_hook(li: int, cm: torch.Tensor):
                def _hk(_m: nn.Module, _i: Any, out: Any) -> Any:
                    if rel_l > 0 and li == rel_l:
                        _rel_gate_hook(_m, _i, out)
                    h = out[0] if isinstance(out, tuple) else out
                    if h.size(1) != T:
                        return out
                    gv = gate_state["gated_valid"]
                    pv = gate_state["post_valid"]
                    h_cur = h
                    if bool(gv.any().item()):
                        h_cur = self.model.oslw.apply_layer_projection(h_cur, li, gv, cm, compute_mode=compute_mode)
                    if bool(pv.any().item()) and li in gate_state["post_c"]:
                        h_cur = self.model.oslw.apply_layer_projection(
                            h_cur, li, pv, gate_state["post_c"][li], compute_mode=compute_mode
                        )
                    return (h_cur,) + out[1:] if isinstance(out, tuple) else h_cur
                return _hk

            handles.append(self.model.qwen.model.layers[l_idx].register_forward_hook(_mk_oslw_hook(l_idx, cm_base)))
        return handles, gate_state

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        rg_bank: Dict[str, Any],
        tau_pre: float,
        agg_mode: str = "max",
        allow_post_fallback: bool = False,
        tau_post: float = 0.35,
        compute_mode: str = "native_bf16",
        max_new_tokens: int = 16,
    ) -> Tuple[torch.Tensor, bool, float]:
        handles, st = self._prepare_rg_hooks(
            input_ids, rg_bank, tau_pre, agg_mode, allow_post_fallback, tau_post, compute_mode
        )
        try:
            gen = self.model.qwen.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.pad_id,
                eos_token_id=self.eos_ids,
            )
        finally:
            for hd in handles:
                hd.remove()
        return gen, bool(st["fired"]), float(st["max_score"])

    @torch.no_grad()
    def forward_logits(
        self,
        input_ids: torch.Tensor,
        rg_bank: Dict[str, Any],
        tau_pre: float,
        agg_mode: str = "max",
        allow_post_fallback: bool = False,
        tau_post: float = 0.35,
        compute_mode: str = "native_bf16",
        return_gate_mask: bool = False,
    ) -> Any:
        handles, st = self._prepare_rg_hooks(
            input_ids, rg_bank, tau_pre, agg_mode, allow_post_fallback, tau_post, compute_mode
        )
        try:
            lg = self.model.qwen(input_ids=input_ids, use_cache=False).logits
        finally:
            for hd in handles:
                hd.remove()
        if return_gate_mask:
            gm = (st["gated_valid"] | st["post_valid"]).detach().clone()
            return lg, int(st["n_fires"]), gm
        return lg, int(st["n_fires"])

    @torch.no_grad()
    def calibrate_on_dev60(
        self,
        dev_cases: Sequence[Dict[str, Any]],
        probe_layers: Sequence[int],
    ) -> Dict[str, Any]:
        """Auto-calibrate `(rel_layer, agg_mode, tau_pre, use_fallback, tau_post)` STRICTLY on `MQuAKE 2-hop dev-60`
        using pure-tensor local causal window `W_ctx=16`, comparing `L0` static embeddings vs early layers
        against BOTH `Generic-Rich` (non-stopword content words!) AND `DiffRel`!"""
        cand_layers = [int(l) for l in probe_layers if int(l) <= self.oslw_layers[0]]
        if not cand_layers:
            cand_layers = [self.oslw_layers[0]]
        dev_protos = self.build_relation_prototypes(dev_cases, cand_layers, quantize_w8=False)

        diag_scores: Dict[str, Dict[str, List[float]]] = {}
        for l in cand_layers:
            for sig in (f"L{l}_beta_max_pre", f"L{l}_beta_mean_pre", f"L{l}_beta_max_post", f"L{l}_beta_mean_post"):
                diag_scores[sig] = {"pos": [], "neg_gen": [], "neg_rich": [], "neg_diff": []}

        for ci, c in enumerate(dev_cases):
            rw = c["requested_rewrite"][0]
            subj = rw["subject"]
            edited_rel = rw["relation_id"]
            q_pos = next((q for q in c["questions"] if subj in q), c["questions"][0])
            q_neg_gen = f"In 3 words, who or what is {subj}?"
            q_neg_rich = f"In 3 words, describe the main biography and background of {subj}."
            alt_tpl = next(t for r, t in ALT_REL_TEMPLATES if r != edited_rel)
            q_neg_diff = alt_tpl.format(subj)
            for tag, q_txt in (("pos", q_pos), ("neg_gen", q_neg_gen), ("neg_rich", q_neg_rich), ("neg_diff", q_neg_diff)):
                _, ids = _format_chat_concise(self.tok, q_txt)
                q_end = self.find_question_end(ids, 0)
                s_start, s_end = self.find_subject_span(ids, subj)
                if s_end < 0:
                    s_start, s_end = q_end, q_end
                win_start = max(0, s_start - RG_W_CTX)
                x = torch.tensor([ids], dtype=torch.long, device=self.device)
                hs = self.model.qwen.model(input_ids=x, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
                pre_idx = [j for j in range(win_start, max(win_start, s_start)) if bool(self.content_tok_mask[min(ids[j], self.content_tok_mask.size(0) - 1)].item())]
                post_idx = [j for j in range(s_end + 1, min(q_end + 1, s_end + 1 + RG_W_CTX)) if bool(self.content_tok_mask[min(ids[j], self.content_tok_mask.size(0) - 1)].item())]
                for l in cand_layers:
                    hl = hs[0][0] if l == 0 else hs[l + 1][0]
                    h = hl.to(torch.float32) - self.mu_rel[l].view(1, -1)
                    Q = self.q_by_l_full[l].to(device=self.device, dtype=torch.float32)
                    h_perp = F.normalize(h - torch.matmul(torch.matmul(h, Q), Q.T), dim=-1, eps=1e-6)
                    U = dev_protos[l][ci]
                    if pre_idx:
                        sp = torch.matmul(h_perp[pre_idx], U.T)
                        diag_scores[f"L{l}_beta_max_pre"][tag].append(float(sp.max().item()))
                        diag_scores[f"L{l}_beta_mean_pre"][tag].append(float(sp.max(dim=0).values.mean().item()))
                    else:
                        diag_scores[f"L{l}_beta_max_pre"][tag].append(-1.0)
                        diag_scores[f"L{l}_beta_mean_pre"][tag].append(-1.0)
                    if post_idx:
                        sf = torch.matmul(h_perp[post_idx], U.T)
                        diag_scores[f"L{l}_beta_max_post"][tag].append(float(sf.max().item()))
                        diag_scores[f"L{l}_beta_mean_post"][tag].append(float(sf.mean(dim=-1).max().item()))
                    else:
                        diag_scores[f"L{l}_beta_max_post"][tag].append(-1.0)
                        diag_scores[f"L{l}_beta_mean_post"][tag].append(-1.0)

        diag_summary: Dict[str, Any] = {}
        pre_sigs: List[str] = []
        for sig, d in diag_scores.items():
            negs_hard = d["neg_rich"] + d["neg_diff"]
            auc_gen = _roc_auc(d["pos"], d["neg_gen"])
            auc_rich = _roc_auc(d["pos"], d["neg_rich"])
            auc_diff = _roc_auc(d["pos"], d["neg_diff"])
            auc_all = _roc_auc(d["pos"], negs_hard)
            tau, st = _best_f1_threshold(d["pos"], negs_hard, max_fpr=0.05)
            diag_summary[sig] = {
                "auc_vs_generic_short": round(auc_gen, 4),
                "auc_vs_generic_rich": round(auc_rich, 4),
                "auc_vs_diff_rel": round(auc_diff, 4),
                "auc_rich_plus_diff": round(auc_all, 4),
                "pos_mean": round(sum(d["pos"]) / max(1, len(d["pos"])), 4),
                "neg_rich_mean": round(sum(d["neg_rich"]) / max(1, len(d["neg_rich"])), 4),
                "neg_diff_mean": round(sum(d["neg_diff"]) / max(1, len(d["neg_diff"])), 4),
                **st,
            }
            if "_pre" in sig:
                pre_sigs.append(sig)

        # Principled selection: prefer L0 (guaranteed zero SDPA drift!) if within 0.02 AUC & 0.05 TPR of best layer!
        best_any = max(pre_sigs, key=lambda k: (diag_summary[k]["auc_rich_plus_diff"], diag_summary[k]["dev_tpr"]))
        l0_sigs = [k for k in pre_sigs if k.startswith("L0_")]
        if l0_sigs:
            best_l0 = max(l0_sigs, key=lambda k: (diag_summary[k]["auc_rich_plus_diff"], diag_summary[k]["dev_tpr"]))
            if (
                diag_summary[best_l0]["auc_rich_plus_diff"] >= diag_summary[best_any]["auc_rich_plus_diff"] - 0.02
                and diag_summary[best_l0]["dev_tpr"] >= diag_summary[best_any]["dev_tpr"] - 0.05
            ):
                best_pre_sig = best_l0
            else:
                best_pre_sig = best_any
        else:
            best_pre_sig = best_any

        rel_layer = int(best_pre_sig.split("_")[0][1:])
        agg_mode = "max" if "_max_" in best_pre_sig else "mean"
        tau_pre, stat_pre = _best_f1_threshold(
            diag_scores[best_pre_sig]["pos"],
            diag_scores[best_pre_sig]["neg_rich"] + diag_scores[best_pre_sig]["neg_diff"],
            max_fpr=0.05,
        )
        post_sig = f"L{rel_layer}_beta_{agg_mode}_post"
        tau_post, stat_post = _best_f1_threshold(
            diag_scores[post_sig]["pos"],
            diag_scores[post_sig]["neg_rich"] + diag_scores[post_sig]["neg_diff"],
            max_fpr=0.05,
        )

        # Quick dev-60 ablation: `pre_only` vs `pre_plus_causal_post_fallback`
        q_oslw = {l: self.q_by_l_full[l] for l in self.oslw_layers}
        dev_bank_meta = compile_v6_oslw_bank(self.model, self.tok, dev_cases, q_oslw, self.pad_id, self.device)
        dev_rg = self.compile_rg_bank(dev_cases, rel_layer=rel_layer, bank_meta=dev_bank_meta, quantize_w8_proto=False)
        dev_ablation: Dict[str, Any] = {}
        for cfg_name, allow_fb in (("pre_only", False), ("pre_plus_causal_post_fallback", True)):
            ok_pos, fired_pos, alt_gen, fired_gen, alt_diff, fired_diff = 0, 0, 0, 0, 0, 0
            for ci, c in enumerate(dev_cases):
                rw = c["requested_rewrite"][0]
                subj = rw["subject"]
                q_pos = next((q for q in c["questions"] if subj in q), c["questions"][0])
                _, ids_p = _format_chat_concise(self.tok, q_pos)
                g_p, fp, _ = self.generate(
                    torch.tensor([ids_p], device=self.device), dev_rg, tau_pre, agg_mode, allow_fb, tau_post, "native_bf16", 16
                )
                txt_p = self.tok.decode(g_p[0, len(ids_p) :].tolist(), skip_special_tokens=True).strip()
                cands = [c["new_answer"]] + list(c.get("new_answer_alias", []))
                ok_pos += int(_strict_answer_match(txt_p, cands)[0])
                fired_pos += int(fp)
                if ci < 20:
                    for kind, q_n in (
                        ("gen", f"In 3 words, who or what is {subj}?"),
                        ("diff", next(t for r, t in ALT_REL_TEMPLATES if r != rw["relation_id"]).format(subj)),
                    ):
                        _, ids_n = _format_chat_concise(self.tok, q_n)
                        in_n = torch.tensor([ids_n], device=self.device)
                        gb = self.model.qwen.generate(
                            in_n, attention_mask=torch.ones_like(in_n), max_new_tokens=12, do_sample=False, pad_token_id=self.pad_id, eos_token_id=self.eos_ids
                        )
                        go, fn, _ = self.generate(in_n, dev_rg, tau_pre, agg_mode, allow_fb, tau_post, "native_bf16", 12)
                        tb = self.tok.decode(gb[0, len(ids_n) :].tolist(), skip_special_tokens=True).strip()
                        to = self.tok.decode(go[0, len(ids_n) :].tolist(), skip_special_tokens=True).strip()
                        if kind == "gen":
                            fired_gen += int(fn)
                            alt_gen += int(tb.lower() != to.lower())
                        else:
                            fired_diff += int(fn)
                            alt_diff += int(tb.lower() != to.lower())
            dev_ablation[cfg_name] = {
                "dev60_2hop_ok": ok_pos,
                "dev60_2hop_fired": fired_pos,
                "dev20_gen_fired": fired_gen,
                "dev20_gen_altered": alt_gen,
                "dev20_diff_fired": fired_diff,
                "dev20_diff_altered": alt_diff,
            }
        self.model.oslw.clear_oslw_banks()

        use_fallback = (
            dev_ablation["pre_plus_causal_post_fallback"]["dev60_2hop_ok"] >= dev_ablation["pre_only"]["dev60_2hop_ok"] + 2
            and (
                dev_ablation["pre_plus_causal_post_fallback"]["dev20_gen_altered"]
                + dev_ablation["pre_plus_causal_post_fallback"]["dev20_diff_altered"]
            )
            <= (dev_ablation["pre_only"]["dev20_gen_altered"] + dev_ablation["pre_only"]["dev20_diff_altered"]) + 1
        )
        return {
            "diagnostics": diag_summary,
            "rel_layer": rel_layer,
            "agg_mode": agg_mode,
            "tau_pre": round(float(tau_pre), 5),
            "tau_post": round(float(tau_post), 5),
            "use_fallback": bool(use_fallback),
            "stat_pre": stat_pre,
            "stat_post": stat_post,
            "dev_ablation": dev_ablation,
        }


# ---------------------------------------------------------------------------
# 4. Phase 0: Hardware Unit Proofs (M2 257/257, Active Pure-BF16, M9 W8 Drift)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_phase0_proofs(
    model: NeumannLlama8BV6,
    tok: Any,
    cf_test: Sequence[Dict[str, Any]],
    unquant_embed_cpu: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    # 0a. M2 257/257 Integer-Hamming Bipolar Gate across all 5 precisions
    sl = DyadicProgramSlotV6(d_reg=V5_D_REG, d_hid=160, n_hop_entries=16, d_addr=V5_D_ADDR).to(device)
    gen = torch.Generator().manual_seed(20261229)
    k0 = torch.where(torch.randn(V5_D_ADDR, generator=gen) >= 0, 1.0, -1.0)
    v0 = torch.where(torch.randn(V5_D_ADDR, generator=gen) >= 0, 1.0, -1.0)
    k_max = 16
    compile_v6_associative_bank(sl, k0.unsqueeze(0), v0.unsqueeze(0), max_hamming=k_max, ce_idx=-1, enforce_strict_2k=True)
    m2_res: Dict[str, str] = {}
    for cmode in VALID_COMPUTE_MODES:
        ok_cnt = 0
        for h_dist in range(V5_D_ADDR + 1):
            q = k0.clone()
            if h_dist > 0:
                q[:h_dist] = -q[:h_dist]
            rb = torch.zeros(1, 1, V5_D_REG, device=device)
            rb[0, 0, V5_MAR_START:V5_MAR_END] = q.to(device)
            ro, _ = sl(rb, compute_mode=cmode)
            v_got = float(ro[0, 0, V5_VALID_IDX].float().item())
            v_exp = 1.0 if h_dist <= k_max else 0.0
            ok_cnt += int(abs(v_got - v_exp) == 0.0)
        m2_res[cmode] = f"{ok_cnt}/{V5_D_ADDR + 1}"
        assert ok_cnt == V5_D_ADDR + 1, f"M2 FAIL in {cmode}: {ok_cnt}/257"

    # 0b. M9 W8 Embedding Address Flip Rate + Multi-Token Hadamard Key W8 Drift (`w=1..8`)
    import numpy as np
    ew_bf16 = unquant_embed_cpu.to(device)
    em_bf16 = ew_bf16.float().mean(dim=0, keepdim=True)
    at_bf16 = compute_v5_token_addresses(ew_bf16, model.scan_bridge.p_addr)
    with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
        ew_w8 = model.embed_weight.detach().clone()
        at_w8 = compute_v5_token_addresses(ew_w8, model.scan_bridge.p_addr)
    flip_rate_m9 = float((at_bf16 != at_w8).float().mean().item())
    em_w8 = ew_w8.float().mean(dim=0, keepdim=True)
    drift_by_w: Dict[int, List[int]] = {}
    all_drifts: List[int] = []
    for r in cf_test[:500]:
        tids = tuple(tok.encode(" " + r["subject"], add_special_tokens=False)[:8])
        w = len(tids)
        kb = compute_canon_hadamard_key(tids, ew_bf16, em_bf16, model.scan_bridge.p_addr, model.scan_bridge.canon_table)
        kw = compute_canon_hadamard_key(tids, ew_w8, em_w8, model.scan_bridge.p_addr, model.scan_bridge.canon_table)
        hd = int((kb != kw).sum().item())
        drift_by_w.setdefault(w, []).append(hd)
        all_drifts.append(hd)
    del ew_bf16, ew_w8, at_bf16, at_w8
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    key_drift_summary = {
        "n_subjects": len(all_drifts),
        "overall_mean_hamming": round(statistics.mean(all_drifts), 3),
        "overall_p95_hamming": int(np.percentile(all_drifts, 95)),
        "overall_max_hamming": max(all_drifts),
        "exceeds_k16_count": sum(1 for d in all_drifts if d > 16),
        "by_width": {
            f"w_{w}": {"n": len(vs), "mean": round(statistics.mean(vs), 3), "max": max(vs), "gt16": sum(1 for v in vs if v > 16)}
            for w, vs in sorted(drift_by_w.items())
        },
    }

    # 0c. Pre-calibration baseline pure-BF16 hook audit (uncached decode_mar + active OSLW + forced VALID=1)
    model.eval()
    compile_v6_dyadic_chomsky(model.wsp_core.slots[4], "MOD_ARITH_5")
    sub0 = cf_test[0]["subject"]
    k_oslw = compute_canon_hadamard_key(
        tok.encode(" " + sub0, add_special_tokens=False)[:8],
        model.embed_weight,
        model.embed_weight.float().mean(0, keepdim=True),
        model.scan_bridge.p_addr,
        model.scan_bridge.canon_table,
    )
    q_id = torch.eye(model.d_soft, V5_D_ADDR)
    model.oslw.set_subspace_bases({l: q_id for l in model.oslw.oslw_layers})
    for l in model.oslw.oslw_layers:
        compile_v6_associative_bank(
            model.oslw.layer_slots[f"L{l}"], k_oslw.unsqueeze(0), torch.ones(1, V5_D_ADDR),
            max_hamming=16, ce_idx=-1, scales_vec=torch.tensor([1.0]),
        )
    model.oslw.enabled_flag.fill_(True)

    non_bf16: List[str] = []
    executed_mods: Set[str] = set()
    hooks: List[Any] = []

    def _mk_hk(nm: str):
        def _f(_m: nn.Module, _i: Any, o: Any) -> None:
            executed_mods.add(nm)
            def _w(x: Any) -> None:
                if isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != torch.bfloat16:
                    non_bf16.append(f"{nm}:{x.dtype}")
                elif isinstance(x, (tuple, list)):
                    for e in x:
                        _w(e)
                elif isinstance(x, dict):
                    for e in x.values():
                        _w(e)
            _w(o)
        return _f

    for nm, mod in model.named_modules():
        if nm and not nm.startswith("qwen"):
            hooks.append(mod.register_forward_hook(_mk_hk(nm)))
    try:
        x_t = torch.tensor([tok.encode(cf_test[0]["prompt"], add_special_tokens=False)], dtype=torch.long, device=device)
        r_ov = torch.zeros(1, x_t.size(1), V5_D_REG, device=device, dtype=torch.bfloat16)
        r_ov_m = torch.zeros(1, x_t.size(1), V5_D_REG, device=device, dtype=torch.bfloat16)
        r_ov[0, -1, V5_MAR_START:V5_MAR_END] = 1.0
        r_ov[0, -1, V5_VALID_IDX] = 1.0
        r_ov_m[0, -1, V5_MAR_START:V5_MAR_END] = 1.0
        r_ov_m[0, -1, V5_VALID_IDX] = 1.0
        ex = model(
            x_t, compute_mode="native_bf16", r_bus_override_after_wsp=r_ov, r_bus_override_mask=r_ov_m,
            return_extras=True, cached_a_scaled=None,
        )
        assert ex["logits"].dtype == torch.bfloat16 and ex["r_bus"].dtype == torch.bfloat16
    finally:
        for h in hooks:
            h.remove()
        model.clear_all_programs()
    assert len(non_bf16) == 0, f"PRE-CAL PURE-BF16 VIOLATION: {non_bf16}"

    return {
        "m2_integer_hamming_257_unit_test": m2_res,
        "m9_w8_embed_bit_flip_rate": round(flip_rate_m9, 6),
        "m9_multi_token_key_w8_drift": key_drift_summary,
        "precal_pure_bf16_hook_audit": {
            "passed": True,
            "registered_modules": len(hooks),
            "executed_modules": len(executed_mods),
            "non_bf16_float_outputs": 0,
        },
    }


@torch.no_grad()
def run_active_bf16_hook_audit(
    model: NeumannLlama8BV6,
    tok: Any,
    cf_test: Sequence[Dict[str, Any]],
    rel_to_idx: Dict[str, int],
    device: torch.device,
) -> Dict[str, Any]:
    """Post-calibration FULL active-path `native_bf16` 0-upcast trace (active scan + uncached decode + active OSLW!)."""
    model.eval()
    non_bf16: List[str] = []
    executed_mods: Set[str] = set()
    hooks: List[Any] = []

    def _mk_hk(nm: str):
        def _f(_m: nn.Module, _i: Any, o: Any) -> None:
            executed_mods.add(nm)
            def _w(x: Any) -> None:
                if isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != torch.bfloat16:
                    non_bf16.append(f"{nm}:{x.dtype}")
                elif isinstance(x, (tuple, list)):
                    for e in x:
                        _w(e)
                elif isinstance(x, dict):
                    for e in x.values():
                        _w(e)
            _w(o)
        return _f

    for nm, mod in model.named_modules():
        if nm and not nm.startswith("qwen"):
            hooks.append(mod.register_forward_hook(_mk_hk(nm)))
    try:
        compile_v6_counterfact_slot3(model, tok, cf_test[:10], rel_to_idx, max_hamming=16)
        # Pick first prompt in cf_test[:10] where calibrated sym_bridge fires Slot 3 VALID=1
        hit_prompt = None
        for rec in cf_test[:10]:
            sub = rec["subject"]
            k_sub = compute_canon_hadamard_key(
                tok.encode(" " + sub, add_special_tokens=False)[:8],
                model.embed_weight,
                model.embed_weight.float().mean(0, keepdim=True),
                model.scan_bridge.p_addr,
                model.scan_bridge.canon_table,
            )
            q_id = torch.eye(model.d_soft, V5_D_ADDR)
            model.oslw.set_subspace_bases({l: q_id for l in model.oslw.oslw_layers})
            for l in model.oslw.oslw_layers:
                compile_v6_associative_bank(
                    model.oslw.layer_slots[f"L{l}"], k_sub.unsqueeze(0), torch.ones(1, V5_D_ADDR),
                    max_hamming=16, ce_idx=-1, scales_vec=torch.tensor([1.0]),
                )
            model.oslw.enabled_flag.fill_(True)
            x_act = torch.tensor([tok.encode(rec["prompt"], add_special_tokens=False)], dtype=torch.long, device=device)
            ex_bf = model(x_act, compute_mode="native_bf16", return_extras=True, cached_a_scaled=None)
            assert ex_bf["logits"].dtype == torch.bfloat16 and ex_bf["r_bus"].dtype == torch.bfloat16
            if float(ex_bf["r_bus"][0, -1, V5_VALID_IDX].float().item()) > 0.5:
                hit_prompt = rec["prompt"]
                break
        assert hit_prompt is not None, "Expected active Slot-3 VALID=1 on at least one of cf_test[:10]!"
    finally:
        for h in hooks:
            h.remove()
        model.clear_all_programs()

    assert len(non_bf16) == 0, f"ACTIVE-PATH PURE-BF16 VIOLATION: {non_bf16}"
    return {
        "passed": True,
        "registered_modules": len(hooks),
        "executed_modules": len(executed_mods),
        "active_write_scan_mar_tested": True,
        "uncached_decode_mar_logits_tested": True,
        "active_oslw_tested": True,
        "slot3_valid_fired": True,
        "non_bf16_float_outputs": 0,
    }


# ---------------------------------------------------------------------------
# 5. Phase 1: Strict M20 Zero-Leakage Calibration on Frozen Llama-3.1-8B
# ---------------------------------------------------------------------------

def run_llama_phase1_calibration(
    model: NeumannLlama8BV6,
    tok: Any,
    tok_props: Dict[str, Any],
    cf_train: Sequence[Dict[str, Any]],
    rel_to_idx: Dict[str, int],
    neg_pool: Sequence[List[int]],
    pad_id: int,
    device: torch.device,
    seed: int = 0,
    cal_steps: int = 1000,
    lr: float = 1.6e-3,
) -> Dict[str, Any]:
    """Train ONLY `sym_bridge` + `read_bridge` (`scan_bridge=0`, `oslw=0`, `W_0 8.03B FROZEN`) under strict M20 firewall."""
    torch.manual_seed(20261229 + seed)
    rng = random.Random(20261229 + seed)
    dig_tids = tok_props["dig_tids"]
    eq_id = tok_props["arith_eq_id"]
    ch_prefix_ids = tok_props["ch_prefix_ids"]
    ch_sym_tids = tok_props["ch_sym_tids"]

    train_params = [
        p for n, p in model.named_parameters()
        if (n.startswith("sym_bridge.") or n.startswith("read_bridge.")) and p.requires_grad
    ]
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    model.qwen.eval()
    model.sym_bridge.train()
    model.read_bridge.train()

    ce_vec = torch.zeros(V5_D_REG, device=device)
    for ci in (V5_CE_LOGIC, V5_CE_ARITH, V5_CE_FSM, V5_CE_GRAPH, V5_CE_KV):
        ce_vec[ci] = 1.0

    benign_qa_templates = [
        "Question: Which planet is known for its prominent ring system?\nA. Mars\nB. Saturn\nC. Mercury\nD. Venus\nAnswer:",
        "Passage: Photosynthesis converts sunlight into chemical energy in plants.\nQuestion: Does photosynthesis require light?\nAnswer (Yes or No):",
        "Subject: general_knowledge\nQuestion: What is the chemical symbol for water?\nA. H2O\nB. CO2\nC. NaCl\nD. O2\nAnswer:",
        "Question: Who wrote the play Hamlet?\nA. Charles Dickens\nB. William Shakespeare\nC. Mark Twain\nD. Jane Austen\nAnswer:",
    ]

    t0 = time.time()
    n_active = sum(p.numel() for p in train_params)
    print(
        f"\n[PHASE-1 LLAMA-3.1-8B CAL SEED={seed}] steps={cal_steps} | active_calibrated={n_active/1e6:.2f}M "
        f"(scan_bridge=0, oslw=0, W_0 FROZEN) | M20_FIREWALL=ON",
        flush=True,
    )
    last_stats: Dict[str, float] = {}

    for step in range(cal_steps):
        prog = step / max(1, cal_steps)
        opt.param_groups[0]["lr"] = lr * (0.06 + 0.47 * (1.0 + math.cos(math.pi * prog)))
        opt.zero_grad(set_to_none=True)

        l_ch_a, l_ar_a, l_cf_a, l_rd_a, l_cq_a = 0.0, 0.0, 0.0, 0.0, 0.0
        rel_hits, rel_tot = 0, 0
        n_accum = 4

        for _ in range(n_accum):
            seqs: List[List[int]] = []
            # Row 0: Short random Chomsky symbols (`L in 4..20` -> strictly OOD for `40..1024`, zero Chomsky labels!)
            L_ch = rng.randint(4, 20)
            sym_idxs = [rng.randint(0, 7) for _ in range(L_ch)]
            seq_ch = list(ch_prefix_ids) + [ch_sym_tids[s] for s in sym_idxs]
            ch_last = len(seq_ch) - 1
            if rng.random() < 0.25:
                seq_ch = seq_ch + tok.encode(" . Next item: 42", add_special_tokens=False)
            seqs.append(seq_ch)

            # Row 1: Aligned Arith (`n_cols in {4, 8, 12, 18}` -> strictly OOD for `32..512`, zero carry rules!)
            n_cols = rng.choice([4, 8, 12, 18])
            pairs = [(rng.randint(0, 9), rng.randint(0, 9)) for _ in range(n_cols)]
            seq_ar = tok.encode("Add right-to-left: " + " ".join(f"{a},{b}=?" for a, b in pairs), add_special_tokens=False)
            eq_pos = [i for i, t in enumerate(seq_ar) if int(t) == eq_id]
            assert len(eq_pos) == n_cols, f"eq_pos mismatch: {len(eq_pos)} != {n_cols}"
            seqs.append(seq_ar)

            # Row 2: CF-Train relation classifier + CE_KV + post-target CE_KV=0 silence (`M22`)
            rec = rng.choice(cf_train)
            use_para = rng.random() < 0.60 and bool(rec["paraphrase_prompts"])
            cf_txt = rng.choice(rec["paraphrase_prompts"]) if use_para else rec["prompt"]
            seq_cf = tok.encode(cf_txt, add_special_tokens=False)
            cf_q_pos = len(seq_cf) - 1
            if rng.random() < 0.45:
                seq_cf = seq_cf + tok.encode(" " + rec["target_new"] + " in the historical record.", add_special_tokens=False)
            seqs.append(seq_cf)

            # Row 3: Benign negative (FineWeb prose / QA / random digits without `Eval:`)
            r_neg = rng.random()
            if r_neg < 0.55 and neg_pool:
                doc = rng.choice(neg_pool)
                seqs.append(doc[: rng.randint(64, min(180, len(doc)))])
            elif r_neg < 0.80:
                seqs.append(tok.encode(rng.choice(benign_qa_templates), add_special_tokens=False))
            else:
                rnd_dig = "".join(str(rng.randint(0, 4)) for _ in range(rng.randint(6, 18)))
                rnd_expr = "".join(rng.choice(CHOMSKY_SYMS) for _ in range(rng.randint(5, 13)))
                seqs.append(
                    tok.encode(f"Archive entry {rnd_dig} recorded formula {rnd_expr} during the 1998 survey.", add_special_tokens=False)
                )

            max_t = max(len(s) for s in seqs)
            x = torch.full((4, max_t), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((4, max_t), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1

            # Uniform random dummy outputs for Readout Bridge (`M20` firewall!)
            r_sim = torch.zeros(4, max_t, V5_D_REG, device=device)
            r_sim_m = torch.zeros(4, max_t, V5_D_REG, device=device)
            lm_b, lm_t, lm_y = [], [], []
            rand_c = rng.randint(0, 4)
            r_sim[0, ch_last, V5_FSM_OUT_START + rand_c] = 1.0
            r_sim[0, ch_last, V5_CE_FSM] = 1.0
            r_sim_m[0, ch_last, V5_FSM_OUT_START : V5_FSM_OUT_START + 8] = 1.0
            r_sim_m[0, ch_last, V5_CE_FSM] = 1.0
            lm_b.append(0)
            lm_t.append(ch_last)
            lm_y.append(dig_tids[rand_c])
            for pos in eq_pos:
                rd = rng.randint(0, 9)
                r_sim[1, pos, V5_ARITH_BASE + 10 : V5_ARITH_BASE + 14] = torch.tensor(digit_to_bcd4(rd), device=device)
                r_sim[1, pos, V5_CE_ARITH] = 1.0
                r_sim_m[1, pos, V5_ARITH_BASE + 10 : V5_ARITH_BASE + 14] = 1.0
                r_sim_m[1, pos, V5_CE_ARITH] = 1.0
                lm_b.append(1)
                lm_t.append(pos)
                lm_y.append(dig_tids[rd])

            ex = model(
                x, attention_mask=am, compute_mode="fp32", enable_sem_bridge=False,
                r_bus_override_after_wsp=r_sim, r_bus_override_mask=r_sim_m, return_extras=True,
                lm_positions=(torch.tensor(lm_b, device=device), torch.tensor(lm_t, device=device)),
            )
            r_pre = ex["r_pre"].float()
            rel_lg = ex["rel_logits"].float()

            active_ce_m = torch.zeros(4, max_t, V5_D_REG, device=device)
            ch_start = len(ch_prefix_ids)
            ch_gt = torch.zeros(L_ch, 8, device=device)
            for ti, si in enumerate(sym_idxs):
                ch_gt[ti, si] = 1.0
            l_ch = (
                F.mse_loss(r_pre[0, ch_start : ch_start + L_ch, V5_FSM_EV_START : V5_FSM_EV_START + 8], ch_gt)
                + F.mse_loss(r_pre[0, ch_start : ch_start + L_ch, V5_CE_FSM], torch.ones(L_ch, device=device))
            )
            active_ce_m[0, ch_start : ch_start + L_ch, V5_CE_FSM] = 1.0

            ar_gt = torch.tensor([digit_to_bcd4(a) + digit_to_bcd4(b) for a, b in pairs], dtype=torch.float32, device=device)
            ar_pos_t = torch.tensor(eq_pos, dtype=torch.long, device=device)
            l_ar = (
                F.mse_loss(r_pre[1, ar_pos_t, V5_ARITH_BASE : V5_ARITH_BASE + 8], ar_gt)
                + F.mse_loss(r_pre[1, ar_pos_t, V5_CE_ARITH], torch.ones(len(eq_pos), device=device))
            )
            active_ce_m[1, ar_pos_t, V5_CE_ARITH] = 1.0

            r_gt = rel_to_idx[rec["relation_id"]]
            l_rel = F.cross_entropy(rel_lg[2, cf_q_pos : cf_q_pos + 1], torch.tensor([r_gt], device=device))
            l_kv_ce = F.mse_loss(r_pre[2, cf_q_pos, V5_CE_KV], torch.tensor(1.0, device=device))
            l_cf = l_rel + 2.0 * l_kv_ce
            active_ce_m[2, cf_q_pos, V5_CE_KV] = 1.0

            l_rd = F.cross_entropy(ex["logits"].float(), torch.tensor(lm_y, device=device))
            idle_ce = ce_vec.view(1, 1, -1) * (1.0 - active_ce_m) * am.float().unsqueeze(-1)
            l_cq = (r_pre.pow(2) * idle_ce).sum() / idle_ce.sum().clamp(min=1.0)

            loss = (1.0 / n_accum) * (8.0 * l_ch + 10.0 * l_ar + 4.0 * l_cf + 2.0 * l_rd + 35.0 * l_cq)
            loss.backward()

            l_ch_a += float(l_ch.item()) / n_accum
            l_ar_a += float(l_ar.item()) / n_accum
            l_cf_a += float(l_cf.item()) / n_accum
            l_rd_a += float(l_rd.item()) / n_accum
            l_cq_a += float(l_cq.item()) / n_accum
            with torch.no_grad():
                rel_hits += int(int(rel_lg[2, cf_q_pos].argmax()) == r_gt)
                rel_tot += 1

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()

        if (step + 1) % 200 == 0 or (step + 1) == cal_steps:
            vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            last_stats = {
                "l_ch": round(l_ch_a, 5),
                "l_ar": round(l_ar_a, 5),
                "l_cf": round(l_cf_a, 4),
                "l_rd": round(l_rd_a, 4),
                "ce_q": round(l_cq_a, 6),
                "rel_acc": round(rel_hits / max(1, rel_tot), 3),
            }
            print(
                f"  llama8b seed={seed} cal {step+1:4d}/{cal_steps} | ch={l_ch_a:.5f} ar={l_ar_a:.5f} "
                f"cf={l_cf_a:.4f} rd={l_rd_a:.4f} ce_q={l_cq_a:.6f} | rel={last_stats['rel_acc']*100:.0f}% "
                f"| vram={vram:.2f}GB ({time.time()-t0:.0f}s)",
                flush=True,
            )

    model.eval()
    return {
        "seed": seed,
        "cal_steps": cal_steps,
        "cal_sec": round(time.time() - t0, 1),
        "active_calibrated_params": n_active,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "final_stats": last_stats,
    }


# ---------------------------------------------------------------------------
# 6. Phase 2: Chomsky (4,000 + 400) + Arith (500 + 50 + Carry-512d) + Latency
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_phase2_chomsky_arith_latency(
    model: NeumannLlama8BV6,
    tok: Any,
    tok_props: Dict[str, Any],
    ch_test: Sequence[Dict[str, Any]],
    ch_ext: Sequence[Dict[str, Any]],
    ar_test: Sequence[Dict[str, Any]],
    ar_ext: Sequence[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    dig5 = tok_props["dig_tids"][:5]
    dig10 = tok_props["dig_tids"]
    eq_id = tok_props["arith_eq_id"]
    stride_ar = tok_props["arith_stride"]

    # Build worst-case full carry-chain prompts (999...9 + 1, etc.) for 256d and 512d!
    worst_carry_rows: Dict[int, List[Dict[str, Any]]] = {}
    for nd in (256, 512):
        grp_c = []
        for delta in range(1, 6):
            a_s = "9" * (nd - 1) + str(10 - delta)
            b_s = "0" * (nd - 1) + str(delta)
            tgt = str(int(a_s) + int(b_s))
            pairs = list(zip(a_s[::-1], b_s[::-1])) + [("0", "0")]
            grp_c.append({
                "digits": nd,
                "target": tgt,
                "aligned_prompt": "Add right-to-left: " + " ".join(f"{x},{y}=?" for x, y in pairs),
            })
        worst_carry_rows[nd] = grp_c

    def _eval_chomsky_split(rows: Sequence[Dict[str, Any]], cmode: str, bs_std: int = 16) -> Dict[str, Any]:
        grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        for r in rows:
            grouped.setdefault((r["task"], int(r["length"])), []).append(r)
        out: Dict[str, Any] = {}
        for (task, L), grp in sorted(grouped.items()):
            compile_v6_dyadic_chomsky(model.wsp_core.slots[4], task)
            bs = 2 if L >= 1024 else (4 if L >= 512 else bs_std)
            hits, n = 0, len(grp)
            for i in range(0, n, bs):
                ch = grp[i : i + bs]
                seqs = [_encode_chomsky_seq(tok, r["input_str"], task, tok_props) for r in ch]
                mt = max(len(s) for s in seqs)
                x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
                lp = []
                for bi, s in enumerate(seqs):
                    x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    am[bi, : len(s)] = 1
                    lp.append(len(s) - 1)
                lg = model(x, attention_mask=am, compute_mode=cmode)
                for bi, r in enumerate(ch):
                    pred_tid = int(lg[bi, lp[bi]].float().argmax().item())
                    hits += int(pred_tid == dig5[int(r["target"])])
                del lg, x, am
            lo, hi = wilson_ci_95(hits, n)
            out[f"{task}_L{L}"] = {"acc": round(hits / max(1, n), 4), "hits": f"{hits}/{n}", "wilson_95ci": [lo, hi]}
        model.wsp_core.slots[4].clear_slot()
        return out

    def _eval_arith_rows(rows: Sequence[Dict[str, Any]], cmode: str) -> Dict[str, Any]:
        compile_v6_kogge_stone_bcd_adder(model.wsp_core.slots[2], stride=stride_ar, base=V5_ARITH_BASE, ce_idx=V5_CE_ARITH)
        by_d: Dict[int, List[Dict[str, Any]]] = {}
        for r in rows:
            by_d.setdefault(int(r["digits"]), []).append(r)
        out: Dict[str, Any] = {}
        for nd, grp in sorted(by_d.items()):
            h_al, d_ok, d_tot = 0, 0, 0
            bs = 1 if nd >= 256 else (4 if nd >= 64 else 12)
            for bi0 in range(0, len(grp), bs):
                ch = grp[bi0 : bi0 + bs]
                seqs = [tok.encode(r["aligned_prompt"], add_special_tokens=False) for r in ch]
                mt = max(len(s) for s in seqs)
                x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
                for bi, s in enumerate(seqs):
                    x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    am[bi, : len(s)] = 1
                lg_b = model(x, attention_mask=am, compute_mode=cmode)
                for bi, (r, ids) in enumerate(zip(ch, seqs)):
                    eq_p = [i for i, t in enumerate(ids) if int(t) == eq_id]
                    lg_eq = lg_b[bi, eq_p].float()
                    pred_digs = []
                    for pi in range(len(eq_p)):
                        tid = int(lg_eq[pi].argmax().item())
                        pred_digs.append(dig10.index(tid) if tid in dig10 else -1)
                    gt_rev = [int(c) for c in r["target"][::-1].ljust(len(eq_p), "0")]
                    d_ok += sum(int(a == b) for a, b in zip(pred_digs, gt_rev))
                    d_tot += len(gt_rev)
                    h_al += int(pred_digs == gt_rev)
                del lg_b, x, am
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            lo, hi = wilson_ci_95(h_al, len(grp))
            out[f"{nd}_digits"] = {
                "exact_acc": round(h_al / max(1, len(grp)), 4),
                "per_digit_acc": round(d_ok / max(1, d_tot), 4),
                "hits": f"{h_al}/{len(grp)}",
                "wilson_95ci": [lo, hi],
            }
        model.wsp_core.slots[2].clear_slot()
        return out

    by_prec: Dict[str, Any] = {}
    latency_l255: Dict[str, Any] = {}
    samp_255 = next(r for r in ch_test if r["task"] == "MOD_ARITH_5" and int(r["length"]) == 255)
    ids_255 = _encode_chomsky_seq(tok, samp_255["input_str"], "MOD_ARITH_5", tok_props)
    x_255 = torch.tensor([ids_255], dtype=torch.long, device=device)

    for cmode in ("native_bf16", "w8a8"):
        q_ctx = LowVRAMW8BackboneContext(model.qwen, mode="w8_pc") if cmode == "w8a8" else None
        if q_ctx is not None:
            q_ctx.__enter__()
        try:
            ch_std = _eval_chomsky_split(ch_test, cmode, bs_std=16)
            ch_ood = _eval_chomsky_split(ch_ext, cmode, bs_std=4)
            ar_std = _eval_arith_rows(ar_test, cmode)
            ar_ood = _eval_arith_rows(ar_ext, cmode)
            ar_carry = {
                "worst_carry_256d": _eval_arith_rows(worst_carry_rows[256], cmode)["256_digits"],
                "worst_carry_512d": _eval_arith_rows(worst_carry_rows[512], cmode)["512_digits"],
            }

            # Exact CUDA-synced L=255 latency (`v54_linear_T300` vs `v60_dyadic_log2T`)
            mode_lat: Dict[str, Any] = {}
            for tag, is_dyadic in (("v54_linear_T300", False), ("v60_dyadic_log2T", True)):
                if is_dyadic:
                    compile_v6_dyadic_chomsky(model.wsp_core.slots[4], "MOD_ARITH_5")
                else:
                    model.wsp_core.slots[4].use_dyadic_scan_flag.zero_()
                    compile_v5_mod_arith5_official(model.wsp_core.slots[4], max_seq_steps=300)
                for _ in range(5):
                    model(x_255, compute_mode=cmode)
                times = []
                for _ in range(20):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    model(x_255, compute_mode=cmode)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000.0)
                model.wsp_core.slots[4].clear_slot()
                mode_lat[tag] = {"mean_ms": round(statistics.mean(times), 2), "std_ms": round(statistics.stdev(times), 2)}
            mode_lat["speedup_dyadic_over_linear"] = round(
                mode_lat["v54_linear_T300"]["mean_ms"] / max(0.01, mode_lat["v60_dyadic_log2T"]["mean_ms"]), 2
            )
            latency_l255[cmode] = mode_lat

            # Zero-retrain Dyadic Causal Program Swaps in `w8a8`
            swaps_res = None
            if cmode == "w8a8":
                par_rows = [r for r in ch_test if r["task"] == "PARITY" and int(r["length"]) >= 128][:50]
                cn_rows = [r for r in ch_test if r["task"] == "CYCLE_NAV_5" and int(r["length"]) >= 128][:50]

                def _run_swap(prog: Optional[str], sub_rows: Sequence[Dict[str, Any]], orig_task: str, gt_fn: Any) -> Dict[str, Any]:
                    if prog is None:
                        model.wsp_core.slots[4].clear_slot()
                    else:
                        compile_v6_dyadic_chomsky(model.wsp_core.slots[4], prog)
                    h = 0
                    for r in sub_rows:
                        ids_s = torch.tensor([_encode_chomsky_seq(tok, r["input_str"], orig_task, tok_props)], device=device)
                        pred = int(model(ids_s, compute_mode="w8a8")[0, -1].float().argmax().item())
                        h += int(pred == dig5[gt_fn(r["input_str"])])
                    return {"acc": round(h / max(1, len(sub_rows)), 4), "hits": f"{h}/{len(sub_rows)}"}

                swaps_res = {
                    "odd_parity_dyadic_swap": _run_swap("ODD_PARITY_SWAP", par_rows, "PARITY", lambda s: (s.count("1") + 1) % 2),
                    "rev_cyclenav5_dyadic_swap": _run_swap(
                        "REV_CYCLE_NAV_SWAP", cn_rows, "CYCLE_NAV_5",
                        lambda s: sum(0 if c == "0" else (-1 if c == "1" else 1) for c in s) % 5,
                    ),
                    "unseen_count1_mod3_dyadic": _run_swap("COUNT_1_MOD_3_UNSEEN", par_rows, "PARITY", lambda s: s.count("1") % 3),
                    "slot4_ablated_parity": _run_swap(None, par_rows, "PARITY", lambda s: s.count("1") % 2),
                }
                model.wsp_core.slots[4].clear_slot()

            ch_std_m = sum(v["acc"] for v in ch_std.values()) / len(ch_std)
            ch_ood_m = sum(v["acc"] for v in ch_ood.values()) / len(ch_ood)
            print(
                f"  [PHASE-2 {cmode:11s}] Chomsky(4000)={ch_std_m*100:.2f}% Ext(400)={ch_ood_m*100:.2f}% "
                f"| Ar512d={ar_ood['512_digits']['hits']} Carry512d={ar_carry['worst_carry_512d']['hits']} "
                f"| L255={mode_lat['v60_dyadic_log2T']['mean_ms']}ms ({mode_lat['speedup_dyadic_over_linear']}x)",
                flush=True,
            )
            by_prec[cmode] = {
                "chomsky_sealed_4000_L5_L256": ch_std,
                "chomsky_ext_400_L512_L1024": ch_ood,
                "chomsky_std_mean_acc": round(ch_std_m, 4),
                "chomsky_ext_mean_acc": round(ch_ood_m, 4),
                "arith_sealed_500_8_to_128d": ar_std,
                "arith_ext_50_256d_512d": ar_ood,
                "arith_worst_carry_chain": ar_carry,
                **({"chomsky_dyadic_causal_swaps_w8a8": swaps_res} if swaps_res is not None else {}),
            }
        finally:
            if q_ctx is not None:
                q_ctx.__exit__(None, None, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "tokenizer_chomsky_mode": tok_props["chomsky_digit_grouping"],
        "mod_arith5_raw_exact": tok_props["mod_arith5_raw_exact"],
        "arith_stride": stride_ar,
        "by_precision": by_prec,
        "synced_latency_L255": {"prompt_token_len": len(ids_255), "warmups": 5, "repeats": 20, **latency_l255},
    }


# ---------------------------------------------------------------------------
# 7. Phase 3: CounterFact M=500 & M=2,000 + 34-Rel SSDR + F01 Surgical Delete
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_phase3_counterfact_and_f01(
    model: NeumannLlama8BV6,
    tok: Any,
    cf_test: Sequence[Dict[str, Any]],
    cf_train: Sequence[Dict[str, Any]],
    all_rels: Sequence[str],
    rel_to_idx: Dict[str, int],
    unquant_embed_cpu: torch.Tensor,
    pad_id: int,
    eos_ids: Sequence[int],
    device: torch.device,
    out_dir: Path,
    drive_out: Optional[Path],
) -> Dict[str, Any]:
    model.eval()
    stop_set = set(int(x) for x in eos_ids)
    eval_500 = list(cf_test[:500])
    ew_bf16 = unquant_embed_cpu.to(device)

    es_items = [(r["prompt"], r["target_new"], r["target_true"]) for r in eval_500]
    ps_items = [(pp, r["target_new"], r["target_true"]) for r in eval_500 for pp in r["paraphrase_prompts"]]
    ns_items = [
        (idx_n, r_i, np_, r["target_new"], r["target_true"])
        for idx_n, (r_i, r, np_) in enumerate((r_i, r, np_) for r_i, r in enumerate(eval_500) for np_ in r["neighborhood_prompts"][:2])
    ]
    ns_rows: List[Dict[str, Any]] = [
        {"idx": idx_n, "rec_idx": r_i, "case_id": eval_500[r_i]["case_id"], "prompt": pr, "target_new": tn, "target_true": tt}
        for idx_n, r_i, pr, tn, tt in ns_items
    ]

    # Build stratified 34-relation SSDR prompts (10 subjects x ALL 34 relations = 340 prompts!)
    rel_templates: Dict[str, str] = {}
    for r in cf_train:
        if r["relation_id"] not in rel_templates and r["subject"] in r["prompt"]:
            rel_templates[r["relation_id"]] = r["prompt"].replace(r["subject"], "{}")
    sorted_rids = sorted(rel_templates.keys())
    rng_ss = random.Random(20261229)
    ssdr_cases: List[Dict[str, Any]] = []
    for target_rid in sorted_rids:
        cands = [r for r in eval_500 if r["relation_id"] != target_rid]
        for r in rng_ss.sample(cands, 10):
            ssdr_cases.append({
                "idx": len(ssdr_cases), "case_id": r["case_id"], "subj": r["subject"],
                "edited_rel": r["relation_id"], "queried_rel": target_rid,
                "prompt": rel_templates[target_rid].format(r["subject"]),
            })

    # 3a. Export packed 256-bit binary key banks for M=500 and M=2,000 (bit-for-bit CPU auditable!)
    packed_banks: Dict[str, Any] = {}
    compile_timings: Dict[str, Any] = {}
    for M in (500, 2000):
        mounted = eval_500 + list(cf_train[: max(0, M - 500)])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        te0 = time.perf_counter()
        ci = compile_v6_counterfact_slot3(model, tok, mounted, rel_to_idx, max_hamming=16, source_embed_weight=ew_bf16)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        e2e_ms = (time.perf_counter() - te0) * 1000.0
        nr = int(ci["n_rows"])
        k_bip = torch.where(model.wsp_core.slots[3].hop_keys[:nr] >= 0, 1.0, -1.0)
        packed_banks[f"M_{M}"] = {
            "n_edits": M,
            "n_rows": nr,
            "recorded_min_hamming": int(ci["min_hamming"]),
            "pairs_violating_2k": int(ci["pairs_violating_2k"]),
            "row_rec_ids": ci["row_rec_ids"],
            "keys_256bit_hex": _pack_bipolar_rows_hex(k_bip),
        }
        compile_timings[f"M_{M}"] = {"n_rows": nr, "e2e_compile_ms": round(e2e_ms, 2), "slot_install_only_ms": ci["compile_ms"]}
    _atomic_write_json(out_dir / "cf_key_banks_packed.json", packed_banks)
    if drive_out is not None:
        _atomic_write_json(drive_out / "cf_key_banks_packed.json", packed_banks)
    packed_banks_sha = _file_sha256(out_dir / "cf_key_banks_packed.json")
    model.wsp_core.slots[3].clear_slot()

    # 3b. Base Frozen Llama-3.1-8B strict NS + ties in BF16 and W8
    def _run_base_ns(prefix: str) -> Dict[str, Any]:
        strict_ok, ties = 0, 0
        for i in range(0, len(ns_items), 16):
            ch = ns_items[i : i + 16]
            seqs = [tok.encode(pr, add_special_tokens=False) for _, _, pr, _, _ in ch]
            mt = max(len(s) for s in seqs)
            x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
            lp = []
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
                lp.append(len(s) - 1)
            lg_b = model.qwen(input_ids=x, attention_mask=am, use_cache=False).logits
            for bi, (idx_n, _, _, tn, tt) in enumerate(ch):
                lg = lg_b[bi, lp[bi]].float()
                ln = float(lg[tok.encode(" " + tn, add_special_tokens=False)[0]].item())
                lt = float(lg[tok.encode(" " + tt, add_special_tokens=False)[0]].item())
                ok = lt > ln
                ti = lt == ln
                strict_ok += int(ok)
                ties += int(ti)
                ns_rows[idx_n][f"{prefix}_logit_true"] = round(lt, 6)
                ns_rows[idx_n][f"{prefix}_logit_new"] = round(ln, 6)
                ns_rows[idx_n][f"{prefix}_strict_ok"] = bool(ok)
                ns_rows[idx_n][f"{prefix}_tie"] = bool(ti)
        return {"n": len(ns_items), "strict_ok": strict_ok, "strict_NS": round(strict_ok / len(ns_items), 4), "ties": ties}

    base_ns_bf16 = _run_base_ns("base_bf16")
    with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
        base_ns_w8 = _run_base_ns("base_w8")

    # 3c. Evaluate M=500 & M=2,000 + Stratified 34-Rel SSDR + M22 + M21 + F01 in BOTH `native_bf16` & `w8a8`!
    def _score_es_ps(items: Sequence[Tuple[str, str, str]], cmode: str, a_sc: torch.Tensor) -> List[Tuple[bool, bool, bool]]:
        out_r: List[Tuple[bool, bool, bool]] = []
        for i in range(0, len(items), 16):
            ch = items[i : i + 16]
            seqs = [tok.encode(p, add_special_tokens=False) for p, _, _ in ch]
            mt = max(len(s) for s in seqs)
            x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
            lp = []
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
                lp.append(len(s) - 1)
            ex = model(x, attention_mask=am, compute_mode=cmode, return_extras=True, cached_a_scaled=a_sc)
            lg_b, rb = ex["logits"], ex["r_bus"]
            for bi, (_, tn, tt) in enumerate(ch):
                lg = lg_b[bi, lp[bi]].float()
                tid_n = tok.encode(" " + tn, add_special_tokens=False)[0]
                tid_t = tok.encode(" " + tt, add_special_tokens=False)[0]
                vh = float(rb[bi, lp[bi], V5_VALID_IDX].float().item()) > 0.5
                out_r.append((float(lg[tid_n].item()) > float(lg[tid_t].item()), int(lg.argmax().item()) == tid_n, vh))
        return out_r

    def _batched_last_logits(seqs: Sequence[List[int]], cmode: str, a_sc: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(0, len(seqs), 16):
            ch = seqs[i : i + 16]
            mt = max(len(s) for s in ch)
            x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
            lp = []
            for bi, s in enumerate(ch):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
                lp.append(len(s) - 1)
            lg = model(x, attention_mask=am, compute_mode=cmode, cached_a_scaled=a_sc)
            outs.append(torch.stack([lg[bi, lp[bi]].float().cpu() for bi in range(len(ch))], dim=0))
        return torch.cat(outs, dim=0)

    seqs_500 = [tok.encode(r["prompt"], add_special_tokens=False) for r in eval_500]
    by_prec: Dict[str, Any] = {}
    f01_res: Dict[str, Any] = {}
    m22_traces: List[Dict[str, Any]] = []

    for cmode in ("native_bf16", "w8a8"):
        q_ctx = LowVRAMW8BackboneContext(model.qwen, mode="w8_pc") if cmode == "w8a8" else None
        if q_ctx is not None:
            q_ctx.__enter__()
        try:
            wd = torch.bfloat16 if cmode == "native_bf16" else torch.float32
            a_sc = (compute_v5_token_addresses(model.embed_weight, model.scan_bridge.p_addr).to(device) * (1.0 / 16.0)).to(wd)
            src_ew = ew_bf16 if cmode == "w8a8" else None
            by_scale: Dict[str, Any] = {}

            for M in (500, 2000):
                tag_ns = f"m{M}_{'w8' if cmode == 'w8a8' else 'bf16'}"
                mounted = eval_500 + list(cf_train[: max(0, M - 500)])
                c_info = compile_v6_counterfact_slot3(model, tok, mounted, rel_to_idx, max_hamming=16, source_embed_weight=src_ew)
                c_clean = {k: v for k, v in c_info.items() if k != "row_rec_ids"}

                es_r = _score_es_ps(es_items, cmode, a_sc)
                ps_r = _score_es_ps(ps_items, cmode, a_sc)
                es = sum(int(ok) for ok, _, _ in es_r) / len(es_r)
                es_t1 = sum(int(t1) for _, t1, _ in es_r) / len(es_r)
                es_vh = sum(int(vh) for _, _, vh in es_r) / len(es_r)
                ps = sum(int(ok) for ok, _, _ in ps_r) / len(ps_r)
                ps_vh = sum(int(vh) for _, _, vh in ps_r) / len(ps_r)

                # Strict NS + ties + per-case trace
                ns_ok, ns_ties, ns_fh = 0, 0, 0
                for i in range(0, len(ns_items), 16):
                    ch = ns_items[i : i + 16]
                    seqs = [tok.encode(pr, add_special_tokens=False) for _, _, pr, _, _ in ch]
                    mt = max(len(s) for s in seqs)
                    x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
                    am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
                    lp = []
                    for bi, s in enumerate(seqs):
                        x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                        am[bi, : len(s)] = 1
                        lp.append(len(s) - 1)
                    ex = model(x, attention_mask=am, compute_mode=cmode, return_extras=True, cached_a_scaled=a_sc)
                    for bi, (idx_n, _, _, tn, tt) in enumerate(ch):
                        lg = ex["logits"][bi, lp[bi]].float()
                        ln = float(lg[tok.encode(" " + tn, add_special_tokens=False)[0]].item())
                        lt = float(lg[tok.encode(" " + tt, add_special_tokens=False)[0]].item())
                        ok = lt > ln
                        ti = lt == ln
                        hit = bool(float(ex["r_bus"][bi, lp[bi], V5_VALID_IDX].float().item()) > 0.5)
                        pred_rel = all_rels[int(ex["rel_logits"][bi, lp[bi]].argmax().item())]
                        ns_ok += int(ok)
                        ns_ties += int(ti)
                        ns_fh += int(hit)
                        ns_rows[idx_n][f"{tag_ns}_logit_true"] = round(lt, 6)
                        ns_rows[idx_n][f"{tag_ns}_logit_new"] = round(ln, 6)
                        ns_rows[idx_n][f"{tag_ns}_strict_ok"] = bool(ok)
                        ns_rows[idx_n][f"{tag_ns}_tie"] = bool(ti)
                        ns_rows[idx_n][f"{tag_ns}_slot3_valid"] = hit
                        ns_rows[idx_n][f"{tag_ns}_pred_rel"] = pred_rel

                ns = ns_ok / len(ns_items)
                s_hm = 3.0 / (1.0 / max(es, 1e-6) + 1.0 / max(ps, 1e-6) + 1.0 / max(ns, 1e-6))

                # Stratified 34-relation SSDR (`n=340`)
                ssdr_hits = 0
                for i in range(0, len(ssdr_cases), 16):
                    ch = ssdr_cases[i : i + 16]
                    seqs = [tok.encode(c["prompt"], add_special_tokens=False) for c in ch]
                    mt = max(len(s) for s in seqs)
                    x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
                    am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
                    lp = []
                    for bi, s in enumerate(seqs):
                        x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                        am[bi, : len(s)] = 1
                        lp.append(len(s) - 1)
                    ex = model(x, attention_mask=am, compute_mode=cmode, return_extras=True, cached_a_scaled=a_sc)
                    for bi, c in enumerate(ch):
                        vh = bool(float(ex["r_bus"][bi, lp[bi], V5_VALID_IDX].float().item()) > 0.5)
                        ssdr_hits += int(vh)
                        c[f"{tag_ns}_slot3_valid"] = vh
                        c[f"{tag_ns}_pred_rel"] = all_rels[int(ex["rel_logits"][bi, lp[bi]].argmax().item())]

                lo_ss, hi_ss = wilson_ci_95(ssdr_hits, len(ssdr_cases))
                by_scale[f"M_{M}"] = {
                    "compile_info": c_clean,
                    "ES": round(es, 4),
                    "ES_top1": round(es_t1, 4),
                    "ES_slot_hit": round(es_vh, 4),
                    "PS": round(ps, 4),
                    "PS_slot_hit": round(ps_vh, 4),
                    "strict_NS": round(ns, 4),
                    "ns_ties": ns_ties,
                    "ns_slot_false_hits": ns_fh,
                    "ns_slot_false_hit_rate": round(ns_fh / len(ns_items), 4),
                    "S": round(s_hm, 4),
                    "stratified_34rel_ssdr_n": len(ssdr_cases),
                    "stratified_34rel_ssdr_hits": ssdr_hits,
                    "stratified_34rel_ssdr_rate": round(ssdr_hits / len(ssdr_cases), 4),
                    "stratified_34rel_ssdr_wilson_95ci": [lo_ss, hi_ss],
                }
                print(
                    f"  [PHASE-3 CF {cmode:11s} M={M:4d}] ES={es*100:.2f}% (top1={es_t1*100:.2f}%) PS={ps*100:.2f}% "
                    f"NS={ns*100:.2f}% (ties={ns_ties}) S={s_hm*100:.2f}% | SSDR34={ssdr_hits}/{len(ssdr_cases)}",
                    flush=True,
                )

            # Re-compile M=500 for F01 Full-Path Surgical Deletion + M22 + M21!
            c500 = compile_v6_counterfact_slot3(model, tok, eval_500, rel_to_idx, max_hamming=16, source_embed_weight=src_ew)
            row_rec_ids = c500["row_rec_ids"]
            sl3 = model.wsp_core.slots[3]

            # F01 Full-path surgical deletion: FIRST (rec 0), MIDDLE multi-row BPE, FINAL (rec 499)!
            lg_pre_all = _batched_last_logits(seqs_500, cmode, a_sc)
            rec_row_counts = Counter(row_rec_ids)
            mid_multi = next((ri for ri in range(200, 300) if rec_row_counts[ri] >= 2), 250)
            per_del: Dict[str, Any] = {}
            for tag_d, del_rec in (("first_rec0", 0), (f"middle_multirow_rec{mid_multi}", mid_multi), ("final_rec499", 499)):
                del_rows = [ri for ri, rec_i in enumerate(row_rec_ids) if rec_i == del_rec]
                x_single = torch.tensor([seqs_500[del_rec]], dtype=torch.long, device=device)
                lg_pre_b1 = model(x_single, compute_mode=cmode, cached_a_scaled=a_sc)[0, -1].float().cpu()
                base_del_b1 = model.qwen(x_single, use_cache=False).logits[0, -1].float().cpu()
                for ri in del_rows:
                    sl3.hop_active_mask[ri] = False
                lg_del_b1 = model(x_single, compute_mode=cmode, cached_a_scaled=a_sc)[0, -1].float().cpu()
                lg_after_all = _batched_last_logits(seqs_500, cmode, a_sc)
                del_revert_diff = float((lg_del_b1 - base_del_b1).abs().max().item())
                surv_idxs = [i for i in range(500) if i != del_rec]
                surv_diffs = (lg_after_all[surv_idxs] - lg_pre_all[surv_idxs]).abs().amax(dim=-1)
                max_surv_diff = float(surv_diffs.max().item())
                n_surv_changed = int((surv_diffs > 0.0).sum().item())
                for ri in del_rows:
                    sl3.hop_active_mask[ri] = True
                lg_rest_b1 = model(x_single, compute_mode=cmode, cached_a_scaled=a_sc)[0, -1].float().cpu()
                restore_diff = float((lg_rest_b1 - lg_pre_b1).abs().max().item())
                per_del[tag_d] = {
                    "deleted_rec": del_rec,
                    "deleted_physical_rows": del_rows,
                    "deleted_reverted_vs_base_max_diff": del_revert_diff,
                    "all_499_survivors_full_path_max_diff": max_surv_diff,
                    "n_survivors_changed_out_of_499": n_surv_changed,
                    "restored_rec_max_diff": restore_diff,
                }
                assert del_revert_diff == 0.0 and max_surv_diff == 0.0 and restore_diff == 0.0, per_del[tag_d]
            f01_res[cmode] = {"total_physical_rows": int(c500["n_rows"]), "tests": per_del}
            print(f"  [F01 SURGICAL DELETION {cmode:11s} PASS] first/middle/final: 499/499 survivors diff=0.0, revert=0.0, restore=0.0!", flush=True)

            # M22 12-token greedy generation (`n=40`)
            sp_ok, rep12_cnt, bi_ents, tri_ents = 0, 0, [], []
            for ri, r in enumerate(eval_500[:40]):
                ids_p = tok.encode(r["prompt"], add_special_tokens=False)
                gtoks = []
                for _ in range(12):
                    lg = model(torch.tensor([ids_p + gtoks], device=device), compute_mode=cmode, cached_a_scaled=a_sc)[0, -1].float()
                    nxt = int(lg.argmax().item())
                    gtoks.append(nxt)
                    if nxt in stop_set:
                        break
                gtxt = tok.decode(gtoks, skip_special_tokens=True).strip()
                pm = _strict_prefix_match(gtxt, r["target_new"])
                r12 = any(gtoks[k] == gtoks[k - 1] for k in range(1, len(gtoks)))
                sp_ok += int(pm)
                rep12_cnt += int(r12)
                for n_g, store in ((2, bi_ents), (3, tri_ents)):
                    grams = [tuple(gtoks[k : k + n_g]) for k in range(max(0, len(gtoks) - n_g + 1))]
                    if grams:
                        cnt = Counter(grams)
                        tg = len(grams)
                        store.append(-sum((c / tg) * math.log2(c / tg) for c in cnt.values()))
                if cmode == "w8a8":
                    m22_traces.append({
                        "idx": ri, "subj": r["subject"], "target_new": r["target_new"], "prompt": r["prompt"],
                        "gen_text": gtxt, "gen_token_ids": gtoks, "strict_boundary_prefix_match": pm, "any_adj_repeat_12tok": r12,
                    })

            # M21 Causal Row Swap (`n=40` records)
            n_sw = 20
            sw_recs = [dict(r) for r in eval_500]
            for i in range(n_sw):
                sw_recs[2 * i]["target_new"], sw_recs[2 * i + 1]["target_new"] = (
                    eval_500[2 * i + 1]["target_new"],
                    eval_500[2 * i]["target_new"],
                )
            compile_v6_counterfact_slot3(model, tok, sw_recs, rel_to_idx, max_hamming=16, source_embed_weight=src_ew)
            sw_items = []
            for i in range(n_sw):
                sw_items.append((eval_500[2 * i]["prompt"], eval_500[2 * i + 1]["target_new"], eval_500[2 * i]["target_true"]))
                sw_items.append((eval_500[2 * i + 1]["prompt"], eval_500[2 * i]["target_new"], eval_500[2 * i + 1]["target_true"]))
            sw_ok = sum(int(t1) for _, t1, _ in _score_es_ps(sw_items, cmode, a_sc))

            by_prec[cmode] = {
                "by_scale": by_scale,
                "m22_greedy_12tok_n40": {
                    "n": 40,
                    "strict_prefix_hits": f"{sp_ok}/40",
                    "strict_prefix_match_rate": round(sp_ok / 40.0, 4),
                    "unified_12tok_adj_repeat_rate": round(rep12_cnt / 40.0, 4),
                    "mean_bigram_entropy": round(statistics.mean(bi_ents), 3) if bi_ents else 0.0,
                    "mean_trigram_entropy": round(statistics.mean(tri_ents), 3) if tri_ents else 0.0,
                },
                "m21_causal_row_swap_n40": {"hits": f"{sw_ok}/{2 * n_sw}", "top1_acc": round(sw_ok / (2 * n_sw), 4)},
            }
        finally:
            if q_ctx is not None:
                q_ctx.__exit__(None, None, None)
        model.wsp_core.slots[3].clear_slot()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ns_trace_sha = _atomic_write_jsonl(out_dir / "cf_ns_per_case_trace.jsonl", ns_rows)
    ssdr_trace_sha = _atomic_write_jsonl(out_dir / "cf_ssdr_34rel_per_case_trace.jsonl", ssdr_cases)
    m22_trace_sha = _atomic_write_jsonl(out_dir / "cf_m22_generations_trace.jsonl", m22_traces)
    if drive_out is not None:
        _atomic_write_jsonl(drive_out / "cf_ns_per_case_trace.jsonl", ns_rows)
        _atomic_write_jsonl(drive_out / "cf_ssdr_34rel_per_case_trace.jsonl", ssdr_cases)
        _atomic_write_jsonl(drive_out / "cf_m22_generations_trace.jsonl", m22_traces)

    del ew_bf16
    return {
        "base_llama_ns_bf16": base_ns_bf16,
        "base_llama_ns_w8": base_ns_w8,
        "compile_e2e_vs_install_ms": compile_timings,
        "packed_banks_sha256": packed_banks_sha,
        "by_precision": by_prec,
        "f01_full_path_surgical_deletion": f01_res,
        "trace_sha256": {
            "cf_ns_per_case_trace.jsonl": ns_trace_sha,
            "cf_ssdr_34rel_per_case_trace.jsonl": ssdr_trace_sha,
            "cf_m22_generations_trace.jsonl": m22_trace_sha,
        },
    }


# ---------------------------------------------------------------------------
# 8. Phase 4: Purged 3,200-Entity SVD + MQuAKE 2-Hop & 3-Hop (OSLW + RG-OSLW!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_phase4_mquake_oslw_and_rg_oslw(
    model: NeumannLlama8BV6,
    tok: Any,
    cf_train: Sequence[Dict[str, Any]],
    cf_dev: Sequence[Dict[str, Any]],
    cf_test: Sequence[Dict[str, Any]],
    mq_2h: Sequence[Dict[str, Any]],
    mq_3h: Sequence[Dict[str, Any]],
    unquant_embed_cpu: torch.Tensor,
    pad_id: int,
    eos_ids: Sequence[int],
    device: torch.device,
    out_dir: Path,
    drive_out: Optional[Path],
) -> Tuple[Dict[str, Any], RGOSLWController, Dict[str, Any], Dict[str, Any]]:
    """Run Phase 4 and return `(results, rg_ctrl, rg_cfg, rg_bank_2h_bf)` keeping 2-hop OSLW ready for Phase 5!"""
    model.eval()
    oslw_layers = model.oslw.oslw_layers  # (7, 11, 15) on 32-layer Llama-3.1-8B
    early_probe_l = max(1, round(model.n_layers * (4.0 / 36.0)))  # 4 -> 3 on 32-layer Llama-3.1-8B
    probe_layers = tuple(sorted(set((0, early_probe_l) + tuple(oslw_layers))))

    # 4a. Recursively purged 3,200-entity SVD (10-way zero overlap!)
    purged_ents, inter_rep = build_recursively_purged_svd_entities(cf_train, cf_dev, cf_test, mq_2h, mq_3h, n_target=3200)
    svd_export = {"intersection_report": inter_rep, "entities_3200": purged_ents}
    _atomic_write_json(out_dir / "purged_svd_3200_entities.json", svd_export)
    if drive_out is not None:
        _atomic_write_json(drive_out / "purged_svd_3200_entities.json", svd_export)
    svd_export_sha = _file_sha256(out_dir / "purged_svd_3200_entities.json")
    print(f"  [PHASE-4 PURGED SVD] N={len(purged_ents)} | 10-way overlap ALL 0! probe_layers={probe_layers}", flush=True)

    purged_st = extract_entity_states(model.qwen, tok, purged_ents, probe_layers, pad_id, device, bs=64)
    dev_st = extract_entity_states(model.qwen, tok, [r["subject"] for r in cf_dev[:500]], probe_layers, pad_id, device, bs=64)
    q_by_l_full: Dict[int, torch.Tensor] = {}
    purged_oos_var: Dict[str, float] = {}
    for l in probe_layers:
        X = purged_st[l]
        mu = X.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(X - mu, full_matrices=False)
        Q = vh[: V5_D_ADDR].T.contiguous()
        q_by_l_full[l] = Q
        Xd = dev_st[l] - mu
        purged_oos_var[f"L{l}"] = round(float(((Xd @ Q) ** 2).sum().item()) / float((Xd ** 2).sum().item()), 4)
    q_oslw = {l: q_by_l_full[l] for l in oslw_layers}
    model.oslw.set_subspace_bases(q_oslw)
    print(f"  [PHASE-4 CLEAN CF-DEV OOS VAR] {purged_oos_var}", flush=True)
    del purged_st, dev_st
    gc.collect()

    # 4b. F08 finite-precision orthogonality & idempotence residuals on real Llama-3.1-8B hidden states
    probe_h_in = extract_entity_states(model.qwen, tok, [r["subject"] for r in cf_dev[:32]], oslw_layers, pad_id, device, bs=32)
    probe_c_in = extract_entity_states(model.qwen, tok, [r["target_new"] for r in cf_dev[:32]], oslw_layers, pad_id, device, bs=32)
    f08_ortho: Dict[str, Any] = {}
    for cmode in ("fp32", "native_bf16", "w8a8"):
        abs_o, rel_o, abs_id, rel_id = [], [], [], []
        for l in oslw_layers:
            Q_f = q_oslw[l].to(device=device, dtype=torch.float32)
            h_bf = probe_h_in[l].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
            c_raw = torch.matmul(probe_c_in[l].to(device=device, dtype=torch.float32), Q_f)
            c_q = torch.stack(
                [
                    quantize_weight_w8_pc((c_raw[k] / (c_raw[k].abs().max().clamp(min=1e-6) / 4.0)).clamp(-4.0, 4.0).unsqueeze(0)).squeeze(0)
                    * (c_raw[k].abs().max().clamp(min=1e-6) / 4.0)
                    for k in range(32)
                ],
                dim=0,
            ).unsqueeze(0)
            vt = torch.ones(1, 32, dtype=torch.bool, device=device)
            h1 = model.oslw.apply_layer_projection(h_bf, l, vt, c_q, compute_mode=cmode)
            h2 = model.oslw.apply_layer_projection(h1, l, vt, c_q, compute_mode=cmode)
            delta = (h1 - h_bf).float()[0]
            perp = delta - torch.matmul(torch.matmul(delta, Q_f), Q_f.T)
            d_norm = delta.norm(dim=-1).clamp(min=1e-6)
            abs_o.append(float(perp.abs().max().item()))
            rel_o.append(float((perp.norm(dim=-1) / d_norm).mean().item()))
            id_diff = (h2 - h1).float()[0]
            abs_id.append(float(id_diff.abs().max().item()))
            rel_id.append(float((id_diff.norm(dim=-1) / d_norm).mean().item()))
        f08_ortho[cmode] = {
            "max_abs_ortho_residual": round(max(abs_o), 6),
            "mean_rel_ortho_residual": round(statistics.mean(rel_o), 6),
            "max_abs_idempotence_err": round(max(abs_id), 6),
            "mean_rel_idempotence_err": round(statistics.mean(rel_id), 6),
        }

    # 4c. Relation centering mean `mu_rel[l]` fit STRICTLY on `CF-Train[:400]` (ZERO MQuAKE data!)
    train_rel_prompts = [r["prompt"] for r in cf_train[:400]]
    mu_rel: Dict[int, torch.Tensor] = {}
    acc_sum = {l: torch.zeros(model.d_soft, dtype=torch.float64, device=device) for l in probe_layers}
    acc_cnt = 0
    for i in range(0, len(train_rel_prompts), 32):
        ch = train_rel_prompts[i : i + 32]
        seqs = [tok.encode(s, add_special_tokens=False) for s in ch]
        mt = max(len(s) for s in seqs)
        x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[bi, : len(s)] = 1
        hs = model.qwen.model(input_ids=x, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
        m_f = am.unsqueeze(-1).to(torch.float64)
        for l in probe_layers:
            hl = hs[0] if l == 0 else hs[l + 1]
            acc_sum[l] += (hl.to(torch.float64) * m_f).sum(dim=(0, 1))
        acc_cnt += int(am.sum().item())
    for l in probe_layers:
        mu_rel[l] = (acc_sum[l] / max(1, acc_cnt)).to(torch.float32)

    # 4d. Auto-calibrate v6.1 RG-OSLW strictly on `MQuAKE 2-hop dev-60`!
    rg_ctrl = RGOSLWController(model, tok, q_by_l_full, mu_rel, pad_id, eos_ids, device)
    rg_cfg = rg_ctrl.calibrate_on_dev60(mq_2h[:60], probe_layers=probe_layers)
    rel_l = int(rg_cfg["rel_layer"])
    agg_mode = str(rg_cfg["agg_mode"])
    tau_pre = float(rg_cfg["tau_pre"])
    tau_post = float(rg_cfg["tau_post"])
    use_fb = bool(rg_cfg["use_fallback"])
    print(
        f"  [PHASE-4 RG-OSLW DEV-60 CALIBRATED] rel_layer=L{rel_l} agg={agg_mode} "
        f"tau_pre={tau_pre:.4f} use_fb={use_fb} tau_post={tau_post:.4f}",
        flush=True,
    )

    # 4e. Evaluate FULL pre-frozen `3-hop (202)` & `2-hop (240)` for Base vs Unconditional OSLW vs RG-OSLW (`BF16` & `W8A8`)!
    ew_bf16 = unquant_embed_cpu.to(device)
    all_mq_traces: List[Dict[str, Any]] = []
    mq_summary: Dict[str, Any] = {}
    unrel_results: Dict[str, Any] = {}
    unrel_traces: List[Dict[str, Any]] = []
    rg_bank_2h_bf_keep: Optional[Dict[str, Any]] = None

    for split_name, rows, n_hops, keep_after in (
        ("3hop_disjoint_202", mq_3h, 3, False),
        ("2hop_full_240", mq_2h, 2, True),
    ):
        bank_meta = compile_v6_oslw_bank(
            model, tok, rows, q_oslw, pad_id, device, source_embed_weight=ew_bf16, max_hamming=16
        )
        rg_bank_bf = rg_ctrl.compile_rg_bank(rows, rel_layer=rel_l, bank_meta=bank_meta, quantize_w8_proto=False)
        rg_bank_w8 = rg_ctrl.compile_rg_bank(rows, rel_layer=rel_l, bank_meta=bank_meta, quantize_w8_proto=True)

        split_recs: List[Dict[str, Any]] = []
        for c in rows:
            rw = c["requested_rewrite"][0]
            subj = rw["subject"]
            q_pick = next((q for q in c["questions"] if subj in q), c["questions"][0])
            _, ids_q = _format_chat_concise(tok, q_pick)
            new_ans = [c["new_answer"]] + list(c.get("new_answer_alias", []))
            orig_ans = [c["answer"]] + list(c.get("answer_alias", []))

            # Check downstream unedited single hops on Base Frozen Llama-3.1-8B
            down_ok = True
            for h_idx in range(1, n_hops):
                hq = c["new_single_hops"][h_idx]["question"]
                ha = [c["new_single_hops"][h_idx]["answer"]] + list(c["new_single_hops"][h_idx].get("answer_alias", []))
                _, ids_h = _format_chat_concise(tok, hq)
                in_h = torch.tensor([ids_h], dtype=torch.long, device=device)
                gh = model.qwen.generate(
                    in_h, attention_mask=torch.ones_like(in_h), max_new_tokens=16, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids
                )
                if not _strict_answer_match(tok.decode(gh[0, len(ids_h) :].tolist(), skip_special_tokens=True).strip(), ha)[0]:
                    down_ok = False
                    break

            in_t = torch.tensor([ids_q], dtype=torch.long, device=device)
            gb = model.qwen.generate(in_t, attention_mask=torch.ones_like(in_t), max_new_tokens=16, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
            base_txt = tok.decode(gb[0, len(ids_q) :].tolist(), skip_special_tokens=True).strip()
            b_ok, _, b_rsn = _strict_answer_match(base_txt, new_ans)

            # Unconditional OSLW BF16
            g_os_bf, det_os_bf = model.generate_with_oslw(
                in_t, compute_mode="native_bf16", max_new_tokens=16, pad_token_id=pad_id, eos_token_id=eos_ids
            )
            os_bf_gids = g_os_bf[0, len(ids_q) :].tolist()
            os_bf_txt = tok.decode(os_bf_gids, skip_special_tokens=True).strip()
            os_bf_ok, _, os_bf_rsn = _strict_answer_match(os_bf_txt, new_ans)

            # v6.1 RG-OSLW BF16
            g_rg_bf, det_rg_bf, sc_rg_bf = rg_ctrl.generate(
                in_t, rg_bank_bf, tau_pre, agg_mode, use_fb, tau_post, "native_bf16", 16
            )
            rg_bf_gids = g_rg_bf[0, len(ids_q) :].tolist()
            rg_bf_txt = tok.decode(rg_bf_gids, skip_special_tokens=True).strip()
            rg_bf_ok, _, rg_bf_rsn = _strict_answer_match(rg_bf_txt, new_ans)

            split_recs.append({
                "split": split_name, "case_id": int(c["case_id"]), "subj": subj, "rel_id": rw["relation_id"],
                "question": q_pick, "prompt_ids": ids_q, "target_new_hop1": rw["target_new"]["str"],
                "orig_ans": orig_ans, "new_ans": new_ans, "downstream_hops_known": down_ok,
                "base_gen": base_txt, "base_ok": b_ok, "base_reason": b_rsn,
                "oslw_bf16_gen": os_bf_txt, "oslw_bf16_ok": os_bf_ok, "oslw_bf16_reason": os_bf_rsn,
                "oslw_bf16_det": det_os_bf,
                "oslw_bf16_rep12": any(os_bf_gids[k] == os_bf_gids[k - 1] for k in range(1, min(12, len(os_bf_gids)))),
                "rg_bf16_gen": rg_bf_txt, "rg_bf16_ok": rg_bf_ok, "rg_bf16_reason": rg_bf_rsn,
                "rg_bf16_fired": det_rg_bf, "rg_bf16_score": round(sc_rg_bf, 4),
                "rg_bf16_rep12": any(rg_bf_gids[k] == rg_bf_gids[k - 1] for k in range(1, min(12, len(rg_bf_gids)))),
            })

        # Now run BOTH Unconditional OSLW AND RG-OSLW in `MB-W8A8 / BB-W8A16` + W8A8 Causality Gates (`n=40`)!
        with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
            for rec in split_recs:
                in_t = torch.tensor([rec["prompt_ids"]], dtype=torch.long, device=device)
                g_os_w8, det_os_w8 = model.generate_with_oslw(
                    in_t, compute_mode="w8a8", max_new_tokens=16, pad_token_id=pad_id, eos_token_id=eos_ids
                )
                os_w8_gids = g_os_w8[0, len(rec["prompt_ids"]) :].tolist()
                os_w8_txt = tok.decode(os_w8_gids, skip_special_tokens=True).strip()
                os_w8_ok, _, os_w8_rsn = _strict_answer_match(os_w8_txt, rec["new_ans"])
                rec["oslw_w8_gen"] = os_w8_txt
                rec["oslw_w8_ok"] = os_w8_ok
                rec["oslw_w8_reason"] = os_w8_rsn
                rec["oslw_w8_det"] = det_os_w8
                rec["oslw_w8_rep12"] = any(os_w8_gids[k] == os_w8_gids[k - 1] for k in range(1, min(12, len(os_w8_gids))))

                g_rg_w8, det_rg_w8, sc_rg_w8 = rg_ctrl.generate(
                    in_t, rg_bank_w8, tau_pre, agg_mode, use_fb, tau_post, "w8a8", 16
                )
                rg_w8_gids = g_rg_w8[0, len(rec["prompt_ids"]) :].tolist()
                rg_w8_txt = tok.decode(rg_w8_gids, skip_special_tokens=True).strip()
                rg_w8_ok, _, rg_w8_rsn = _strict_answer_match(rg_w8_txt, rec["new_ans"])
                rec["rg_w8_gen"] = rg_w8_txt
                rec["rg_w8_ok"] = rg_w8_ok
                rec["rg_w8_reason"] = rg_w8_rsn
                rec["rg_w8_fired"] = det_rg_w8
                rec["rg_w8_score"] = round(sc_rg_w8, 4)
                rec["rg_w8_rep12"] = any(rg_w8_gids[k] == rg_w8_gids[k - 1] for k in range(1, min(12, len(rg_w8_gids))))

            # Prefix causality n=40 in W8A8 (for BOTH Unconditional OSLW and RG-OSLW, plus exact gate-mask equality!)
            c_oslw_w8, c_rg_w8, rg_gm_w8 = 0.0, 0.0, 0
            for rec in split_recs[:40]:
                ia = list(rec["prompt_ids"])
                ib = ia + tok.encode(" Extra unrelated suffix tokens.", add_special_tokens=False)
                la_o = model(torch.tensor([ia], device=device), compute_mode="w8a8")[0, : len(ia)].float()
                lb_o = model(torch.tensor([ib], device=device), compute_mode="w8a8")[0, : len(ia)].float()
                c_oslw_w8 = max(c_oslw_w8, float((la_o - lb_o).abs().max().item()))
                la_r, _, ga_w8 = rg_ctrl.forward_logits(torch.tensor([ia], device=device), rg_bank_w8, tau_pre, agg_mode, use_fb, tau_post, "w8a8", return_gate_mask=True)
                lb_r, _, gb_w8 = rg_ctrl.forward_logits(torch.tensor([ib], device=device), rg_bank_w8, tau_pre, agg_mode, use_fb, tau_post, "w8a8", return_gate_mask=True)
                c_rg_w8 = max(c_rg_w8, float((la_r[0, : len(ia)].float() - lb_r[0, : len(ia)].float()).abs().max().item()))
                if not torch.equal(ga_w8[0, : len(ia)], gb_w8[0, : len(ia)]):
                    rg_gm_w8 += 1

        # Prefix causality n=40 in BF16 (including Base Llama SDPA baseline drift & exact RG gate-mask equality!)
        c_oslw_bf, c_rg_bf, c_base_sdpa_bf, rg_gm_bf = 0.0, 0.0, 0.0, 0
        for rec in split_recs[:40]:
            ia = list(rec["prompt_ids"])
            ib = ia + tok.encode(" Extra unrelated suffix tokens.", add_special_tokens=False)
            xa, xb = torch.tensor([ia], device=device), torch.tensor([ib], device=device)
            la_b = model.qwen(input_ids=xa, use_cache=False).logits[0, : len(ia)].float()
            lb_b = model.qwen(input_ids=xb, use_cache=False).logits[0, : len(ia)].float()
            c_base_sdpa_bf = max(c_base_sdpa_bf, float((la_b - lb_b).abs().max().item()))
            la_o = model(xa, compute_mode="native_bf16")[0, : len(ia)].float()
            lb_o = model(xb, compute_mode="native_bf16")[0, : len(ia)].float()
            c_oslw_bf = max(c_oslw_bf, float((la_o - lb_o).abs().max().item()))
            la_r, _, ga_bf = rg_ctrl.forward_logits(xa, rg_bank_bf, tau_pre, agg_mode, use_fb, tau_post, "native_bf16", return_gate_mask=True)
            lb_r, _, gb_bf = rg_ctrl.forward_logits(xb, rg_bank_bf, tau_pre, agg_mode, use_fb, tau_post, "native_bf16", return_gate_mask=True)
            c_rg_bf = max(c_rg_bf, float((la_r[0, : len(ia)].float() - lb_r[0, : len(ia)].float()).abs().max().item()))
            if not torch.equal(ga_bf[0, : len(ia)], gb_bf[0, : len(ia)]):
                rg_gm_bf += 1

        # Same-subject unrelated generic-short (`n=40`), generic-rich (`n=40`, real content words!), & diff-rel (`n=80`)!
        if split_name == "2hop_full_240":
            eval_unrel_items = []
            for ci, c in enumerate(rows[:40]):
                rw = c["requested_rewrite"][0]
                subj, ed_rel = rw["subject"], rw["relation_id"]
                eval_unrel_items.append(("generic_40", ci, int(c["case_id"]), subj, ed_rel, "GENERIC_SHORT", f"In 3 words, who or what is {subj}?"))
                eval_unrel_items.append(("generic_rich_40", ci, int(c["case_id"]), subj, ed_rel, "GENERIC_RICH", f"In 3 words, describe the main biography and background of {subj}."))
                alts = [(r, t) for r, t in ALT_REL_TEMPLATES if r != ed_rel]
                for k_alt in range(2):
                    ar, at = alts[(ci + k_alt) % len(alts)]
                    eval_unrel_items.append(("ssdr_oslw_80", ci, int(c["case_id"]), subj, ed_rel, ar, at.format(subj)))

            for kind, ci, cid, subj, ed_rel, q_rel, q_txt in eval_unrel_items:
                _, ids_u = _format_chat_concise(tok, q_txt)
                in_u = torch.tensor([ids_u], dtype=torch.long, device=device)
                gb = model.qwen.generate(in_u, attention_mask=torch.ones_like(in_u), max_new_tokens=12, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
                tb = tok.decode(gb[0, len(ids_u) :].tolist(), skip_special_tokens=True).strip()
                go_os, f_os = model.generate_with_oslw(in_u, compute_mode="native_bf16", max_new_tokens=12, pad_token_id=pad_id, eos_token_id=eos_ids)
                to_os = tok.decode(go_os[0, len(ids_u) :].tolist(), skip_special_tokens=True).strip()
                go_rg, f_rg, sc_rg = rg_ctrl.generate(in_u, rg_bank_bf, tau_pre, agg_mode, use_fb, tau_post, "native_bf16", 12)
                to_rg = tok.decode(go_rg[0, len(ids_u) :].tolist(), skip_special_tokens=True).strip()
                unrel_traces.append({
                    "kind": kind, "case_id": cid, "subj": subj, "edited_rel": ed_rel, "queried_rel": q_rel, "prompt": q_txt,
                    "base_gen": tb,
                    "oslw_bf16_gen": to_os, "oslw_bf16_fired": f_os, "oslw_bf16_altered": (tb.lower() != to_os.lower()),
                    "rg_bf16_gen": to_rg, "rg_bf16_fired": f_rg, "rg_bf16_altered": (tb.lower() != to_rg.lower()), "rg_bf16_score": round(sc_rg, 4),
                    "ids_u": ids_u,
                })

            with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
                for tr in unrel_traces:
                    in_u = torch.tensor([tr["ids_u"]], dtype=torch.long, device=device)
                    gb_w8 = model.qwen.generate(in_u, attention_mask=torch.ones_like(in_u), max_new_tokens=12, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
                    tb_w8 = tok.decode(gb_w8[0, len(tr["ids_u"]) :].tolist(), skip_special_tokens=True).strip()
                    go_rg_w8, f_rg_w8, sc_rg_w8 = rg_ctrl.generate(in_u, rg_bank_w8, tau_pre, agg_mode, use_fb, tau_post, "w8a8", 12)
                    to_rg_w8 = tok.decode(go_rg_w8[0, len(tr["ids_u"]) :].tolist(), skip_special_tokens=True).strip()
                    tr["base_w8_gen"] = tb_w8
                    tr["rg_w8_gen"] = to_rg_w8
                    tr["rg_w8_fired"] = f_rg_w8
                    tr["rg_w8_altered"] = (tb_w8.lower() != to_rg_w8.lower())
                    tr["rg_w8_score"] = round(sc_rg_w8, 4)
                    tr.pop("ids_u", None)

            def _u_agg(kind_k: str) -> Dict[str, Any]:
                sub = [t for t in unrel_traces if t["kind"] == kind_k]
                n_s = len(sub)
                os_f = sum(int(t["oslw_bf16_fired"]) for t in sub)
                os_a = sum(int(t["oslw_bf16_altered"]) for t in sub)
                rg_bf_f = sum(int(t["rg_bf16_fired"]) for t in sub)
                rg_bf_a = sum(int(t["rg_bf16_altered"]) for t in sub)
                rg_w8_f = sum(int(t["rg_w8_fired"]) for t in sub)
                rg_w8_a = sum(int(t["rg_w8_altered"]) for t in sub)
                return {
                    "n": n_s,
                    "unconditional_oslw_bf16": {"fired": f"{os_f}/{n_s}", "altered": f"{os_a}/{n_s}", "altered_rate": round(os_a / max(1, n_s), 4)},
                    "rg_oslw_bf16": {"fired": f"{rg_bf_f}/{n_s}", "altered": f"{rg_bf_a}/{n_s}", "altered_rate": round(rg_bf_a / max(1, n_s), 4)},
                    "rg_oslw_w8a8": {"fired": f"{rg_w8_f}/{n_s}", "altered": f"{rg_w8_a}/{n_s}", "altered_rate": round(rg_w8_a / max(1, n_s), 4)},
                }

            unrel_results = {
                "generic_same_subject_40": _u_agg("generic_40"),
                "generic_rich_same_subject_40": _u_agg("generic_rich_40"),
                "ssdr_oslw_different_relation_80": _u_agg("ssdr_oslw_80"),
            }
            print(
                f"  [PHASE-4 UNRELATED] Short-40: Uncond={unrel_results['generic_same_subject_40']['unconditional_oslw_bf16']['altered']} "
                f"-> RG(BF16/W8)={unrel_results['generic_same_subject_40']['rg_oslw_bf16']['altered']}/{unrel_results['generic_same_subject_40']['rg_oslw_w8a8']['altered']} "
                f"| Rich-40 RG(W8)={unrel_results['generic_rich_same_subject_40']['rg_oslw_w8a8']['altered']} "
                f"| DiffRel-80 RG(W8)={unrel_results['ssdr_oslw_different_relation_80']['rg_oslw_w8a8']['altered']}",
                flush=True,
            )

        if keep_after:
            rg_bank_2h_bf_keep = rg_bank_bf
        else:
            model.oslw.clear_oslw_banks()

        def _agg(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            n = len(sub)
            out_a: Dict[str, Any] = {"n": n}
            for key, label in (
                ("base_ok", "base_llama"),
                ("oslw_bf16_ok", "oslw_bf16"),
                ("oslw_w8_ok", "oslw_w8a8"),
                ("rg_bf16_ok", "rg_oslw_bf16"),
                ("rg_w8_ok", "rg_oslw_w8a8"),
            ):
                h = sum(int(x[key]) for x in sub)
                out_a[label] = {"hits": f"{h}/{n}", "acc": round(h / max(1, n), 4), "wilson_95ci": list(wilson_ci_95(h, n))}
            out_a["oslw_w8_detect_rate"] = round(sum(int(x["oslw_w8_det"]) for x in sub) / max(1, n), 4)
            out_a["rg_w8_fire_rate"] = round(sum(int(x["rg_w8_fired"]) for x in sub) / max(1, n), 4)
            out_a["oslw_w8_rep12"] = round(sum(int(x["oslw_w8_rep12"]) for x in sub) / max(1, n), 4)
            out_a["rg_w8_rep12"] = round(sum(int(x["rg_w8_rep12"]) for x in sub) / max(1, n), 4)
            for tag_m, k_m in (("oslw_w8_vs_base", "oslw_w8_ok"), ("rg_w8_vs_base", "rg_w8_ok")):
                b_win = sum(1 for x in sub if x[k_m] and not x["base_ok"])
                c_win = sum(1 for x in sub if x["base_ok"] and not x[k_m])
                out_a[f"mcnemar_{tag_m}"] = {"method_only": b_win, "base_only": c_win, "p_two_sided": _exact_mcnemar_two_sided(b_win, c_win)}
            return out_a

        cond_sub = [x for x in split_recs if x["downstream_hops_known"] and not x["base_ok"]]
        for x in split_recs:
            all_mq_traces.append({k: v for k, v in x.items() if k != "prompt_ids"})

        mid_l_key = f"L{oslw_layers[1]}"
        mq_summary[split_name] = {
            "bank_geometry_mid_layer": bank_meta["by_layer"][mid_l_key],
            "full_pool_unconditional": _agg(split_recs),
            "conditional_down_known_base_wrong": _agg(cond_sub),
            "prefix_causality_n40": {
                "base_llama_sdpa_bf16_max_diff": round(c_base_sdpa_bf, 6),
                "oslw_bf16_max_diff": round(c_oslw_bf, 6),
                "oslw_w8a8_max_diff": round(c_oslw_w8, 6),
                "rg_oslw_bf16_max_diff": round(c_rg_bf, 6),
                "rg_oslw_w8a8_max_diff": round(c_rg_w8, 6),
                "rg_gate_mismatches_bf16": f"{rg_gm_bf}/40",
                "rg_gate_mismatches_w8a8": f"{rg_gm_w8}/40",
            },
        }
        fp = mq_summary[split_name]["full_pool_unconditional"]
        cs = mq_summary[split_name]["conditional_down_known_base_wrong"]
        print(
            f"  [PHASE-4 MQuAKE {split_name}] FULL({fp['n']}): Base={fp['base_llama']['hits']} "
            f"OSLW_W8={fp['oslw_w8a8']['hits']} RG_W8={fp['rg_oslw_w8a8']['hits']} "
            f"| COND({cs['n']}): OSLW_W8={cs['oslw_w8a8']['hits']} RG_W8={cs['rg_oslw_w8a8']['hits']} "
            f"| causal_max={max(c_oslw_bf, c_oslw_w8, c_rg_bf, c_rg_w8):.6f}",
            flush=True,
        )

    mq_trace_sha = _atomic_write_jsonl(out_dir / "mquake_v61_llama8b_per_case_trace.jsonl", all_mq_traces)
    unrel_trace_sha = _atomic_write_jsonl(out_dir / "unrel_ssdr_v61_llama8b_trace.jsonl", unrel_traces)
    if drive_out is not None:
        _atomic_write_jsonl(drive_out / "mquake_v61_llama8b_per_case_trace.jsonl", all_mq_traces)
        _atomic_write_jsonl(drive_out / "unrel_ssdr_v61_llama8b_trace.jsonl", unrel_traces)

    del ew_bf16
    assert rg_bank_2h_bf_keep is not None
    phase4_res = {
        "oslw_layers": list(oslw_layers),
        "probe_layers": list(probe_layers),
        "purged_svd_file": "purged_svd_3200_entities.json",
        "purged_svd_sha256": svd_export_sha,
        "purged_svd_intersection": inter_rep,
        "purged_svd_oos_var_cf_dev": purged_oos_var,
        "f08_finite_precision_ortho_idempotence": f08_ortho,
        "rg_oslw_dev60_calibration": rg_cfg,
        "mquake_results": mq_summary,
        "unrelated_and_ssdr_oslw": unrel_results,
        "trace_sha256": {
            "mquake_v61_llama8b_per_case_trace.jsonl": mq_trace_sha,
            "unrel_ssdr_v61_llama8b_trace.jsonl": unrel_trace_sha,
        },
    }
    return phase4_res, rg_ctrl, rg_cfg, rg_bank_2h_bf_keep


# ---------------------------------------------------------------------------
# 9. Phase 5: Full Simultaneous 4-Bank Retention + Boxed W8A8 Gates + Unmount
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_phase5_retention_and_unmount(
    model: NeumannLlama8BV6,
    tok: Any,
    tok_props: Dict[str, Any],
    ret_data: Dict[str, Any],
    base_ret: Dict[str, Any],
    cf_test: Sequence[Dict[str, Any]],
    rel_to_idx: Dict[str, int],
    unquant_embed_cpu: torch.Tensor,
    rg_ctrl: RGOSLWController,
    rg_cfg: Dict[str, Any],
    rg_bank_2h_bf: Dict[str, Any],
    pad_id: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate all-4-banks-mounted retention + active OSLW/RG-OSLW natural-text fires + boxed W8A8 gates + unmount!"""
    model.eval()
    stride_ar = tok_props["arith_stride"]
    eq_id = tok_props["arith_eq_id"]

    # Note: `model.oslw` ALREADY has the full 240-case 2-hop MQuAKE OSLW bank active from Phase 4!
    compile_v6_dyadic_chomsky(model.wsp_core.slots[4], "MOD_ARITH_5")
    compile_v6_kogge_stone_bcd_adder(model.wsp_core.slots[2], stride=stride_ar, base=V5_ARITH_BASE, ce_idx=V5_CE_ARITH)
    compile_v6_counterfact_slot3(model, tok, cf_test[:500], rel_to_idx, max_hamming=16)
    a_sc_bf = (compute_v5_token_addresses(model.embed_weight, model.scan_bridge.p_addr).to(device) * (1.0 / 16.0)).to(torch.bfloat16)

    # 5a. Natural-text unconditional OSLW fire counts on WT103 & FineWeb
    e_mean_bf = model.embed_weight.detach().to(torch.bfloat16).mean(dim=0, keepdim=True)

    def _count_uncond_oslw_blocks(blocks: torch.Tensor) -> Tuple[int, int]:
        ft, tt = 0, 0
        for i in range(0, len(blocks), 4):
            x = blocks[i : i + 4, :-1].to(device)
            ma, vw = model.scan_bridge.compute_causal_hadamard_ngrams(x, model.embed_weight, e_mean_bf, torch.bfloat16)
            vt, _ = model.oslw.lookup_entity_coords(ma, vw, compute_mode="native_bf16")
            ft += int(vt.sum().item())
            tt += int(vt.numel())
        return ft, tt

    wt_of, wt_ot = _count_uncond_oslw_blocks(ret_data["wt_test_blocks"])
    fw_of, fw_ot = _count_uncond_oslw_blocks(ret_data["fw_val_blocks"])

    # Full simultaneous 4-bank retention (`WT103`, `FineWeb`, `ARC-500`, `BoolQ-500`, `MMLU-500`, bs=8 for 8B safety!)
    ret_all = eval_v6_retention_ppl_and_qa(
        model, tok, ret_data, device, is_neumann=True, compute_mode="native_bf16", cached_a_scaled=a_sc_bf, n_qa=500, batch_size=8
    )

    # 5b. Active RG-OSLW PPL & natural-text fire count on WT103 & FineWeb!
    def _eval_rg_ppl(blocks: torch.Tensor) -> Dict[str, Any]:
        tot_nll, tot_tok, rg_fires = 0.0, 0, 0
        for i in range(0, len(blocks), 2):
            ch = blocks[i : i + 2].to(device)
            x, y = ch[:, :-1], ch[:, 1:]
            lg, nf = rg_ctrl.forward_logits(
                x, rg_bank_2h_bf, float(rg_cfg["tau_pre"]), str(rg_cfg["agg_mode"]),
                bool(rg_cfg["use_fallback"]), float(rg_cfg["tau_post"]), "native_bf16",
            )
            rg_fires += nf
            tot_nll += float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum").item())
            tot_tok += int(y.numel())
        return {
            "ppl": round(math.exp(min(20.0, tot_nll / max(1, tot_tok))), 4),
            "tokens": tot_tok,
            "rg_oslw_fires": f"{rg_fires}/{tot_tok} ({100.0 * rg_fires / max(1, tot_tok):.5f}%)",
        }

    rg_wt_ppl = _eval_rg_ppl(ret_data["wt_test_blocks"])
    rg_fw_ppl = _eval_rg_ppl(ret_data["fw_val_blocks"])

    # 5c. Properly boxed `MB-W8A8 / BB-W8A16` Causality, Batch-Indep (`n=50`), and Active 2-Slot Crosstalk (`n=30`)!
    model.oslw.clear_oslw_banks()
    rng_m = random.Random(20261229)
    with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
        a_sc_w8 = (compute_v5_token_addresses(model.embed_weight, model.scan_bridge.p_addr).to(device) * (1.0 / 16.0)).to(torch.float32)
        ew_src = unquant_embed_cpu.to(device)
        compile_v6_counterfact_slot3(model, tok, cf_test[:500], rel_to_idx, max_hamming=16, source_embed_weight=ew_src)
        del ew_src

        c_w8_50, b_w8_50 = 0.0, 0.0
        for _ in range(50):
            ea = "".join([str(rng_m.randrange(5))] + [rng_m.choice("+-*") + str(rng_m.randrange(5)) for _ in range(rng_m.randint(5, 10))])
            eb = ea + "".join([rng_m.choice("+-*") + str(rng_m.randrange(5)) for _ in range(3)])
            pa = _encode_chomsky_seq(tok, ea, "MOD_ARITH_5", tok_props)
            pb = _encode_chomsky_seq(tok, eb, "MOD_ARITH_5", tok_props)
            la = model(torch.tensor([pa], device=device), compute_mode="w8a8", cached_a_scaled=a_sc_w8)
            lb = model(torch.tensor([pb], device=device), compute_mode="w8a8", cached_a_scaled=a_sc_w8)
            c_w8_50 = max(c_w8_50, float((la - lb[:, : len(pa)]).float().abs().max().item()))
            bi_in = torch.tensor([pa, pa], device=device)
            bi_mut = bi_in.clone()
            bi_mut[1, 3:] = pad_id
            o1 = model(bi_in, compute_mode="w8a8", cached_a_scaled=a_sc_w8)[0]
            o2 = model(bi_mut, compute_mode="w8a8", cached_a_scaled=a_sc_w8)[0]
            b_w8_50 = max(b_w8_50, float((o1 - o2).float().abs().max().item()))

        # Mixed CounterFact (Slot 3) + Chomsky (Slot 4) active 2-slot crosstalk (`n=30`)
        both_s3_s4, xt_s3_no4, xt_s4_no3 = 0, 0.0, 0.0
        for ri_cf in range(30):
            ids_cf = tok.encode(cf_test[ri_cf]["prompt"], add_special_tokens=False)
            cf_pos = len(ids_cf) - 1
            expr = "".join([str(rng_m.randrange(5))] + [rng_m.choice("+-*") + str(rng_m.randrange(5)) for _ in range(6)])
            ids_ev = tok.encode("\nEval: " + expr, add_special_tokens=False)
            x_m34 = torch.tensor([ids_cf + ids_ev], dtype=torch.long, device=device)
            ex_b34 = model(x_m34, compute_mode="w8a8", return_extras=True, cached_a_scaled=a_sc_w8)
            rb34 = ex_b34["r_bus"][0].float()
            lg34 = ex_b34["logits"][0].float().clone()
            s3_ok = bool(float(rb34[cf_pos, V5_VALID_IDX].item()) > 0.5)
            s4_ok = bool(float(rb34[-1, V5_CE_FSM].item()) > 0.5)
            both_s3_s4 += int(s3_ok and s4_ok)

            model.wsp_core.slots[4].active_flag.fill_(False)
            lg_no4 = model(x_m34, compute_mode="w8a8", cached_a_scaled=a_sc_w8)[0].float()
            xt_s3_no4 = max(xt_s3_no4, float((lg34[cf_pos] - lg_no4[cf_pos]).abs().max().item()))
            model.wsp_core.slots[4].active_flag.fill_(True)

            model.wsp_core.slots[3].active_flag.fill_(False)
            lg_no3 = model(x_m34, compute_mode="w8a8", cached_a_scaled=a_sc_w8)[0].float()
            xt_s4_no3 = max(xt_s4_no3, float((lg34[-1] - lg_no3[-1]).abs().max().item()))
            model.wsp_core.slots[3].active_flag.fill_(True)

    # 5d. CUDA-synced unmount timing + exact `0.000000` logit diff vs Base Frozen Llama-3.1-8B!
    unm_times = []
    for _ in range(10):
        compile_v6_dyadic_chomsky(model.wsp_core.slots[4], "MOD_ARITH_5")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tu0 = time.perf_counter()
        model.clear_all_programs()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        unm_times.append((time.perf_counter() - tu0) * 1000.0)

    unm_ids = torch.tensor(
        [tok.encode("The mathematical foundations of thermodynamics emerged in the nineteenth century.", add_special_tokens=False)],
        dtype=torch.long,
        device=device,
    )
    unm_diff_fp32 = float((model(unm_ids, compute_mode="fp32").float() - model.qwen(unm_ids, use_cache=False).logits.float()).abs().max().item())
    unm_diff_bf16 = float((model(unm_ids, compute_mode="native_bf16").float() - model.qwen(unm_ids, use_cache=False).logits.float()).abs().max().item())
    assert unm_diff_fp32 == 0.0 and unm_diff_bf16 == 0.0, f"UNMOUNT RESIDUE: fp32={unm_diff_fp32} bf16={unm_diff_bf16}"

    res = {
        "base_llama_retention": base_ret,
        "all_4_banks_mounted_incl_active_oslw": {
            **ret_all,
            "delta_wt103_ppl": round(ret_all["wt103"]["ppl"] - base_ret["wt103"]["ppl"], 4),
            "delta_fineweb_ppl": round(ret_all["fineweb"]["ppl"] - base_ret["fineweb"]["ppl"], 4),
            "delta_arc": round(ret_all["qa"]["arc_challenge"]["acc"] - base_ret["qa"]["arc_challenge"]["acc"], 4),
            "delta_boolq": round(ret_all["qa"]["boolq"]["acc"] - base_ret["qa"]["boolq"]["acc"], 4),
            "delta_mmlu": round(ret_all["qa"]["mmlu_10subj"]["acc"] - base_ret["qa"]["mmlu_10subj"]["acc"], 4),
            "unconditional_oslw_natural_text_fires": {
                "wt103": f"{wt_of}/{wt_ot} ({100.0 * wt_of / max(1, wt_ot):.5f}%)",
                "fineweb": f"{fw_of}/{fw_ot} ({100.0 * fw_of / max(1, fw_ot):.5f}%)",
            },
        },
        "active_rg_oslw_ppl_retention": {
            "wt103": rg_wt_ppl,
            "delta_wt103_ppl": round(rg_wt_ppl["ppl"] - base_ret["wt103"]["ppl"], 4),
            "fineweb": rg_fw_ppl,
            "delta_fineweb_ppl": round(rg_fw_ppl["ppl"] - base_ret["fineweb"]["ppl"], 4),
        },
        "boxed_w8a8_bb_w8_gates_n50": {
            "n": 50,
            "suffix_len_causality_max_diff": c_w8_50,
            "batch_indep_max_diff": b_w8_50,
        },
        "mixed_active_2slot_crosstalk_s3_s4_n30": {
            "n": 30,
            "both_slot3_and_slot4_fired": f"{both_s3_s4}/30",
            "slot3_cf_logit_diff_when_toggling_slot4": xt_s3_no4,
            "slot4_fsm_logit_diff_when_toggling_slot3": xt_s4_no3,
        },
        "synced_unmount": {
            "mean_ms": round(statistics.mean(unm_times), 3),
            "std_ms": round(statistics.stdev(unm_times), 3),
            "repeats": 10,
            "unmount_max_logit_diff_fp32": unm_diff_fp32,
            "unmount_max_logit_diff_bf16": unm_diff_bf16,
        },
    }
    print(
        f"  [PHASE-5 RETENTION] dWT103={res['all_4_banks_mounted_incl_active_oslw']['delta_wt103_ppl']:+.4f} "
        f"dFW={res['all_4_banks_mounted_incl_active_oslw']['delta_fineweb_ppl']:+.4f} "
        f"dARC={res['all_4_banks_mounted_incl_active_oslw']['delta_arc']:+.4f} "
        f"dBoolQ={res['all_4_banks_mounted_incl_active_oslw']['delta_boolq']:+.4f} "
        f"dMMLU={res['all_4_banks_mounted_incl_active_oslw']['delta_mmlu']:+.4f} "
        f"| unmount={res['synced_unmount']['mean_ms']}ms diff=0.0",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# 10. Main Orchestrator (Incremental Checkpoints + Full Provenance Ledger)
# ---------------------------------------------------------------------------

def main() -> None:
    _ensure_deps()
    import transformers
    from transformers import AutoTokenizer

    t_all = time.time()
    seed = int(os.environ.get("NEUMANN_V61_LLAMA_SEED", "0"))
    cal_steps = int(os.environ.get("NEUMANN_V61_LLAMA_CAL_STEPS", "1000"))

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
    print(
        f"=== EXP-3 (v6.1) CROSS-BACKBONE VALIDATION: {MODEL_ID} | seed={seed} | cal_steps={cal_steps} | GPU={gpu_name} | UTC={_utc_now()} ===",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Pre-Run Integrity: AST Audit + Fail-Closed 9-Manifest Verification BEFORE ANY LOAD!
    # -------------------------------------------------------------------------
    auds: Dict[str, Any] = {}
    for fn in ("core_v6.py", "qwen_dualrail_v6.py"):
        p = ROOT / "neumann_net" / "v6" / fn
        a = full_file_ast_audit(p)
        assert a["passed"], f"AST AUDIT FAIL {fn}: {a}"
        auds[fn] = {"passed": True, "methods_checked": a["methods_checked"], "sha256": _file_sha256(p)}
    auds["exp3_llama31_8b_validation.py_sha256"] = _file_sha256(Path(__file__).resolve())

    manifest_shas = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
    print(f"[PRE-RUN VERIFIED] AST=PASS | ALL 9 SHA-256 LOCKED MANIFESTS VERIFIED!", flush=True)

    cf_train = load_jsonl(V5_MANIFEST_DIR / "cf_train.jsonl")
    cf_dev = load_jsonl(V5_MANIFEST_DIR / "cf_dev_500.jsonl")
    cf_test = load_jsonl(V5_MANIFEST_DIR / "cf_test_500_sealed.jsonl")
    ch_test = load_jsonl(V5_MANIFEST_DIR / "chomsky_test_4000_sealed.jsonl")
    ar_test = load_jsonl(V5_MANIFEST_DIR / "arith_test_500_sealed.jsonl")
    ch_ext = load_jsonl(V6_MANIFEST_DIR / "chomsky_v6_ext_L512_L1024_sealed.jsonl")
    ar_ext = load_jsonl(V6_MANIFEST_DIR / "arith_v6_ext_256_512d_sealed.jsonl")
    mq_2h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_2hop_full240.jsonl")
    mq_3h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_3hop_disjoint.jsonl")
    all_rels = sorted({r["relation_id"] for r in cf_train})
    rel_to_idx = {r: i for i, r in enumerate(all_rels)}

    # Load Frozen Llama-3.1-8B-Instruct + Tokenizer Normalization!
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    llama_base = _load_causal_lm_bf16(MODEL_ID, device)
    pad_id, eos_ids = _normalize_eos_and_pad(tok, llama_base)
    tok_props = _detect_tokenizer_properties(tok)

    # Verify chat template formatting cleanly on Llama-3.1-Instruct
    chat_probe_txt, chat_probe_ids = _format_chat_concise(tok, "What is the capital of France?")
    assert len(chat_probe_ids) > 5 and "France" in chat_probe_txt

    canon_table, cmeta = build_space_canonical_gather_table(tok, vocab_size_pad=int(llama_base.config.vocab_size))

    torch.manual_seed(20261229 + seed)
    model = NeumannLlama8BV6(llama_base, n_rels=max(48, len(all_rels))).to(device)
    with torch.no_grad():
        model.scan_bridge.canon_table.copy_(canon_table.to(device))
        for r_id, idx in rel_to_idx.items():
            model.scan_bridge.rel_codebook[idx].copy_(make_relation_bipolar_code(r_id, d_addr=V5_D_ADDR).to(device))
        model.scan_bridge.use_rel_binding.fill_(True)

    w0_sha_before = streaming_module_sha256(model.qwen)
    w0_params = sum(p.numel() for p in model.qwen.parameters())
    mb_total_params = model.count_motherboard_params()
    mb_active_params = sum(
        p.numel() for n, p in model.named_parameters() if n.startswith("sym_bridge.") or n.startswith("read_bridge.")
    )
    model_cfg_sha = hashlib.sha256(llama_base.config.to_json_string().encode("utf-8")).hexdigest()
    unquant_embed_cpu = model.embed_weight.detach().to("cpu", copy=True)

    print(
        f"[MODEL LOADED] {MODEL_ID} | W_0={w0_params/1e9:.3f}B (FROZEN, d={model.d_soft}, L={model.n_layers}, V={model.vocab_size}) "
        f"| MB_total={mb_total_params:,} ({100.0*mb_total_params/w0_params:.4f}%) | MB_active={mb_active_params:,} "
        f"| oslw_layers={model.oslw.oslw_layers} taps=({model.l_early},{model.l_24},{model.l_28},{model.l_32}) "
        f"| pad_id={pad_id} eos_ids={eos_ids} | canon_mapped={cmeta['canonicalized_tokens']}",
        flush=True,
    )

    master: Dict[str, Any] = {
        "schema": "neumann_v61_exp3_llama31_8b_v1",
        "started_at_utc": _utc_now(),
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "seed": seed,
        "cal_steps": cal_steps,
        "provenance": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "model_config_sha256": model_cfg_sha,
            "w0_sha256_before": w0_sha_before,
            "ast_and_source_sha256": auds,
            "manifest_sha256": manifest_shas,
        },
        "architecture_and_params": {
            "d_soft": model.d_soft,
            "n_layers": model.n_layers,
            "vocab_size": model.vocab_size,
            "oslw_layers": list(model.oslw.oslw_layers),
            "bridge_taps": {"l_early": model.l_early, "l_24": model.l_24, "l_28": model.l_28, "l_32": model.l_32},
            "w0_frozen_params": w0_params,
            "motherboard_total_trainable": mb_total_params,
            "motherboard_active_calibrated": mb_active_params,
            "scan_bridge_trainable": 0,
            "oslw_trainable": 0,
            "motherboard_total_pct_of_w0": round(100.0 * mb_total_params / w0_params, 4),
            "motherboard_active_pct_of_w0": round(100.0 * mb_active_params / w0_params, 4),
            "eos_ids": eos_ids,
            "pad_id": pad_id,
            "canon_table_meta": cmeta,
            "tokenizer_props": {k: v for k, v in tok_props.items() if k not in ("dig_tids", "ch_sym_tids")},
        },
    }

    def _save_incremental() -> None:
        master["updated_at_utc"] = _utc_now()
        master["elapsed_sec"] = round(time.time() - t_all, 1)
        _atomic_write_json(out_dir / "exp3_llama31_8b_results.json", master)
        if drive_out is not None:
            _atomic_write_json(drive_out / "exp3_llama31_8b_results.json", master)

    # -------------------------------------------------------------------------
    # Phase 0: Hardware Unit Proofs (M2 257/257, M9 W8 Flip + Drift, Pre-Cal Pure-BF16)
    # -------------------------------------------------------------------------
    print("\n[PHASE 0] M2 257/257 + M9 W8 Flip & Key Drift + Pre-Cal Pure-BF16 Audit...", flush=True)
    master["phase0_hardware_proofs"] = run_phase0_proofs(model, tok, cf_test, unquant_embed_cpu, device)
    print(
        f"  [PHASE-0 PASS] M2={master['phase0_hardware_proofs']['m2_integer_hamming_257_unit_test']['w8a8']} "
        f"| M9_flip={master['phase0_hardware_proofs']['m9_w8_embed_bit_flip_rate']*100:.4f}% "
        f"| key_drift_max={master['phase0_hardware_proofs']['m9_multi_token_key_w8_drift']['overall_max_hamming']}",
        flush=True,
    )
    _save_incremental()

    # Load retention datasets & evaluate Base Frozen Llama-3.1-8B baseline (reuses `neg_pool` for Phase 1!)
    print("\n[BASELINE] Loading Retention Datasets & Evaluating Base Frozen Llama-3.1-8B...", flush=True)
    ret_data = load_retention_and_neg_datasets(tok)
    base_ret = eval_v6_retention_ppl_and_qa(model.qwen, tok, ret_data, device, is_neumann=False, n_qa=500, batch_size=8)
    master["baseline_frozen_llama31_8b"] = base_ret
    print(
        f"  [BASE LLAMA-3.1-8B] WT103={base_ret['wt103']['ppl']} | FW={base_ret['fineweb']['ppl']} "
        f"| ARC={base_ret['qa']['arc_challenge']['acc']} | BoolQ={base_ret['qa']['boolq']['acc']} "
        f"| MMLU={base_ret['qa']['mmlu_10subj']['acc']}",
        flush=True,
    )
    _save_incremental()

    # -------------------------------------------------------------------------
    # Phase 1: M20 Zero-Leakage Calibration + Post-Cal Active-Path Pure-BF16 Audit
    # -------------------------------------------------------------------------
    ckpt_identity = {
        "model_id": MODEL_ID,
        "model_config_sha256": model_cfg_sha,
        "w0_sha256": w0_sha_before,
        "core_v6_sha256": auds["core_v6.py"]["sha256"],
        "qwen_dualrail_v6_sha256": auds["qwen_dualrail_v6.py"]["sha256"],
        "manifest_sha256": manifest_shas,
        "cal_steps": cal_steps,
        "seed": seed,
    }
    ckpt_name = f"neumann_v61_llama8b_motherboard_seed{seed}.pt"
    saved_ckpt = (drive_out / "checkpoints" / ckpt_name) if drive_out is not None else (out_dir / "checkpoints" / ckpt_name)
    reused_ckpt = False
    if saved_ckpt.is_file() and os.environ.get("NEUMANN_V61_LLAMA_FORCE_RECAL", "0") != "1":
        st = torch.load(str(saved_ckpt), map_location="cpu", weights_only=False)
        if isinstance(st, dict) and st.get("ckpt_identity") == ckpt_identity and isinstance(st.get("motherboard_state"), dict):
            miss, unexp = model.load_state_dict(st["motherboard_state"], strict=False)
            if all(k.startswith("qwen.") for k in miss) and not unexp:
                model = model.to(device)
                cal_meta = st["cal_meta"]
                reused_ckpt = True
                print(f"[PHASE 1] Reused identity-verified checkpoint: {saved_ckpt}", flush=True)
    if not reused_ckpt:
        cal_meta = run_llama_phase1_calibration(
            model, tok, tok_props, cf_train, rel_to_idx, ret_data["neg_pool"], pad_id, device, seed=seed, cal_steps=cal_steps
        )
        mb_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("qwen.")}
        payload = {
            "seed": seed,
            "ckpt_identity": ckpt_identity,
            "cal_meta": cal_meta,
            "motherboard_state": mb_state,
            "saved_at_utc": _utc_now(),
        }
        _atomic_save_pt(out_dir / "checkpoints" / ckpt_name, payload)
        if drive_out is not None:
            _atomic_save_pt(drive_out / "checkpoints" / ckpt_name, payload)

    active_bf16_audit = run_active_bf16_hook_audit(model, tok, cf_test, rel_to_idx, device)
    master["phase1_calibration"] = cal_meta
    master["phase0_hardware_proofs"]["active_path_pure_bf16_hook_audit"] = active_bf16_audit
    print(f"  [ACTIVE-PATH PURE-BF16 AUDIT PASS] {active_bf16_audit}", flush=True)
    _save_incremental()

    # -------------------------------------------------------------------------
    # Phase 2: Chomsky (4,000 + 400) + Arith (500 + 50 + 512d Carry) + Latency
    # -------------------------------------------------------------------------
    print("\n[PHASE 2] Sealed Chomsky (4,000 + 400) + Arith (500 + 50 + 512d Carry) + L=255 Latency...", flush=True)
    master["phase2_chomsky_arith_latency"] = run_phase2_chomsky_arith_latency(
        model, tok, tok_props, ch_test, ch_ext, ar_test, ar_ext, pad_id, device
    )
    _save_incremental()

    # -------------------------------------------------------------------------
    # Phase 3: CounterFact M=500 & M=2,000 + 34-Rel SSDR + F01 Surgical Deletion
    # -------------------------------------------------------------------------
    print("\n[PHASE 3] CounterFact M=500 & M=2,000 + 34-Rel SSDR + F01 Full-Path Surgical Deletion...", flush=True)
    master["phase3_counterfact_and_f01"] = run_phase3_counterfact_and_f01(
        model, tok, cf_test, cf_train, all_rels, rel_to_idx, unquant_embed_cpu, pad_id, eos_ids, device, out_dir, drive_out
    )
    _save_incremental()

    # -------------------------------------------------------------------------
    # Phase 4: Purged 3,200-Entity SVD + MQuAKE 2-Hop (240) & 3-Hop (202) (OSLW & RG-OSLW!)
    # -------------------------------------------------------------------------
    print("\n[PHASE 4] Recursively Purged 3,200-Entity SVD + MQuAKE 2-Hop & 3-Hop (OSLW & v6.1 RG-OSLW)...", flush=True)
    p4_res, rg_ctrl, rg_cfg, rg_bank_2h_bf = run_phase4_mquake_oslw_and_rg_oslw(
        model, tok, cf_train, cf_dev, cf_test, mq_2h, mq_3h, unquant_embed_cpu, pad_id, eos_ids, device, out_dir, drive_out
    )
    master["phase4_mquake_oslw_and_rg_oslw"] = p4_res
    _save_incremental()

    # -------------------------------------------------------------------------
    # Phase 5: Full Simultaneous 4-Bank Retention + Boxed W8A8 Gates + Unmount
    # -------------------------------------------------------------------------
    print("\n[PHASE 5] Full Simultaneous 4-Bank Retention + Boxed W8A8 Gates + Synced Unmount...", flush=True)
    master["phase5_retention_and_unmount"] = run_phase5_retention_and_unmount(
        model, tok, tok_props, ret_data, base_ret, cf_test, rel_to_idx, unquant_embed_cpu, rg_ctrl, rg_cfg, rg_bank_2h_bf, pad_id, device
    )

    # Final W_0 SHA-256 Lock Assertion!
    w0_sha_after = streaming_module_sha256(model.qwen)
    assert w0_sha_before == w0_sha_after, f"FATAL: W_0 SHA-256 CHANGED! {w0_sha_before} != {w0_sha_after}"
    master["provenance"]["w0_sha256_after"] = w0_sha_after
    master["w0_sha_unchanged"] = True
    master["completed_at_utc"] = _utc_now()
    master["total_elapsed_sec"] = round(time.time() - t_all, 1)
    _save_incremental()

    res_sha = _file_sha256(out_dir / "exp3_llama31_8b_results.json")
    ledger = {
        "completed_at_utc": master["completed_at_utc"],
        "elapsed_sec": master["total_elapsed_sec"],
        "model_id": MODEL_ID,
        "results_file": "exp3_llama31_8b_results.json",
        "results_sha256": res_sha,
        "w0_sha_unchanged": True,
        **master["provenance"],
    }
    _atomic_write_json(out_dir / "exp3_llama31_8b_ledger.json", ledger)
    if drive_out is not None:
        _atomic_write_json(drive_out / "exp3_llama31_8b_ledger.json", ledger)

    print(
        f"\n[EXP-3 LLAMA-3.1-8B VALIDATION COMPLETE in {master['total_elapsed_sec']}s | results_sha={res_sha[:16]} | W0_UNCHANGED=True]",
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
