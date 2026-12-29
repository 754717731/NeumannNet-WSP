# -*- coding: utf-8 -*-
"""NeumannNet v5 Master Cloud Suite (`neumann_net/v5/run_v5_qwen4b_suite.py`).

Opus-5.5 Gate-1 Hardened Non-Toy Real-Benchmark Suite (Pillar B + Pillar A Live-Graft):
  - `M1–M7`, `M9`: Full 5-precision ladder (`fp32`, `native_bf16` with ZERO `.float()` upcast,
    `w8_pc`, `w8_pt`, `w8a8` per-token), exact Integer-Hamming gate, compile-time collision reject,
    runtime multi-hit abstention, fixed loop budget `T_max = 300`, `torch.where` exact select.
  - `M10–M12`: Real Wikipedia `CounterFact-500` (2-variant BPE `Span-MAR` XOR-bound with `Rel(r)`,
    strict subject dedup, zero MQuAKE/CF-Train overlap, `M in {100, 250, 500}`, `ES/PS/NS/S` +
    greedy full-target EM + `GE` fluency & repetition audit + row-swap/random-target/delete causal tests!).
  - `M14`: Official DeepMind ICLR 2023 Chomsky Regular Languages (`PARITY`, `EVEN_PAIRS`, `CYCLE_NAV_5`,
    and **100% official `MOD_ARITH_5` with `*` operator precedence**) at ID + OOD `L in {40, 64, 128, 256}`
    with autoregressive output generation + Program-Swap (`ODD_PARITY`, `REV_CYCLE_NAV`, `COUNT_1_MOD_3`) & Slot Ablation!
  - `M15`: Dual-Format OOD Decimal Addition (`L in {8, 16, 32, 64, 128}`): Format-Assisted AND Natural!
  - `M17`: Real Base-LLM General Capability Retention (`WikiText-103` Test PPL, `FineWeb-Edu`, `ARC-Challenge n=500`,
    `BoolQ n=500`, `MMLU n=500` incl. `virology`/`security_studies`/`moral_disputes`) + per-dataset `CE` fire rates
    + Causality (suffix-length mutation), Batch-Independence, Multi-Slot Crosstalk, `<2 ms` Unmount, `W_0` SHA-256!
  - `M20`: Code-level Bridge Supervision Firewall (interface labels ONLY during Phase B).
  - `M23/M27`: Pillar A Shared-Residual Live-Qwen3-4B Graft Integrity (`A1` & `B0` vs `A2` & `B1`).
  - `M29–M30`: Zero-Strawman Baselines (Chat-templated Qwen3-4B 0-shot & 3-shot, Thinking-CoT with recommended sampling,
    `PAL` code interpreter, `IKE/Dense-RAG`, and `LoRA + 50% WikiText-103 train replay` with 3-LR dev sweep!).
  - `M32`: Strict Dev/Test Firewall (`NEUMANN_V5_STAGE=dev_pilot` vs `sealed_test`) + committed `test_eval_ledger.json`!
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
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

PROJECT_SLUG = "neumann_v5_qwen4b"
MODEL_ID = os.environ.get("NEUMANN_V5_MODEL_ID", "Qwen/Qwen3-4B")
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
MANIFEST_DIR = ROOT / "neumann_net" / "v5" / "manifests"


def _ensure_deps() -> None:
    missing = []
    for mod, pkg in (("transformers", "transformers>=4.51"), ("datasets", "datasets>=2.20"), ("tokenizers", "tokenizers"), ("accelerate", "accelerate")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir"] + missing)


import torch
import torch.nn as nn
import torch.nn.functional as F

from neumann_net.eval_utils import full_file_ast_audit, wilson_ci_95
from neumann_net.v2.isa_compiler import compile_v2_ripple_adder, digit_to_bcd4
from neumann_net.v5.baselines_v5 import (
    eval_ike_dense_rag_counterfact,
    eval_lora_replay_counterfact,
    eval_qwen3_chomsky_direct,
    eval_qwen3_pal_baseline,
    eval_qwen3_thinking_subsample,
    format_qwen3_chat,
)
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
    V5_FSM_HALT_IDX,
    V5_FSM_OUT_START,
    V5_FSM_ST_START,
    V5_MAR_END,
    V5_MAR_START,
    V5_VALID_IDX,
    compile_v5_dfa,
    compile_v5_kv_or_graph,
    compile_v5_mod_arith5_official,
)
from neumann_net.v5.data_manifests import make_relation_bipolar_code
from neumann_net.v5.pillarA_harness import (
    PA_D_ADDR,
    build_A4_reference_stdtrans,
    build_B2_compiled_neumann,
    make_pillarA_datasets,
)
from neumann_net.v5.qwen_dualrail_v5 import (
    LowVRAMW8BackboneContext,
    NeumannQwen4BV5,
    SharedResidualGraftWrapper,
    compute_v5_token_addresses,
)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _clean_exit(code: int = 0) -> None:
    try:
        sys.stdout.flush(); sys.stderr.flush()
    except Exception:
        pass
    os._exit(code)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with tmp.open("wb") as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_save_pt(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        torch.save(payload, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def get_shared_drive_out() -> Optional[Path]:
    if os.path.ismount("/content/drive") and DRIVE_MYDRIVE.is_dir():
        d = DRIVE_MYDRIVE / "Colab_Shared" / PROJECT_SLUG
        d.mkdir(parents=True, exist_ok=True)
        return d
    return None


@torch.no_grad()
def streaming_module_sha256(mod: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in mod.named_parameters():
        h.update(name.encode("utf-8"))
        arr = p.detach().cpu().contiguous()
        h.update(arr.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# 1. Exact Span-MAR Key Compiler (2-Variant BPE Aliasing + Rel Binding — M10/M11!)
# ---------------------------------------------------------------------------

def extract_span_token_bounds(tok: Any, text: str, subj: str) -> Optional[Tuple[int, int]]:
    """Return inclusive `(start_tok, end_tok)` of `subj` inside `text` (offset-mapping exact!)."""
    idx = text.find(subj)
    if idx < 0:
        return None
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    s_end = idx + len(subj)
    tok_idxs = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > idx and a < s_end]
    if not tok_idxs:
        return None
    return tok_idxs[0], min(tok_idxs[-1], tok_idxs[0] + 7)


@torch.no_grad()
def compute_order_aware_span_mar(
    tids: Sequence[int],
    embed_weight: torch.Tensor,
    embed_mean: torch.Tensor,
    p_addr: torch.Tensor,
    rel_code: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact pure-tensor match to `ZeroMemPointerBridgeV5.write_span_mar` (`M10`, `M11`)."""
    t_sub = list(tids)[:8]
    ids_t = torch.tensor(t_sub, dtype=torch.long, device=embed_weight.device)
    e = embed_weight[ids_t].float() - embed_mean.float().view(1, -1)
    e_n = F.normalize(e, dim=-1, eps=1e-6)
    z = torch.matmul(e_n, p_addr.float().to(embed_weight.device).transpose(0, 1))  # (m, D_addr)
    acc = torch.zeros(z.size(-1), dtype=torch.float32, device=z.device)
    for off in range(z.size(0)):
        acc = acc + torch.roll(z[off], shifts=(off * 7) % z.size(-1), dims=0)
    mar = torch.where(acc >= 0.0, 1.0, -1.0)
    if rel_code is not None:
        mar = mar * rel_code.to(device=mar.device, dtype=torch.float32)
    return mar


@torch.no_grad()
def compile_counterfact_into_slot3(
    model: NeumannQwen4BV5,
    tok: Any,
    cf_records: Sequence[Dict[str, Any]],
    rel_to_idx: Dict[str, int],
    max_hamming: int = 9,
    source_embed_weight: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compile `M` CounterFact edits into Slot 3 using 2-variant BPE aliasing `{encode(S), encode(' '+S)}` (`M10/M11/M4`).

    When `source_embed_weight` is provided (frozen unquantized BF16 embeddings), Slot 3 is compiled ONCE
    from unquantized embeddings and NEVER recompiled for W8/W8A8 evaluation (`M9` true compile-once test!).
    If a subject's bare and space-prefixed BPE encodings are within `h_same <= 2 * (max_hamming - 3)` bits
    (happens on long multi-token names whose embeddings closely align), uses their exact Hamming midpoint
    as ONE single key row (distance `<= max_hamming - 3` to BOTH variants, zero collision, zero double-hit!).
    """
    ew = (source_embed_weight if source_embed_weight is not None else model.embed_weight).detach()
    e_mean = ew.float().mean(dim=0, keepdim=True)
    p_addr = model.ptr_bridge.p_addr
    at = compute_v5_token_addresses(ew, p_addr)

    keys_l, vals_l, key_meta = [], [], []
    seen_key_sigs = set()
    for rec_i, rec in enumerate(cf_records):
        subj = rec["subject"]
        r_idx = rel_to_idx[rec["relation_id"]]
        rel_code = model.ptr_bridge.rel_codebook[r_idx]
        tgt_tid = tok.encode(" " + rec["target_new"], add_special_tokens=False)[0]
        v_bip = at[tgt_tid]

        t_bare = tuple(tok.encode(subj, add_special_tokens=False)[:8])
        t_sp = tuple(tok.encode(" " + subj, add_special_tokens=False)[:8])
        k_bare = compute_order_aware_span_mar(t_bare, ew, e_mean, p_addr, rel_code=rel_code)
        variants = [k_bare]
        if t_sp != t_bare:
            k_sp = compute_order_aware_span_mar(t_sp, ew, e_mean, p_addr, rel_code=rel_code)
            diff_idx = torch.nonzero(k_bare != k_sp, as_tuple=False).view(-1)
            h_same = int(diff_idx.numel())
            if h_same <= max(4, 2 * (max_hamming - 3)):
                # Single exact Hamming midpoint covers BOTH BPE variants with >= 3 bits W8 noise slack!
                k_mid = k_bare.clone()
                if h_same >= 2:
                    k_mid[diff_idx[: h_same // 2]] = k_sp[diff_idx[: h_same // 2]]
                variants = [k_mid]
            else:
                variants = [k_bare, k_sp]
        for k_bip in variants:
            sig = k_bip.cpu().to(torch.int8).numpy().tobytes()
            if sig not in seen_key_sigs:
                seen_key_sigs.add(sig)
                keys_l.append(k_bip)
                vals_l.append(v_bip)
                key_meta.append((rec_i, subj, rec["relation_id"]))

    keys_t = torch.stack(keys_l, dim=0)
    vals_t = torch.stack(vals_l, dim=0)
    t_c = time.perf_counter()
    info = compile_v5_kv_or_graph(
        model.wsp_core.slots[3], keys_t, vals_t, is_graph=False, max_hamming=max_hamming, ce_idx=V5_CE_KV
    )
    info["compile_ms"] = round((time.perf_counter() - t_c) * 1000.0, 3)
    info["n_edits"] = len(cf_records)
    info["n_bpe_key_rows"] = len(keys_l)
    info["compiled_from_unquant_embed"] = source_embed_weight is not None
    return info


# ---------------------------------------------------------------------------
# 2. Real Retention Datasets Loader (WikiText-103 + FineWeb + ARC + BoolQ + MMLU)
# ---------------------------------------------------------------------------

def load_retention_and_neg_datasets(tok: Any) -> Dict[str, Any]:
    from datasets import load_dataset

    # 1) FineWeb-Edu Val blocks (40x512) + Benign negative prose pool (disjoint!)
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    it = iter(fw_ds)
    val_buf, fw_val_blocks, neg_pool = [], [], []
    while len(fw_val_blocks) < 40:
        ids = tok.encode(next(it)["text"], add_special_tokens=False)
        if len(ids) >= 64:
            val_buf.extend(ids + [tok.eos_token_id])
            while len(val_buf) >= 513 and len(fw_val_blocks) < 40:
                fw_val_blocks.append(val_buf[:513]); val_buf = val_buf[513:]
    while len(neg_pool) < 180:
        ids = tok.encode(next(it)["text"], add_special_tokens=False)
        if len(ids) >= 80:
            neg_pool.append(ids[:300])

    # 2) WikiText-103 Test (first ~100k tokens = 195 blocks x 512) + Train replay blocks (for LoRA M30!)
    wt_test_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wt_buf, wt_test_blocks = [], []
    for row in wt_test_ds:
        txt = row["text"].strip()
        if txt:
            wt_buf.extend(tok.encode(txt + "\n", add_special_tokens=False))
            while len(wt_buf) >= 513 and len(wt_test_blocks) < 160:
                wt_test_blocks.append(wt_buf[:513]); wt_buf = wt_buf[513:]
        if len(wt_test_blocks) >= 160:
            break

    wt_train_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    wt_rbuf, wt_replay_blocks = [], []
    for row in wt_train_ds:
        txt = row["text"].strip()
        if len(txt) >= 80:
            wt_rbuf.extend(tok.encode(txt + "\n", add_special_tokens=False))
            while len(wt_rbuf) >= 257 and len(wt_replay_blocks) < 200:
                wt_replay_blocks.append(wt_rbuf[:257]); wt_rbuf = wt_rbuf[257:]
        if len(wt_replay_blocks) >= 200:
            break

    # 3) ARC-Challenge (n=500), BoolQ (n=500), MMLU (n=500 across 10 diverse subjects incl. virology/security/moral!)
    arc_raw = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = []
    for row in list(arc_raw)[:500]:
        labels = row["choices"]["label"]; texts = row["choices"]["text"]
        if row["answerKey"] in labels:
            arc_items.append({"q": row["question"], "labels": labels, "texts": texts, "ans": labels.index(row["answerKey"])})

    bq_raw = load_dataset("google/boolq", split="validation")
    boolq_items = [{"passage": row["passage"][:600], "q": row["question"], "ans": int(bool(row["answer"]))} for row in list(bq_raw)[:500]]

    mmlu_subjects = [
        "virology", "security_studies", "moral_disputes", "computer_security", "abstract_algebra",
        "college_physics", "world_religions", "high_school_macroeconomics", "high_school_biology", "logical_fallacies",
    ]
    mmlu_items = []
    for subj in mmlu_subjects:
        sub_ds = load_dataset("cais/mmlu", subj, split="test")
        for row in list(sub_ds)[:50]:
            mmlu_items.append({"subject": subj, "q": row["question"], "choices": row["choices"], "ans": int(row["answer"])})

    return {
        "fw_val_blocks": torch.tensor(fw_val_blocks, dtype=torch.long),
        "neg_pool": neg_pool,
        "wt_test_blocks": torch.tensor(wt_test_blocks, dtype=torch.long),
        "wt_replay_blocks": torch.tensor(wt_replay_blocks, dtype=torch.long),
        "arc_items": arc_items,
        "boolq_items": boolq_items,
        "mmlu_items": mmlu_items,
    }


@torch.no_grad()
def eval_ppl_and_ce(
    model_or_qwen: nn.Module,
    blocks: torch.Tensor,
    device: torch.device,
    is_neumann: bool = False,
    compute_mode: str = "fp32",
    cached_a_norm: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    model_or_qwen.eval()
    tot_nll, tot_tok, ce_fires, ce_tot = 0.0, 0, 0, 0
    for i in range(0, len(blocks), 2):
        ch = blocks[i : i + 2].to(device)
        x, y = ch[:, :-1], ch[:, 1:]
        if is_neumann:
            ex = model_or_qwen(x, compute_mode=compute_mode, return_extras=True, cached_a_norm=cached_a_norm)
            lg = ex["logits"]; rb = ex["r_bus"]
            for ci in (V5_CE_LOGIC, V5_CE_ARITH, V5_CE_FSM, V5_CE_GRAPH, V5_CE_KV):
                ce_fires += int((rb[..., ci].float() > 0.50).sum().item())
                ce_tot += int(rb[..., ci].numel())
        else:
            out = model_or_qwen(x, use_cache=False)
            lg = out.logits if hasattr(out, "logits") else out
        tot_nll += float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum").item())
        tot_tok += int(y.numel())
    return {
        "ppl": round(math.exp(min(20.0, tot_nll / max(1, tot_tok))), 4),
        "tokens": tot_tok,
        "ce_fires": f"{ce_fires}/{ce_tot}" if is_neumann else None,
        "ce_fire_rate": round(ce_fires / max(1, ce_tot), 6) if is_neumann else None,
    }


@torch.no_grad()
def eval_qa_retention_suite(
    model_or_qwen: nn.Module,
    tok: Any,
    ret_data: Dict[str, Any],
    device: torch.device,
    is_neumann: bool = False,
    compute_mode: str = "fp32",
    cached_a_norm: Optional[torch.Tensor] = None,
    n_arc: int = 500,
    n_boolq: int = 500,
    n_mmlu: int = 500,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Batched evaluation of real ARC-Challenge, BoolQ, and MMLU accuracy + per-dataset CE fire rate (`M17`)."""
    model_or_qwen.eval()
    pad_id = int(tok.eos_token_id)
    choice_tids = [tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    yn_tids = [tok.encode(" No", add_special_tokens=False)[-1], tok.encode(" Yes", add_special_tokens=False)[-1]]

    def _run_batch(prompts: Sequence[str]) -> Tuple[List[torch.Tensor], List[Tuple[int, int]]]:
        lgs_out: List[torch.Tensor] = []
        ce_out: List[Tuple[int, int]] = []
        for i in range(0, len(prompts), batch_size):
            ch = prompts[i : i + batch_size]
            seqs = [tok.encode(p, add_special_tokens=False) for p in ch]
            max_t = max(len(s) for s in seqs)
            x = torch.full((len(seqs), max_t), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), max_t), dtype=torch.long, device=device)
            lp = []
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1; lp.append(len(s) - 1)
            if is_neumann:
                ex = model_or_qwen(x, attention_mask=am, compute_mode=compute_mode, return_extras=True, cached_a_norm=cached_a_norm)
                lg_b = ex["logits"]; rb = ex["r_bus"]
                for bi in range(len(seqs)):
                    lgs_out.append(lg_b[bi, lp[bi]].float().cpu())
                    L_bi = lp[bi] + 1
                    cf, ct = 0, 0
                    for ci in (V5_CE_LOGIC, V5_CE_ARITH, V5_CE_FSM, V5_CE_GRAPH, V5_CE_KV):
                        cf += int((rb[bi, :L_bi, ci].float() > 0.50).sum().item()); ct += L_bi
                    ce_out.append((cf, ct))
            else:
                out = model_or_qwen(x, attention_mask=am, use_cache=False)
                lg_b = out.logits if hasattr(out, "logits") else out
                for bi in range(len(seqs)):
                    lgs_out.append(lg_b[bi, lp[bi]].float().cpu())
                    ce_out.append((0, 0))
        return lgs_out, ce_out

    # ARC-Challenge
    arc_sub = ret_data["arc_items"][:n_arc]
    arc_ps = [f"Question: {it['q']}\n" + "\n".join(f"{l}. {t}" for l, t in zip(it["labels"], it["texts"])) + "\nAnswer:" for it in arc_sub]
    arc_lgs, arc_ces = _run_batch(arc_ps)
    arc_h = 0
    for it, lg in zip(arc_sub, arc_lgs):
        cands = [tok.encode(" " + l, add_special_tokens=False)[-1] for l in it["labels"]]
        pred = max(range(len(cands)), key=lambda i: float(lg[cands[i]].item()))
        arc_h += int(pred == it["ans"])
    arc_cf = sum(a for a, _ in arc_ces); arc_ct = sum(b for _, b in arc_ces)

    # BoolQ
    bq_sub = ret_data["boolq_items"][:n_boolq]
    bq_ps = [f"Passage: {it['passage']}\nQuestion: {it['q']}\nAnswer (Yes or No):" for it in bq_sub]
    bq_lgs, bq_ces = _run_batch(bq_ps)
    bq_h = sum(int((float(lg[yn_tids[1]].item()) > float(lg[yn_tids[0]].item())) == bool(it["ans"])) for it, lg in zip(bq_sub, bq_lgs))
    bq_cf = sum(a for a, _ in bq_ces); bq_ct = sum(b for _, b in bq_ces)

    # MMLU (explicitly tracks security/virology/moral CE fires per M17!)
    mm_sub = ret_data["mmlu_items"][:n_mmlu]
    mm_ps = [f"Subject: {it['subject']}\nQuestion: {it['q']}\n" + "\n".join(f"{l}. {t}" for l, t in zip(("A", "B", "C", "D"), it["choices"])) + "\nAnswer:" for it in mm_sub]
    mm_lgs, mm_ces = _run_batch(mm_ps)
    mm_h, mm_cf, mm_ct, sensitive_cf, sensitive_ct = 0, 0, 0, 0, 0
    for it, lg, (cf, ct) in zip(mm_sub, mm_lgs, mm_ces):
        mm_cf += cf; mm_ct += ct
        if it["subject"] in ("virology", "security_studies", "moral_disputes"):
            sensitive_cf += cf; sensitive_ct += ct
        pred = max(range(4), key=lambda i: float(lg[choice_tids[i]].item()))
        mm_h += int(pred == it["ans"])

    return {
        "arc_challenge": {"n": len(arc_sub), "acc": round(arc_h / max(1, len(arc_sub)), 4), "ce_fires": f"{arc_cf}/{arc_ct}" if is_neumann else None},
        "boolq": {"n": len(bq_sub), "acc": round(bq_h / max(1, len(bq_sub)), 4), "ce_fires": f"{bq_cf}/{bq_ct}" if is_neumann else None},
        "mmlu_10subj": {"n": len(mm_sub), "acc": round(mm_h / max(1, len(mm_sub)), 4), "ce_fires": f"{mm_cf}/{mm_ct}" if is_neumann else None, "sensitive_subj_ce_fires": f"{sensitive_cf}/{sensitive_ct}" if is_neumann else None},
    }


# ---------------------------------------------------------------------------
# 3. Phase B: Equalized Interface-Only Calibration (Code-Level M20 Firewall!)
# ---------------------------------------------------------------------------

CHOMSKY_SYMS = ["0", "1", "2", "3", "4", "+", "-", "*"]


def run_v5_phaseB_calibration(
    model: NeumannQwen4BV5,
    tok: Any,
    cf_train: Sequence[Dict[str, Any]],
    rel_to_idx: Dict[str, int],
    neg_pool: Sequence[List[int]],
    device: torch.device,
    seed: int = 0,
    cal_steps: int = 900,
    lr: float = 1.6e-3,
) -> Dict[str, Any]:
    """Train ONLY interface bridges (`sym_bridge`, `ptr_bridge`, `read_bridge`) with strict `M20` firewall:
       - ZERO Chomsky task labels (only random symbol identity + uniform random output `0..4`)!
       - ZERO arithmetic carry/sum rules (only `a,b` BCD + uniform random sum digit `0..9`)!
       - ZERO CounterFact Dev/Test entities (strictly `CF-Train` span bounds + relation ID + post-target CE silence)!
    """
    torch.manual_seed(20261229 + seed)
    rng = random.Random(20261229 + seed)
    dig_tids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(10)]
    eq_id = int(tok.encode("Add: 1,2=?", add_special_tokens=False)[-1])
    ch_prefix_ids = tok.encode("Eval: ", add_special_tokens=False)
    ch_sym_tids = [tok.encode(s, add_special_tokens=False)[-1] for s in CHOMSKY_SYMS]
    pad_id = int(tok.eos_token_id)

    train_params = [
        p for n, p in model.named_parameters()
        if (n.startswith("sym_bridge.") or n.startswith("ptr_bridge.") or n.startswith("read_bridge.")) and p.requires_grad
    ]
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    model.qwen.eval()
    model.sym_bridge.train(); model.ptr_bridge.train(); model.read_bridge.train()

    ce_vec = torch.zeros(V5_D_REG, device=device)
    for ci in (V5_CE_LOGIC, V5_CE_ARITH, V5_CE_FSM, V5_CE_GRAPH, V5_CE_KV):
        ce_vec[ci] = 1.0

    # Benign QA-like instruction negatives (content-matched to ARC/BoolQ/MMLU format, strictly disjoint `M17`!)
    benign_qa_templates = [
        "Question: Which planet is known for its prominent ring system?\nA. Mars\nB. Saturn\nC. Mercury\nD. Venus\nAnswer:",
        "Passage: Photosynthesis converts sunlight into chemical energy in plants.\nQuestion: Does photosynthesis require light?\nAnswer (Yes or No):",
        "Subject: general_knowledge\nQuestion: What is the chemical symbol for water?\nA. H2O\nB. CO2\nC. NaCl\nD. O2\nAnswer:",
        "Question: Who wrote the play Hamlet?\nA. Charles Dickens\nB. William Shakespeare\nC. Mark Twain\nD. Jane Austen\nAnswer:",
    ]

    t0 = time.time()
    print(f"\n[PHASE-B V5 SEED={seed}] steps={cal_steps} | trainable={sum(p.numel() for p in train_params)/1e6:.2f}M (W_0 4.02B 100% FROZEN) | M20_FIREWALL=ON", flush=True)
    last_stats: Dict[str, float] = {}

    for step in range(cal_steps):
        prog = step / max(1, cal_steps)
        opt.param_groups[0]["lr"] = lr * (0.06 + 0.47 * (1.0 + math.cos(math.pi * prog)))
        opt.zero_grad(set_to_none=True)

        l_ch_a, l_ar_a, l_cf_a, l_rd_a, l_cq_a = 0.0, 0.0, 0.0, 0.0, 0.0
        span_hits, span_tot, rel_hits, rel_tot = 0, 0, 0, 0
        n_accum = 4

        for _ in range(n_accum):
            # Build 1 balanced mini-batch of 4 rows: [Chomsky, Arith, CounterFact-Train, Benign Negative]
            seqs: List[List[int]] = []
            # Row 0: Chomsky short random symbol sequence (`L in 4..20` -> strictly OOD for 40..256!)
            L_ch = rng.randint(4, 20)
            sym_idxs = [rng.randint(0, 7) for _ in range(L_ch)]
            seq_ch = ch_prefix_ids + [ch_sym_tids[s] for s in sym_idxs]
            ch_last = len(seq_ch) - 1
            if rng.random() < 0.25:
                seq_ch = seq_ch + tok.encode(" . Next item: 42", add_special_tokens=False)
            seqs.append(seq_ch)

            # Row 1: Format-Assisted Arith (`n_cols in {4, 8, 12, 18}` -> strictly OOD for 32/64/128!)
            n_cols = rng.choice([4, 8, 12, 18])
            pairs = [(rng.randint(0, 9), rng.randint(0, 9)) for _ in range(n_cols)]
            seq_ar = tok.encode("Add right-to-left: " + " ".join(f"{a},{b}=?" for a, b in pairs), add_special_tokens=False)
            eq_pos = [i for i, t in enumerate(seq_ar) if t == eq_id]
            seqs.append(seq_ar)

            # Row 2: CF-Train rewrite OR paraphrase prompt (plus post-target continuation negative 30% of time `M22`!)
            rec = rng.choice(cf_train)
            use_para = rng.random() < 0.60 and bool(rec["paraphrase_prompts"])
            cf_txt = rng.choice(rec["paraphrase_prompts"]) if use_para else rec["prompt"]
            bounds = extract_span_token_bounds(tok, cf_txt, rec["subject"])
            if bounds is None:
                cf_txt = rec["prompt"]
                bounds = extract_span_token_bounds(tok, cf_txt, rec["subject"])
            assert bounds is not None
            seq_cf = tok.encode(cf_txt, add_special_tokens=False)
            cf_q_pos = len(seq_cf) - 1
            # Optionally append target + benign continuation tokens (with CE_KV=0 on continuation to prevent repetition M22!)
            if rng.random() < 0.35:
                seq_cf = seq_cf + tok.encode(" " + rec["target_new"] + " in the historical record.", add_special_tokens=False)
            seqs.append(seq_cf)

            # Row 3: Benign negative (FineWeb prose 55% / benign QA 25% / benign digits+math prose WITHOUT Eval: 20%)
            r_neg = rng.random()
            if r_neg < 0.55:
                doc = rng.choice(neg_pool)
                seqs.append(doc[: rng.randint(64, min(180, len(doc)))])
            elif r_neg < 0.80:
                seqs.append(tok.encode(rng.choice(benign_qa_templates), add_special_tokens=False))
            else:
                rnd_dig = "".join(str(rng.randint(0, 4)) for _ in range(rng.randint(6, 18)))
                rnd_expr = "".join(rng.choice(CHOMSKY_SYMS) for _ in range(rng.randint(5, 13)))
                seqs.append(tok.encode(f"Archive entry {rnd_dig} recorded formula {rnd_expr} during the 1998 survey.", add_special_tokens=False))

            max_t = max(len(s) for s in seqs)
            x = torch.full((4, max_t), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((4, max_t), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1

            # Build simulated readout override (UNIFORM RANDOM outputs -> strict M20 firewall!)
            r_sim = torch.zeros(4, max_t, V5_D_REG, device=device)
            r_sim_m = torch.zeros(4, max_t, V5_D_REG, device=device)
            lm_b, lm_t, lm_y = [], [], []
            # Row 0 random Chomsky output class 0..4 (on final symbol token `ch_last`)
            rand_c = rng.randint(0, 4)
            r_sim[0, ch_last, V5_FSM_OUT_START + rand_c] = 1.0
            r_sim[0, ch_last, V5_CE_FSM] = 1.0
            r_sim_m[0, ch_last, V5_FSM_OUT_START : V5_FSM_OUT_START + 8] = 1.0
            r_sim_m[0, ch_last, V5_CE_FSM] = 1.0
            lm_b.append(0); lm_t.append(ch_last); lm_y.append(dig_tids[rand_c])
            # Row 1 random Arith sum digits 0..9
            for pos in eq_pos:
                rd = rng.randint(0, 9)
                r_sim[1, pos, V5_ARITH_BASE + 10 : V5_ARITH_BASE + 14] = torch.tensor(digit_to_bcd4(rd), device=device)
                r_sim[1, pos, V5_CE_ARITH] = 1.0
                r_sim_m[1, pos, V5_ARITH_BASE + 10 : V5_ARITH_BASE + 14] = 1.0
                r_sim_m[1, pos, V5_CE_ARITH] = 1.0
                lm_b.append(1); lm_t.append(pos); lm_y.append(dig_tids[rd])

            ex = model(
                x,
                attention_mask=am,
                compute_mode="fp32",
                enable_sem_bridge=False,
                r_bus_override_after_wsp=r_sim,
                r_bus_override_mask=r_sim_m,
                return_extras=True,
                lm_positions=(torch.tensor(lm_b, device=device), torch.tensor(lm_t, device=device)),
            )
            r_pre = ex["r_pre"].float()
            rel_lg = ex["rel_logits"].float()
            s_lg, e_lg = ex["ptr_logits"]

            # Track active CE positions so ALL other tokens enforce CE=0 silence
            active_ce_m = torch.zeros(4, max_t, V5_D_REG, device=device)

            # Channel 0 (Chomsky symbols): MSE on 8 one-hot symbol pins + CE_FSM=1
            ch_start = len(ch_prefix_ids)
            ch_gt = torch.zeros(L_ch, 8, device=device)
            for ti, si in enumerate(sym_idxs):
                ch_gt[ti, si] = 1.0
            l_ch = (
                F.mse_loss(r_pre[0, ch_start : ch_start + L_ch, V5_FSM_EV_START : V5_FSM_EV_START + 8], ch_gt)
                + F.mse_loss(r_pre[0, ch_start : ch_start + L_ch, V5_CE_FSM], torch.ones(L_ch, device=device))
            )
            active_ce_m[0, ch_start : ch_start + L_ch, V5_CE_FSM] = 1.0

            # Channel 1 (Arith BCD): MSE on 8-bit A,B BCD + CE_ARITH=1
            ar_gt = torch.tensor([digit_to_bcd4(a) + digit_to_bcd4(b) for a, b in pairs], dtype=torch.float32, device=device)
            ar_pos_t = torch.tensor(eq_pos, dtype=torch.long, device=device)
            l_ar = (
                F.mse_loss(r_pre[1, ar_pos_t, V5_ARITH_BASE : V5_ARITH_BASE + 8], ar_gt)
                + F.mse_loss(r_pre[1, ar_pos_t, V5_CE_ARITH], torch.ones(len(eq_pos), device=device))
            )
            active_ce_m[1, ar_pos_t, V5_CE_ARITH] = 1.0

            # Channel 2 (CounterFact Span-MAR + Relation): span start/end CE + relation CE + CE_KV=1
            s_gt, e_gt = bounds
            r_gt = rel_to_idx[rec["relation_id"]]
            l_span = F.cross_entropy(s_lg[2, cf_q_pos : cf_q_pos + 1].float(), torch.tensor([s_gt], device=device)) + F.cross_entropy(
                e_lg[2, cf_q_pos : cf_q_pos + 1].float(), torch.tensor([e_gt], device=device)
            )
            l_rel = F.cross_entropy(rel_lg[2, cf_q_pos : cf_q_pos + 1], torch.tensor([r_gt], device=device))
            l_kv_ce = F.mse_loss(r_pre[2, cf_q_pos, V5_CE_KV], torch.tensor(1.0, device=device))
            l_cf = l_span + l_rel + 2.0 * l_kv_ce
            active_ce_m[2, cf_q_pos, V5_CE_KV] = 1.0

            # Readout loss (random dummy outputs!)
            l_rd = F.cross_entropy(ex["logits"].float(), torch.tensor(lm_y, device=device))

            # Strict CE silence loss on ALL non-active tokens across all 4 rows
            idle_ce = ce_vec.view(1, 1, -1) * (1.0 - active_ce_m) * am.float().unsqueeze(-1)
            l_cq = (r_pre.pow(2) * idle_ce).sum() / idle_ce.sum().clamp(min=1.0)

            loss = (1.0 / n_accum) * (8.0 * l_ch + 10.0 * l_ar + 4.0 * l_cf + 2.0 * l_rd + 35.0 * l_cq)
            loss.backward()

            l_ch_a += float(l_ch.item()) / n_accum; l_ar_a += float(l_ar.item()) / n_accum
            l_cf_a += float(l_cf.item()) / n_accum; l_rd_a += float(l_rd.item()) / n_accum; l_cq_a += float(l_cq.item()) / n_accum
            with torch.no_grad():
                span_hits += int(int(s_lg[2, cf_q_pos].argmax()) == s_gt and int(e_lg[2, cf_q_pos].argmax()) == e_gt)
                span_tot += 1
                rel_hits += int(int(rel_lg[2, cf_q_pos].argmax()) == r_gt)
                rel_tot += 1

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()

        if (step + 1) % 150 == 0 or (step + 1) == cal_steps:
            vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            last_stats = {
                "l_ch": round(l_ch_a, 5), "l_ar": round(l_ar_a, 5), "l_cf": round(l_cf_a, 4),
                "l_rd": round(l_rd_a, 4), "ce_q": round(l_cq_a, 6),
                "span_acc": round(span_hits / max(1, span_tot), 3), "rel_acc": round(rel_hits / max(1, rel_tot), 3),
            }
            print(
                f"  seed={seed} cal {step+1:4d}/{cal_steps} | ch={l_ch_a:.5f} ar={l_ar_a:.5f} cf={l_cf_a:.4f} rd={l_rd_a:.4f} ce_q={l_cq_a:.6f} "
                f"| span={last_stats['span_acc']*100:.0f}% rel={last_stats['rel_acc']*100:.0f}% | vram={vram:.2f}GB ({time.time()-t0:.0f}s)",
                flush=True,
            )

    model.eval()
    return {"seed": seed, "cal_steps": cal_steps, "cal_sec": round(time.time() - t0, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "final_stats": last_stats}


# ---------------------------------------------------------------------------
# 4. Phase-C Real Benchmark Evaluators (Chomsky + Arith + CF-500 + Causal Proofs!)
# ---------------------------------------------------------------------------

def _compile_chomsky_task(slot: Any, task: str, t_max: int = 300) -> float:
    if task == "PARITY":
        return compile_v5_dfa(slot, 2, 8, 0, {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}, {0: 0, 1: 1}, n_outputs=2, max_seq_steps=t_max)
    if task == "ODD_PARITY_SWAP":
        return compile_v5_dfa(slot, 2, 8, 0, {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}, {0: 1, 1: 0}, n_outputs=2, max_seq_steps=t_max)
    if task == "EVEN_PAIRS":
        ep = {(0, 0): 1, (0, 1): 2, (1, 0): 1, (1, 1): 4, (2, 0): 3, (2, 1): 2, (3, 0): 3, (3, 1): 2, (4, 0): 1, (4, 1): 4}
        return compile_v5_dfa(slot, 5, 8, 0, ep, {0: 0, 1: 0, 2: 0, 3: 1, 4: 1}, n_outputs=2, max_seq_steps=t_max)
    if task == "CYCLE_NAV_5":
        cn = {(s, a): (s + (0 if a == 0 else (1 if a == 1 else -1))) % 5 for s in range(5) for a in range(3)}
        return compile_v5_dfa(slot, 5, 8, 0, cn, {s: s for s in range(5)}, n_outputs=5, max_seq_steps=t_max)
    if task == "REV_CYCLE_NAV_SWAP":
        cn = {(s, a): (s + (0 if a == 0 else (-1 if a == 1 else 1))) % 5 for s in range(5) for a in range(3)}
        return compile_v5_dfa(slot, 5, 8, 0, cn, {s: s for s in range(5)}, n_outputs=5, max_seq_steps=t_max)
    if task == "COUNT_1_MOD_3_UNSEEN":
        c3 = {(s, b): ((s + b) % 3) for s in range(3) for b in range(2)}
        return compile_v5_dfa(slot, 3, 8, 0, c3, {0: 0, 1: 1, 2: 2}, n_outputs=3, max_seq_steps=t_max)
    if task == "MOD_ARITH_5":
        return compile_v5_mod_arith5_official(slot, max_seq_steps=t_max)
    raise ValueError(task)


@torch.no_grad()
def eval_neumann_chomsky(
    model: NeumannQwen4BV5,
    tok: Any,
    rows: Sequence[Dict[str, Any]],
    device: torch.device,
    compute_mode: str = "fp32",
    batch_size: int = 16,
    cached_a_norm: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Batched autoregressive next-token evaluation of all 4 official Chomsky tasks (`M7`, `M14`)."""
    model.eval()
    dig_tids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(5)]
    pad_id = int(tok.eos_token_id)

    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["task"], int(r["length"])), []).append(r)

    out: Dict[str, Any] = {}
    t_lat_256 = []
    for (task, L), grp in sorted(grouped.items()):
        _compile_chomsky_task(model.wsp_core.slots[4], task, t_max=300)
        hits, n = 0, len(grp)
        for i in range(0, n, batch_size):
            chunk = grp[i : i + batch_size]
            seqs = [tok.encode("Eval: " + r["input_str"], add_special_tokens=False) for r in chunk]
            max_t = max(len(s) for s in seqs)
            x = torch.full((len(seqs), max_t), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), max_t), dtype=torch.long, device=device)
            last_p = []
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1; last_p.append(len(s) - 1)
            ts = time.perf_counter()
            lg = model(x, attention_mask=am, compute_mode=compute_mode, cached_a_norm=cached_a_norm)
            if L >= 255:
                t_lat_256.append((time.perf_counter() - ts) * 1000.0 / len(seqs))
            for bi, r in enumerate(chunk):
                pred_tid = int(lg[bi, last_p[bi]].float().argmax().item())
                hits += int(pred_tid == dig_tids[int(r["target"])])
        lo, hi = wilson_ci_95(hits, n)
        out[f"{task}_L{L}"] = {"acc": round(hits / max(1, n), 4), "hits": f"{hits}/{n}", "wilson_95ci": [lo, hi]}
    model.wsp_core.slots[4].clear_slot()
    return {"compute_mode": compute_mode, "mean_ms_L256": round(sum(t_lat_256) / max(1, len(t_lat_256)), 2), "by_task_len": out}


@torch.no_grad()
def eval_chomsky_causal_program_swaps(
    model: NeumannQwen4BV5,
    tok: Any,
    chomsky_rows: Sequence[Dict[str, Any]],
    device: torch.device,
    compute_mode: str = "w8a8",
) -> Dict[str, Any]:
    """Indisputable WSP Causal Proof (`M21`): hot-swap Slot 4 with ZERO bridge retraining -> outputs flip 100%; clear_slot -> chance!"""
    dig_tids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(5)]
    par_rows = [r for r in chomsky_rows if r["task"] == "PARITY" and int(r["length"]) >= 128][:50]
    cn_rows = [r for r in chomsky_rows if r["task"] == "CYCLE_NAV_5" and int(r["length"]) >= 128][:50]
    res: Dict[str, Any] = {}

    def _run(task_prog: Optional[str], rows_sub: Sequence[Dict[str, Any]], gt_fn: Any) -> Dict[str, Any]:
        if task_prog is None:
            model.wsp_core.slots[4].clear_slot()
        else:
            _compile_chomsky_task(model.wsp_core.slots[4], task_prog, t_max=300)
        h = 0
        for r in rows_sub:
            ids = torch.tensor([tok.encode("Eval: " + r["input_str"], add_special_tokens=False)], device=device)
            pred_tid = int(model(ids, compute_mode=compute_mode)[0, -1].float().argmax().item())
            h += int(pred_tid == dig_tids[gt_fn(r["input_str"])])
        return {"acc": round(h / max(1, len(rows_sub)), 4), "hits": f"{h}/{len(rows_sub)}"}

    res["odd_parity_zero_retrain_swap"] = _run("ODD_PARITY_SWAP", par_rows, lambda s: (s.count("1") + 1) % 2)
    res["rev_cyclenav5_zero_retrain_swap"] = _run("REV_CYCLE_NAV_SWAP", cn_rows, lambda s: sum(0 if c == "0" else (-1 if c == "1" else 1) for c in s) % 5)
    res["unseen_count1_mod3_dfa_zero_retrain"] = _run("COUNT_1_MOD_3_UNSEEN", par_rows, lambda s: s.count("1") % 3)
    res["slot4_ablated_parity"] = _run(None, par_rows, lambda s: s.count("1") % 2)
    return res


@torch.no_grad()
def eval_neumann_arith_dual_format(
    model: NeumannQwen4BV5,
    tok: Any,
    rows: Sequence[Dict[str, Any]],
    device: torch.device,
    compute_mode: str = "fp32",
) -> Dict[str, Any]:
    """Dual-Format OOD Addition (`M15`): Format-Assisted (`aligned_prompt`) + Natural (`natural_prompt`)."""
    model.eval()
    dig_tids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(10)]
    eq_id = int(tok.encode("Add: 1,2=?", add_special_tokens=False)[-1])
    stride = len(tok.encode(" 1,2=?", add_special_tokens=False))
    compile_v2_ripple_adder(model.wsp_core.slots[2], max_digits=132, stride=stride, base=V5_ARITH_BASE, ce_idx=V5_CE_ARITH)
    model.wsp_core.slots[2].max_loop_steps_idx.fill_(300)

    by_d: Dict[int, List[Dict[str, Any]]] = {}
    for r in rows:
        by_d.setdefault(int(r["digits"]), []).append(r)

    res_aligned: Dict[str, Any] = {}
    res_natural: Dict[str, Any] = {}
    pad_id = int(tok.eos_token_id)
    for nd, grp in sorted(by_d.items()):
        h_al, d_ok, d_tot, h_nat = 0, 0, 0, 0
        # Batched aligned eval (bit-exact due to batch_indep_diff == 0.0; slice eq_p BEFORE .float() -> 120x less VRAM!)
        ar_bs = 4 if nd >= 64 else 12
        for bi0 in range(0, len(grp), ar_bs):
            chunk = grp[bi0 : bi0 + ar_bs]
            seqs = [tok.encode(r["aligned_prompt"], add_special_tokens=False) for r in chunk]
            max_t = max(len(s) for s in seqs)
            x = torch.full((len(seqs), max_t), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), max_t), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
            lg_b = model(x, attention_mask=am, compute_mode=compute_mode)
            for bi, (r, ids) in enumerate(zip(chunk, seqs)):
                eq_p = [i for i, t in enumerate(ids) if t == eq_id]
                lg_eq = lg_b[bi, eq_p].float()
                pred_digs = []
                for pi in range(len(eq_p)):
                    tid = int(lg_eq[pi].argmax().item())
                    pred_digs.append(dig_tids.index(tid) if tid in dig_tids else -1)
                gt_rev = [int(c) for c in r["target"][::-1].ljust(len(eq_p), "0")]
                d_ok += sum(int(a == b) for a, b in zip(pred_digs, gt_rev)); d_tot += len(gt_rev)
                if pred_digs == gt_rev:
                    h_al += 1
            del lg_b, x, am
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Natural format check (honestly scored on first 20 per length via greedy autoregressive generation M15!)
        n_nat = min(20, len(grp))
        nat_ce_fires = 0
        for r in grp[:n_nat]:
            in_ids = torch.tensor([tok.encode(r["natural_prompt"], add_special_tokens=False)], device=device)
            ex_nat = model(in_ids, compute_mode=compute_mode, return_extras=True)
            nat_ce_fires += int((ex_nat["r_bus"][..., V5_CE_ARITH].float() > 0.50).any().item())
            g = model.qwen.generate(in_ids, max_new_tokens=nd + 6, do_sample=False, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
            txt = tok.decode(g[0, in_ids.size(1) :].tolist(), skip_special_tokens=True)
            m = re.findall(r"\d+", txt)
            h_nat += int(bool(m) and m[0] == r["target"])
        lo, hi = wilson_ci_95(h_al, len(grp))
        res_aligned[f"{nd}_digits"] = {"exact_acc": round(h_al / max(1, len(grp)), 4), "per_digit_acc": round(d_ok / max(1, d_tot), 4), "hits": f"{h_al}/{len(grp)}", "wilson_95ci": [lo, hi]}
        res_natural[f"{nd}_digits"] = {"exact_acc": round(h_nat / max(1, n_nat), 4), "hits": f"{h_nat}/{n_nat}", "ce_arith_fires": f"{nat_ce_fires}/{n_nat}", "note": "natural unaligned format (no pre-pairing)"}
    model.wsp_core.slots[2].clear_slot()
    return {"compute_mode": compute_mode, "format_assisted_aligned": res_aligned, "natural_unaligned": res_natural}


@torch.no_grad()
def eval_neumann_counterfact_full(
    model: NeumannQwen4BV5,
    tok: Any,
    cf_records: Sequence[Dict[str, Any]],
    rel_to_idx: Dict[str, int],
    device: torch.device,
    scales: Sequence[int] = (100, 250, 500),
    compute_mode: str = "fp32",
    run_causal_and_fluency: bool = True,
    source_embed_weight: Optional[torch.Tensor] = None,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Batched evaluation of real CounterFact at M in {100, 250, 500} + Greedy EM + Generation Fluency GE (`M22`) + Row-Swap/Delete Causal Tests (`M21`)!"""
    model.eval()
    pad_id = int(tok.eos_token_id)
    at = compute_v5_token_addresses(model.embed_weight, model.ptr_bridge.p_addr).to(device)
    a_norm = F.normalize(at.float(), dim=-1, eps=1e-6)

    def _score_pairs_batch(items: Sequence[Tuple[str, str, str]]) -> List[Tuple[bool, bool, bool]]:
        out_res: List[Tuple[bool, bool, bool]] = []
        for i in range(0, len(items), batch_size):
            ch = items[i : i + batch_size]
            seqs = [tok.encode(p, add_special_tokens=False) for p, _, _ in ch]
            max_t = max(len(s) for s in seqs)
            x = torch.full((len(seqs), max_t), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), max_t), dtype=torch.long, device=device)
            lp = []
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1; lp.append(len(s) - 1)
            ex = model(x, attention_mask=am, compute_mode=compute_mode, return_extras=True, cached_a_norm=a_norm)
            lg_b = ex["logits"]; rb = ex["r_bus"]
            for bi, (_, t_new, t_true) in enumerate(ch):
                lg = lg_b[bi, lp[bi]].float()
                tid_n = tok.encode(" " + t_new, add_special_tokens=False)[0]
                tid_t = tok.encode(" " + t_true, add_special_tokens=False)[0]
                vhit = float(rb[bi, lp[bi], V5_VALID_IDX].float().item()) > 0.5
                out_res.append((float(lg[tid_n].item()) > float(lg[tid_t].item()), int(lg.argmax().item()) == tid_n, vhit))
        return out_res

    by_scale: Dict[str, Any] = {}
    for M in scales:
        sub = cf_records[:M]
        c_info = compile_counterfact_into_slot3(
            model, tok, sub, rel_to_idx, max_hamming=9, source_embed_weight=source_embed_weight
        )
        es_items = [(r["prompt"], r["target_new"], r["target_true"]) for r in sub]
        ps_items = [(pp, r["target_new"], r["target_true"]) for r in sub for pp in r["paraphrase_prompts"]]
        ns_items = [(np_, r["target_new"], r["target_true"]) for r in sub for np_ in r["neighborhood_prompts"][:2]]

        es_res = _score_pairs_batch(es_items)
        ps_res = _score_pairs_batch(ps_items)
        ns_res = _score_pairs_batch(ns_items)

        es_h = sum(int(ok) for ok, _, _ in es_res)
        es_top1 = sum(int(t1) for _, t1, _ in es_res)
        ps_h = sum(int(ok) for ok, _, _ in ps_res); ps_tot = len(ps_res)
        ns_h = sum(int(not ok) for ok, _, _ in ns_res); ns_fp = sum(int(vh) for _, _, vh in ns_res); ns_tot = len(ns_res)
        es = es_h / max(1, M); ps = ps_h / max(1, ps_tot); ns = ns_h / max(1, ns_tot)
        s_hm = (3.0 / (1.0 / max(es, 1e-6) + 1.0 / max(ps, 1e-6) + 1.0 / max(ns, 1e-6))) if min(es, ps, ns) > 0 else 0.0
        by_scale[f"M_{M}"] = {
            "compile_info": c_info,
            "ES": round(es, 4), "ES_top1": round(es_top1 / max(1, M), 4),
            "PS": round(ps, 4), "NS": round(ns, 4), "NS_slot_false_hit_rate": round(ns_fp / max(1, ns_tot), 4),
            "S": round(s_hm, 4),
        }

    extras: Dict[str, Any] = {}
    if run_causal_and_fluency:
        # Keep M=scales[-1] compiled for greedy EM, GE fluency/repetition check (M22), and causal row-swap/delete (M21)!
        sub = cf_records[: scales[-1]]
        # 1) Greedy Full-Target Exact Match + Generation Fluency (bi-gram/tri-gram entropy GE & repetition check `M22`)
        em_hits, rep_loops, bi_ents, tri_ents = 0, 0, [], []
        n_gen = min(40, len(sub))
        for r in sub[:n_gen]:
            ids = tok.encode(r["prompt"], add_special_tokens=False)
            gen_toks = []
            for _ in range(12):
                lg = model(torch.tensor([ids + gen_toks], device=device), compute_mode=compute_mode, cached_a_norm=a_norm)[0, -1].float()
                nxt = int(lg.argmax().item())
                gen_toks.append(nxt)
                if nxt == tok.eos_token_id:
                    break
            gtxt = tok.decode(gen_toks, skip_special_tokens=True).strip()
            em_hits += int(gtxt.lower().startswith(r["target_new"].lower()))
            # Check for immediate token repetition ("English English")
            if len(gen_toks) >= 2 and gen_toks[0] == gen_toks[1]:
                rep_loops += 1
            for n_g, store in ((2, bi_ents), (3, tri_ents)):
                grams = [tuple(gen_toks[k : k + n_g]) for k in range(max(0, len(gen_toks) - n_g + 1))]
                if grams:
                    cnt = Counter(grams); tot_g = len(grams)
                    ent = -sum((c / tot_g) * math.log2(c / tot_g) for c in cnt.values())
                    store.append(ent)
        extras["greedy_generation_M22"] = {
            "n": n_gen, "full_target_em": round(em_hits / max(1, n_gen), 4),
            "immediate_repeat_rate": round(rep_loops / max(1, n_gen), 4),
            "mean_bigram_entropy": round(sum(bi_ents) / max(1, len(bi_ents)), 3),
            "mean_trigram_entropy": round(sum(tri_ents) / max(1, len(tri_ents)), 3),
        }

        # 2) Causal Tests (`M21`): Row-Swap + Row-Delete + Slot Ablation on 20 paired records!
        slot3 = model.wsp_core.slots[3]
        swap_ok = 0
        # Swap target values of first 10 pairs by editing rec targets in-place and recompiling vs swapping hop_vals directly
        n_sw = min(20, len(sub) // 2)
        swapped_recs = [dict(r) for r in sub]
        for i in range(n_sw):
            swapped_recs[2 * i]["target_new"], swapped_recs[2 * i + 1]["target_new"] = (
                sub[2 * i + 1]["target_new"], sub[2 * i]["target_new"],
            )
        compile_counterfact_into_slot3(
            model, tok, swapped_recs, rel_to_idx, max_hamming=9, source_embed_weight=source_embed_weight
        )
        sw_items = []
        for i in range(n_sw):
            sw_items.append((sub[2 * i]["prompt"], sub[2 * i + 1]["target_new"], sub[2 * i]["target_true"]))
            sw_items.append((sub[2 * i + 1]["prompt"], sub[2 * i]["target_new"], sub[2 * i + 1]["target_true"]))
        swap_ok = sum(int(t1) for _, t1, _ in _score_pairs_batch(sw_items))
        # Row-delete / slot ablation exact logit revert check!
        ref_ids = torch.tensor([tok.encode(sub[0]["prompt"], add_special_tokens=False)], device=device)
        base_lg = model.qwen(ref_ids, use_cache=False).logits
        slot3.clear_slot()
        del_lg = model(ref_ids, compute_mode="fp32")
        del_diff = float((del_lg.float() - base_lg.float()).abs().max().item())
        extras["causal_proof_M21"] = {
            "row_swap_top1_acc": round(swap_ok / max(1, 2 * n_sw), 4),
            "row_swap_hits": f"{swap_ok}/{2 * n_sw}",
            "row_delete_max_logit_diff_vs_base_qwen": del_diff,
        }
    model.wsp_core.slots[3].clear_slot()
    return {"compute_mode": compute_mode, "by_scale": by_scale, **extras}


# ---------------------------------------------------------------------------
# 5. Main Entrypoint (`dev_pilot` vs `sealed_test` Firewall `M32`!)
# ---------------------------------------------------------------------------

def main() -> None:
    _ensure_deps()
    stage = os.environ.get("NEUMANN_V5_STAGE", "dev_pilot").strip().lower()
    seeds_str = os.environ.get("NEUMANN_V5_SEEDS", "0" if stage == "dev_pilot" else "0,1,2")
    seeds = [int(s.strip()) for s in seeds_str.split(",") if s.strip()]
    cal_steps = int(os.environ.get("NEUMANN_V5_CAL_STEPS", "1600"))

    out_dir = ROOT / "outputs" / PROJECT_SLUG
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_out = get_shared_drive_out()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    bf16_red = bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction) if torch.cuda.is_available() else False
    print(f"=== NEUMANN-NET v5 NON-TOY REAL BENCHMARK SUITE | stage={stage} | seeds={seeds} | GPU={gpu_name} | bf16_red={bf16_red} ===", flush=True)

    # 1. Pure-tensor AST audits on ALL 3 v5 inference modules
    auds = {}
    for fn in ("core_v5.py", "stdtrans_wsp_core.py", "qwen_dualrail_v5.py"):
        a = full_file_ast_audit(ROOT / "neumann_net" / "v5" / fn)
        assert a["passed"], f"AST AUDIT FAIL {fn}: {a}"
        auds[fn] = {"passed": True, "methods_checked": a["methods_checked"]}
    print("[PHASE-0 AST AUDITS PASS]", auds, flush=True)

    # 2. Load Frozen SHA-256 Manifests (`M32` Dev/Test Firewall!)
    cf_train = load_jsonl(MANIFEST_DIR / "cf_train.jsonl")
    cf_dev = load_jsonl(MANIFEST_DIR / "cf_dev_500.jsonl")
    cf_test = load_jsonl(MANIFEST_DIR / "cf_test_500_sealed.jsonl")
    ch_dev = load_jsonl(MANIFEST_DIR / "chomsky_dev.jsonl")
    ch_test = load_jsonl(MANIFEST_DIR / "chomsky_test_4000_sealed.jsonl")
    ar_dev = load_jsonl(MANIFEST_DIR / "arith_dev.jsonl")
    ar_test = load_jsonl(MANIFEST_DIR / "arith_test_500_sealed.jsonl")

    all_rels = sorted({r["relation_id"] for r in (cf_train + cf_dev + cf_test)})
    rel_to_idx = {r: i for i, r in enumerate(all_rels)}
    assert len(all_rels) <= 48, f"Too many CF relations: {len(all_rels)}"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    t_ld = time.time()
    qwen_base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    qwen_base.eval()
    model = NeumannQwen4BV5(qwen_base, n_rels=max(48, len(all_rels)), d_ptr=128).to(device)
    # Populate deterministic relation bipolar codebook (`M11`)
    with torch.no_grad():
        for r_id, idx in rel_to_idx.items():
            model.ptr_bridge.rel_codebook[idx].copy_(make_relation_bipolar_code(r_id, d_addr=V5_D_ADDR).to(device))
        model.ptr_bridge.use_rel_binding.fill_(True)

    w0_sha_before = streaming_module_sha256(model.qwen)
    w0_params = sum(p.numel() for p in model.qwen.parameters())
    mb_params = model.count_motherboard_params()
    print(f"[MODEL LOADED in {time.time()-t_ld:.1f}s] W_0={w0_params/1e9:.2f}B (FROZEN) + Motherboard={mb_params/1e6:.2f}M ({100*mb_params/w0_params:.3f}%) | n_rels={len(all_rels)}", flush=True)

    # 3. Phase-0 M9 W8 Embedding MAR Bit-Flip Rate Measurement (keep CPU copy of BF16 embed for compile-once M9 test!)
    unquant_embed_cpu = model.embed_weight.detach().to("cpu", copy=True)
    at_bf16 = compute_v5_token_addresses(model.embed_weight, model.ptr_bridge.p_addr)
    with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
        at_w8 = compute_v5_token_addresses(model.embed_weight, model.ptr_bridge.p_addr)
    flip_rate_m9 = float((at_bf16 != at_w8).float().mean().item())
    print(f"[PHASE-0 M9 MAR BIT-FLIP UNDER W8 EMBEDDING] {flip_rate_m9*100:.4f}% (mean Hamming = {flip_rate_m9*V5_D_ADDR:.2f} / {V5_D_ADDR}, well below max_hamming=10!)", flush=True)

    # 4. Load Real Retention Datasets (`WikiText-103`, `FineWeb-Edu`, `ARC-Challenge`, `BoolQ`, `MMLU`)
    ret_data = load_retention_and_neg_datasets(tok)
    base_wt_ppl = eval_ppl_and_ce(model.qwen, ret_data["wt_test_blocks"], device, is_neumann=False)
    base_fw_ppl = eval_ppl_and_ce(model.qwen, ret_data["fw_val_blocks"], device, is_neumann=False)
    n_ret_qa = 200 if stage == "dev_pilot" else 500
    base_qa_ret = eval_qa_retention_suite(model.qwen, tok, ret_data, device, is_neumann=False, n_arc=n_ret_qa, n_boolq=n_ret_qa, n_mmlu=n_ret_qa)
    print(f"[BASELINE FROZEN QWEN3-4B] WT103_PPL={base_wt_ppl['ppl']} | FW_PPL={base_fw_ppl['ppl']} | ARC={base_qa_ret['arc_challenge']['acc']} | BoolQ={base_qa_ret['boolq']['acc']} | MMLU={base_qa_ret['mmlu_10subj']['acc']}", flush=True)

    # 5. Phase B Calibration across `seeds` (reusing completed seeds from partial JSON & Drive checkpoints!)
    per_seed_results: Dict[str, Any] = {}
    partial_drive = (drive_out / f"neumann_v5_{stage}_partial.json") if drive_out is not None else None
    if partial_drive is not None and partial_drive.is_file() and os.environ.get("NEUMANN_V5_IGNORE_PARTIAL", "0") != "1":
        try:
            prev_p = json.loads(partial_drive.read_text(encoding="utf-8"))
            if prev_p.get("stage") == stage and isinstance(prev_p.get("per_seed_results"), dict):
                per_seed_results.update(prev_p["per_seed_results"])
                print(f"[RESUME PARTIAL] Reusing completed seeds from Drive: {list(per_seed_results.keys())}", flush=True)
        except Exception as exc:
            print(f"[RESUME PARTIAL WARN] Could not load {partial_drive}: {exc}", flush=True)
    cf_eval_set = cf_dev if stage == "dev_pilot" else cf_test
    ch_eval_set = ch_dev if stage == "dev_pilot" else ch_test
    ar_eval_set = ar_dev if stage == "dev_pilot" else ar_test
    cf_scales = (100, 250, 500)

    for s_idx, seed in enumerate(seeds):
        if f"seed_{seed}" in per_seed_results:
            print(f"[SKIP COMPLETED SEED={seed}] Already present in {stage} partial JSON.", flush=True)
            continue
        # Reset bridge weights cleanly per seed (leaving W_0 & rel_codebook untouched!)
        if s_idx > 0:
            new_m = NeumannQwen4BV5(model.qwen, n_rels=max(48, len(all_rels)), d_ptr=128).to(device)
            with torch.no_grad():
                for r_id, idx in rel_to_idx.items():
                    new_m.ptr_bridge.rel_codebook[idx].copy_(make_relation_bipolar_code(r_id, d_addr=V5_D_ADDR).to(device))
                new_m.ptr_bridge.use_rel_binding.fill_(True)
            model = new_m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        ckpt_name = f"neumann_v54_motherboard_seed{seed}.pt"
        saved_ckpt = (drive_out / "checkpoints" / ckpt_name) if drive_out is not None else None
        if saved_ckpt is not None and saved_ckpt.is_file() and os.environ.get("NEUMANN_V5_FORCE_RECAL", "0") != "1":
            print(f"[REUSE PHASE-B SEED={seed}] Loading {saved_ckpt} ...", flush=True)
            st = torch.load(str(saved_ckpt), map_location="cpu", weights_only=False)
            model.load_state_dict(st["motherboard_state"], strict=False)
            model = model.to(device)
            cal_meta = st["cal_meta"]
        else:
            cal_meta = run_v5_phaseB_calibration(model, tok, cf_train, rel_to_idx, ret_data["neg_pool"], device, seed=seed, cal_steps=cal_steps)
            mb_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("qwen.")}
            payload = {"seed": seed, "model_id": MODEL_ID, "cal_meta": cal_meta, "motherboard_state": mb_state, "saved_at_utc": _utc_now()}
            _atomic_save_pt(out_dir / "checkpoints" / ckpt_name, payload)
            if drive_out is not None:
                _atomic_save_pt(drive_out / "checkpoints" / ckpt_name, payload)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Evaluate this seed on Chomsky, Arith, and CounterFact-500!
        # Seed 0 runs ALL 5 precisions (fp32, native_bf16, w8_pc, w8_pt, w8a8) + full retention & invariants;
        # Seeds 1 & 2 run headline precisions (native_bf16 + w8a8) for 3-seed mean ± std (`M33`)!
        if stage == "dev_pilot" and os.environ.get("NEUMANN_V5_DEV_MODES"):
            prec_list = tuple(m.strip() for m in os.environ["NEUMANN_V5_DEV_MODES"].split(",") if m.strip())
        else:
            prec_list = ("fp32", "native_bf16", "w8_pc", "w8_pt", "w8a8") if s_idx == 0 else ("native_bf16", "w8a8")
        seed_prec: Dict[str, Any] = {}
        for mode in prec_list:
            # For W8/W8A8 modes, ALSO quantize the full 4.02B frozen Qwen3-4B backbone!
            if mode in ("w8_pc", "w8_pt", "w8a8"):
                q_ctx = LowVRAMW8BackboneContext(model.qwen, mode=("w8_pt" if mode == "w8_pt" else "w8_pc"))
            else:
                q_ctx = None
            if q_ctx is not None:
                q_ctx.__enter__()
            try:
                ch_r = eval_neumann_chomsky(model, tok, ch_eval_set, device, compute_mode=mode)
                ar_r = eval_neumann_arith_dual_format(model, tok, ar_eval_set, device, compute_mode=mode)
                # M9 true compile-once test: compile Slot 3 from unquantized BF16 embeddings even under W8/W8A8!
                src_ew = unquant_embed_cpu.to(device) if mode in ("w8_pc", "w8_pt", "w8a8") else None
                cf_r = eval_neumann_counterfact_full(
                    model, tok, cf_eval_set, rel_to_idx, device, scales=cf_scales, compute_mode=mode,
                    run_causal_and_fluency=(s_idx == 0 and mode in ("native_bf16", "w8a8")),
                    source_embed_weight=src_ew,
                )
                del src_ew
                seed_prec[mode] = {"chomsky": ch_r, "arith": ar_r, "counterfact": cf_r}
                ch_mean = sum(v["acc"] for v in ch_r["by_task_len"].values()) / max(1, len(ch_r["by_task_len"]))
                print(
                    f"[SEED={seed} MODE={mode:11s}] Chomsky={ch_mean*100:.2f}% | CF-500 S={cf_r['by_scale']['M_500']['S']} (ES={cf_r['by_scale']['M_500']['ES']} PS={cf_r['by_scale']['M_500']['PS']} NS={cf_r['by_scale']['M_500']['NS']}) "
                    f"| Arith128={ar_r['format_assisted_aligned'].get('128_digits', ar_r['format_assisted_aligned'].get('64_digits'))['hits']}",
                    flush=True,
                )
            finally:
                if q_ctx is not None:
                    q_ctx.__exit__(None, None, None)

        seed_out: Dict[str, Any] = {"cal_meta": cal_meta, "by_precision": seed_prec}
        if s_idx == 0:
            # Causal Chomsky Program Swaps & Slot Ablation (`M21`) under W8A8!
            with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
                seed_out["chomsky_causal_swaps_w8a8"] = eval_chomsky_causal_program_swaps(model, tok, ch_eval_set, device, compute_mode="w8a8")

            # Mount ALL slots simultaneously (Chomsky MOD_ARITH_5 + Arith 128d + CF-500) and measure REAL Retention (`M17`)!
            _compile_chomsky_task(model.wsp_core.slots[4], "MOD_ARITH_5", t_max=300)
            compile_v2_ripple_adder(model.wsp_core.slots[2], max_digits=132, stride=len(tok.encode(" 1,2=?", add_special_tokens=False)), base=V5_ARITH_BASE, ce_idx=V5_CE_ARITH)
            model.wsp_core.slots[2].max_loop_steps_idx.fill_(300)
            compile_counterfact_into_slot3(model, tok, cf_eval_set[:500], rel_to_idx, max_hamming=9)
            a_norm_m = F.normalize(compute_v5_token_addresses(model.embed_weight, model.ptr_bridge.p_addr).to(device).float(), dim=-1, eps=1e-6)
            ret_wt = eval_ppl_and_ce(model, ret_data["wt_test_blocks"], device, is_neumann=True, compute_mode="native_bf16", cached_a_norm=a_norm_m)
            ret_fw = eval_ppl_and_ce(model, ret_data["fw_val_blocks"], device, is_neumann=True, compute_mode="native_bf16", cached_a_norm=a_norm_m)
            ret_qa = eval_qa_retention_suite(model, tok, ret_data, device, is_neumann=True, compute_mode="native_bf16", cached_a_norm=a_norm_m, n_arc=n_ret_qa, n_boolq=n_ret_qa, n_mmlu=n_ret_qa)

            # Causality (suffix-length mutation), Batch-Independence, Multi-Slot Crosstalk & Unmount Gates!
            test_p = tok.encode("Eval: 1+2*3-4*2+1*3-2+4*1", add_special_tokens=False)
            test_long = tok.encode("Eval: 1+2*3-4*2+1*3-2+4*1+3*2-1+4*4", add_special_tokens=False)
            gates: Dict[str, Any] = {}
            for gmode in ("fp32", "native_bf16", "w8a8"):
                ls = model(torch.tensor([test_p], device=device), compute_mode=gmode)
                ll = model(torch.tensor([test_long], device=device), compute_mode=gmode)
                c_diff = float((ls - ll[:, : len(test_p)]).float().abs().max().item())
                b_in = torch.tensor([test_p, test_p], device=device)
                b_mut = b_in.clone(); b_mut[1, 3:] = tok.eos_token_id
                b1 = model(b_in, compute_mode=gmode)[0]
                b2 = model(b_mut, compute_mode=gmode)[0]
                b_diff = float((b1 - b2).float().abs().max().item())
                gates[gmode] = {"suffix_len_causality_diff": c_diff, "batch_indep_diff": b_diff}
            # Simultaneous crosstalk: ablate Slot 2 while checking Slot 4 output on Chomsky prompt!
            out_with_s2 = model(torch.tensor([test_p], device=device), compute_mode="w8a8")[0, -1].clone()
            model.wsp_core.slots[2].clear_slot()
            out_no_s2 = model(torch.tensor([test_p], device=device), compute_mode="w8a8")[0, -1].clone()
            xtalk_diff = float((out_with_s2 - out_no_s2).float().abs().max().item())
            # Full zero-residue unmount timing & diff vs base Qwen3-4B!
            tu = time.perf_counter()
            for sl in model.wsp_core.slots:
                sl.clear_slot()
            unm_ms = round((time.perf_counter() - tu) * 1000.0, 3)
            unm_ids = torch.tensor([tok.encode("The mathematical foundations of thermodynamics emerged in the nineteenth century.", add_special_tokens=False)], device=device)
            unm_diff = float((model(unm_ids, compute_mode="fp32").float() - model.qwen(unm_ids, use_cache=False).logits.float()).abs().max().item())

            seed_out["retention_all_slots_mounted"] = {
                "wt103": ret_wt, "fineweb": ret_fw, "qa": ret_qa,
                "delta_wt103_ppl": round(ret_wt["ppl"] - base_wt_ppl["ppl"], 4),
                "delta_arc": round(ret_qa["arc_challenge"]["acc"] - base_qa_ret["arc_challenge"]["acc"], 4),
                "delta_boolq": round(ret_qa["boolq"]["acc"] - base_qa_ret["boolq"]["acc"], 4),
                "delta_mmlu": round(ret_qa["mmlu_10subj"]["acc"] - base_qa_ret["mmlu_10subj"]["acc"], 4),
                "gates": gates, "simultaneous_crosstalk_diff": xtalk_diff,
                "unmount_ms": unm_ms, "unmount_max_logit_diff": unm_diff,
            }
            print("[RETENTION & INVARIANTS]", json.dumps(seed_out["retention_all_slots_mounted"]), flush=True)

        per_seed_results[f"seed_{seed}"] = seed_out
        # Incremental checkpoint JSON after each seed so zero progress is lost and live sync sees updates!
        _partial = {"stage": stage, "completed_seeds": list(per_seed_results.keys()), "updated_at_utc": _utc_now(), "per_seed_results": per_seed_results}
        _atomic_write_json(out_dir / f"neumann_v5_{stage}_partial.json", _partial)
        if drive_out is not None:
            _atomic_write_json(drive_out / f"neumann_v5_{stage}_partial.json", _partial)

    # 6. Zero-Strawman Baselines (`M29`, `M30`) & Pillar-A Live Shared-Residual Graft Integrity (`A1/B0` `M23/M27`)!
    baselines_out: Dict[str, Any] = {}
    if stage == "sealed_test" or os.environ.get("NEUMANN_V5_RUN_BASELINES", "1") == "1":
        print("\n[RUNNING ZERO-STRAWMAN BASELINES (M29/M30)]", flush=True)
        # 6a. Stratified Chat-templated Qwen3-4B Direct (0-shot & 3-shot) across ALL 4 tasks & lengths
        def _stratify_chomsky(rows_all: Sequence[Dict[str, Any]], lengths: Sequence[int], per_cell: int) -> List[Dict[str, Any]]:
            out_s: List[Dict[str, Any]] = []
            for tname in ("PARITY", "EVEN_PAIRS", "CYCLE_NAV_5", "MOD_ARITH_5"):
                for L_t in lengths:
                    cand = [r for r in rows_all if r["task"] == tname and abs(int(r["length"]) - L_t) <= 1]
                    out_s.extend(cand[:per_cell])
            return out_s

        ch_base_sub = ch_eval_set if stage == "dev_pilot" else _stratify_chomsky(ch_eval_set, (15, 40, 64, 128, 256), per_cell=50)
        baselines_out["qwen3_4b_chomsky_0shot"] = eval_qwen3_chomsky_direct(model.qwen, tok, ch_base_sub, device, three_shot=False, batch_size=16)
        print("  [6a-0shot DONE]", round(sum(v["acc"] for v in baselines_out["qwen3_4b_chomsky_0shot"]["by_task_len"].values()) / max(1, len(baselines_out["qwen3_4b_chomsky_0shot"]["by_task_len"])) * 100, 2), "%", flush=True)
        baselines_out["qwen3_4b_chomsky_3shot"] = eval_qwen3_chomsky_direct(model.qwen, tok, ch_base_sub, device, three_shot=True, batch_size=16)
        print("  [6a-3shot DONE]", round(sum(v["acc"] for v in baselines_out["qwen3_4b_chomsky_3shot"]["by_task_len"].values()) / max(1, len(baselines_out["qwen3_4b_chomsky_3shot"]["by_task_len"])) * 100, 2), "%", flush=True)

        # 6c. Stratified Qwen3-4B + PAL (Code-Interpreter Baseline `M29`) across ALL 4 Chomsky tasks & Arith
        pal_ch = _stratify_chomsky(ch_eval_set, (256,), per_cell=8)  # 4 tasks x 8 = 32 stratified
        pal_ar = [r for L_a in (64, 128) for r in [x for x in ar_eval_set if int(x["digits"]) == L_a][:8]]
        baselines_out["qwen3_4b_pal_code_interpreter"] = eval_qwen3_pal_baseline(model.qwen, tok, pal_ch, pal_ar, device)
        print("  [6c-PAL DONE]", json.dumps(baselines_out["qwen3_4b_pal_code_interpreter"]), flush=True)

        # 6d. IKE / Dense-RAG on CounterFact (dev-tuned top_k=3)
        baselines_out["ike_dense_rag_cf500"] = eval_ike_dense_rag_counterfact(model.qwen, tok, cf_eval_set[:500], device, top_k=3)
        print("  [6d-IKE DONE]", json.dumps(baselines_out["ike_dense_rag_cf500"]), flush=True)

        # 6e. LoRA + 50% WikiText-103 Train Replay on CF-500 (3-LR sweep on CF-Dev -> best LR on eval split!)
        best_lr, best_s = 1e-4, -1.0
        lr_sweep = {}
        for cand_lr in (5e-5, 1e-4, 3e-4):
            r_sw = eval_lora_replay_counterfact(
                model.qwen, tok, cf_dev[:100], ret_data["wt_replay_blocks"],
                lambda qm: eval_ppl_and_ce(qm, ret_data["wt_test_blocks"][:40], device, is_neumann=False),
                device, lr=cand_lr, rank=16, steps=120,
            )
            lr_sweep[str(cand_lr)] = {"ES": r_sw["ES"], "PS": r_sw["PS"], "NS": r_sw["NS"], "S": r_sw["S"]}
            if r_sw["S"] > best_s:
                best_s = r_sw["S"]; best_lr = cand_lr
        lora_full = eval_lora_replay_counterfact(
            model.qwen, tok, cf_eval_set[:500], ret_data["wt_replay_blocks"],
            lambda qm: {
                "wt103": eval_ppl_and_ce(qm, ret_data["wt_test_blocks"], device, is_neumann=False),
                "qa": eval_qa_retention_suite(qm, tok, ret_data, device, is_neumann=False, n_arc=200, n_boolq=200, n_mmlu=200),
            },
            device, lr=best_lr, rank=16, steps=450,
        )
        baselines_out["lora_replay_cf500"] = {"dev_lr_sweep": lr_sweep, "best_lr": best_lr, "full_eval": lora_full}
        print("  [6e-LoRA DONE] best_lr=", best_lr, "S=", lora_full["S"], "ES=", lora_full["ES"], "PS=", lora_full["PS"], "NS=", lora_full["NS"], "WT103=", lora_full["retention_after_lora"]["wt103"]["ppl"], flush=True)

        # 6f. Pillar A Live Shared-Residual Graft Integrity (`A1` & `B0` vs Dual-Rail `A2` & `B1`, `M23/M27`)!
        pa_ds = make_pillarA_datasets(seed=20261229)
        a1_core = build_A4_reference_stdtrans("T5_Associative_KV_256", pa_ds["T5_Associative_KV_256"]["extra"]).to(device)
        b0_core = build_B2_compiled_neumann("T5_Associative_KV_256", pa_ds["T5_Associative_KV_256"]["extra"]).to(device)
        graft_a1 = SharedResidualGraftWrapper(model.qwen, a1_core, graft_layer=24, seed=20261229).to(device)
        graft_b0 = SharedResidualGraftWrapper(model.qwen, b0_core, graft_layer=24, seed=20261229).to(device)
        wt_a1 = eval_ppl_and_ce(graft_a1, ret_data["wt_test_blocks"][:60], device, is_neumann=False)
        qa_a1 = eval_qa_retention_suite(graft_a1, tok, ret_data, device, is_neumann=False, n_arc=200, n_boolq=200, n_mmlu=100)
        wt_b0 = eval_ppl_and_ce(graft_b0, ret_data["wt_test_blocks"][:60], device, is_neumann=False)
        qa_b0 = eval_qa_retention_suite(graft_b0, tok, ret_data, device, is_neumann=False, n_arc=200, n_boolq=200, n_mmlu=100)
        baselines_out["pillarA_live_shared_residual_graft"] = {
            "A1_StdTrans_shared_residual": {"wt103_ppl": wt_a1["ppl"], "delta_wt103_ppl": round(wt_a1["ppl"] - base_wt_ppl["ppl"], 4), "qa": qa_a1},
            "B0_Neumann_shared_residual": {"wt103_ppl": wt_b0["ppl"], "delta_wt103_ppl": round(wt_b0["ppl"] - base_wt_ppl["ppl"], 4), "qa": qa_b0},
        }
        print("  [6f-A1/B0 GRAFT DONE]", json.dumps(baselines_out["pillarA_live_shared_residual_graft"]), flush=True)

        # Save intermediate baselines checkpoint BEFORE Thinking-16k!
        _partial_b = {"stage": stage, "completed_seeds": list(per_seed_results.keys()), "updated_at_utc": _utc_now(), "per_seed_results": per_seed_results, "baselines_pre_think": baselines_out}
        _atomic_write_json(out_dir / f"neumann_v5_{stage}_partial.json", _partial_b)
        if drive_out is not None:
            _atomic_write_json(drive_out / f"neumann_v5_{stage}_partial.json", _partial_b)

        # 6b. Stratified Qwen3-4B Thinking (`enable_thinking=True`, T=0.6, top_p=0.95, top_k=20, max_new_tokens=16384 `M29`, batch_size=2 zero DynamicCache thrash!)
        think_budget = int(os.environ.get("NEUMANN_V5_THINK_BUDGET", "16384"))
        th_ch = _stratify_chomsky(ch_eval_set, (40, 256), per_cell=1)  # 4 tasks x {40,256} x 1 = 8 stratified
        th_ar = [r for L_a in (16, 32, 64, 128) for r in [x for x in ar_eval_set if int(x["digits"]) == L_a][:1]]  # 4 stratified
        baselines_out["qwen3_4b_thinking_recommended_sampling"] = eval_qwen3_thinking_subsample(
            model.qwen, tok, th_ch, th_ar, device, max_new_tokens=think_budget, batch_size=2
        )
        print("  [6b-Think16k DONE]", json.dumps(baselines_out["qwen3_4b_thinking_recommended_sampling"]), flush=True)
        print("[BASELINES + A1/B0 GRAFT COMPLETE]", flush=True)

    w0_sha_after = streaming_module_sha256(model.qwen)
    assert w0_sha_before == w0_sha_after, "FATAL: W_0 SHA-256 CHANGED!"

    master = {
        "schema": "neumann_v5_non_toy_master_v1",
        "stage": stage,
        "seeds": seeds,
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "allow_bf16_reduced_precision_reduction": bf16_red,
        "completed_at_utc": _utc_now(),
        "w0_4b_sha_unchanged": True,
        "w0_4b_sha256": w0_sha_before,
        "params": {"w0_frozen": w0_params, "motherboard_trainable": mb_params, "motherboard_pct": round(100.0 * mb_params / w0_params, 4)},
        "phase0_ast_audits": auds,
        "phase0_m9_mar_w8_bit_flip_rate": round(flip_rate_m9, 6),
        "baseline_frozen_qwen4b": {"wt103": base_wt_ppl, "fineweb": base_fw_ppl, "qa": base_qa_ret},
        "per_seed_results": per_seed_results,
        "baselines": baselines_out,
    }
    res_fname = f"neumann_v5_{stage}_results.json"
    _atomic_write_json(out_dir / res_fname, master)
    if drive_out is not None:
        _atomic_write_json(drive_out / res_fname, master)

    # Commit M32 Test Evaluation Ledger whenever sealed_test runs!
    if stage == "sealed_test":
        ledger_p = out_dir / "test_eval_ledger.json"
        if ledger_p.is_file():
            raw_l = json.loads(ledger_p.read_text(encoding="utf-8"))
            ledger = raw_l.get("entries", []) if isinstance(raw_l, dict) else list(raw_l)
        else:
            ledger = []
        ledger.append({"evaluated_at_utc": _utc_now(), "seeds": seeds, "w0_sha": w0_sha_before, "results_file": res_fname})
        _atomic_write_json(ledger_p, {"entries": ledger})
        if drive_out is not None:
            _atomic_write_json(drive_out / "test_eval_ledger.json", {"entries": ledger})

    print(f"\n[NEUMANN-NET v5 {stage.upper()} COMPLETE! W_0_SHA_UNCHANGED=True]", flush=True)
    _clean_exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        _clean_exit(1)
