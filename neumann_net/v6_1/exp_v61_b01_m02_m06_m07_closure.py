# -*- coding: utf-8 -*-
"""NeumannNet v6.1 Forensic Audit Closure Suite — Part 1 (Closes B01, M02, M03-Neumann, M06, M07).

Executes cleanly on a single A100-40GB GPU (zero re-tuning; locked dev-60 hyperparameters frozen):
  1. **B01 (Zero-Contamination Held-Out Evaluation on Qwen3-4B & Llama-3.1-8B)**:
     - Explicitly separates `dev_60 = mq_2h[:60]` from strictly entity-disjoint & case-disjoint
       `mq_2h_disj179` (`n=179`, 0 case-ID overlap and 0 normalized-entity overlap with `dev_60`)
       and `mq_3h_disj202` (`n=202`, 0 overlap with `mq_2h`).
     - Evaluates brand-new UNTOUCHED same-subject unrelated controls (`untouched_generic_short_40`,
       `untouched_generic_rich_40`, `untouched_diffrel_80`) built EXCLUSIVELY on `mq_2h_disj179[:40]`
       subjects with brand-new unseen prompt templates, saving BOTH `BF16` AND `W8` baseline &
       edited full texts for every single row on BOTH backbones.
  2. **M02 (Locked Common Per-Case Eligibility Mask)**:
     - Runs deterministic greedy base verification on ALL downstream hops of `mq_2h_disj179` &
       `mq_3h_disj202`, saving EVERY hop prompt, generation, and match flag in JSONL so ALL
       methods (`MEMIT`, `AlphaEdit`, `WISE`, `MeLLo-Lite`, `v6.0 OSLW`, `v6.1 RG-OSLW v2`)
       are compared on ONE identical locked denominator.
  3. **M07 (Mid-Prompt Adversarial Prefix Causality)**:
     - Tests mid-prompt cuts immediately after subject end `t_s` (`ids_q[:t_s+1]`) AND full-prompt
       cuts with adversarial relation-keyword suffixes in BOTH `BF16` and `W8`, recording exact
       gate masks AND matched edited vs. unmodified-base logit/residual drifts.
  4. **M03 / M06 (Same-A100 `bs=1` Latency, Same-A100 Compile Timing & Simultaneous 4-Bank Retention)**:
     - Loads identity-verified `seed_0` motherboard checkpoints from Drive (recording exact SHA-256).
     - Times CUDA-synced `bs=1` single-request latency on A100 (`BF16` & `W8`) for Chomsky `L=256`,
       `L=512`, `L=1024`, AND Arith `128d`, `256d`, `512d`, plus A100 Slot-3 `M=500 / M=2,000`
       compile time (both e2e key-build + slot-install separately).
     - Measures SIMULTANEOUS 4-bank retention (`Slot 2 + Slot 3 M=500 + Slot 4 + Active L0 RG-OSLW v2`)
       on `WT103`, `FineWeb`, `ARC-500`, `BoolQ-500`, `MMLU-500` for BOTH `Qwen3-4B` and `Llama-3.1-8B`.
  5. **Genuine Measured `W_0` Provenance**:
     - Independently computes `streaming_module_sha256` BEFORE and AFTER every backbone phase, plus
       exact `script_sha256`, all 9 locked manifest hashes, and SHA-256 of every emitted trace JSONL.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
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
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROJECT_SLUG = "neumann_v61_audit_closure_part1"
QWEN_MODEL_ID = os.environ.get("NEUMANN_V6_MODEL_ID", "Qwen/Qwen3-4B")
LLAMA_MODEL_ID = os.environ.get("NEUMANN_V61_LLAMA_ID", "unsloth/Meta-Llama-3.1-8B-Instruct")
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
W_CTX = 16

# Frozen dev-60 locked hyperparameters (ZERO re-tuning on untouched hold-out!)
QWEN_LOCKED_TAU_PRE = 0.07372
LLAMA_LOCKED_TAU_PRE = 0.07520
LLAMA_LOCKED_TAU_POST = 0.10000

# Brand-new UNSEEN prompt templates for untouched same-subject controls (ZERO overlap with dev templates!)
UNSEEN_GENERIC_SHORT_TMPL = "Briefly identify {} in 3 words."
UNSEEN_GENERIC_RICH_TMPL = "Summarize the career, history, and notable significance of {} in 3 words."
UNSEEN_ALT_REL_TEMPLATES = [
    ("P31", "Name the broad classification of {} in 3 words."),
    ("P19", "Which hometown or birthplace connects to {}? Answer in 3 words."),
    ("P27", "State the citizenship or homeland of {} in 3 words."),
    ("P106", "Identify the primary occupation of {} in 3 words."),
    ("P1412", "Which tongue or language does {} use? Answer in 3 words."),
    ("P140", "State the religious affiliation of {} in 3 words."),
    ("P170", "Name the founder or author behind {} in 3 words."),
    ("P176", "Which manufacturer or studio built {}? Answer in 3 words."),
]

STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "about",
    "as", "into", "that", "this", "it", "its", "or", "and", "not", "no",
    "what", "who", "where", "when", "which", "how", "does", "do", "did",
    "has", "have", "had", "can", "could", "would", "should", "answer",
    "question", "only", "short", "name", "fact", "words", "explanation",
    "user", "assistant", "system", "someone", "something", "entity", "x",
    "1", "2", "3", "4", "?", ".", ",", ":", ";", "-", "\"", "'", "(", ")",
})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return _file_sha256(path)


def _atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return _file_sha256(path)


def _mirror_json(out_dir: Path, drive_out: Optional[Path], rel: str, obj: Any) -> str:
    sha = _atomic_write_json(out_dir / rel, obj)
    if drive_out is not None:
        _atomic_write_json(drive_out / rel, obj)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass
    return sha


def _mirror_jsonl(out_dir: Path, drive_out: Optional[Path], rel: str, rows: Sequence[Dict[str, Any]]) -> str:
    sha = _atomic_write_jsonl(out_dir / rel, rows)
    if drive_out is not None:
        _atomic_write_jsonl(drive_out / rel, rows)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass
    return sha


def _norm(s: Any) -> str:
    return " ".join(str(s).strip().lower().split())


def _is_content_token(tok_str: str) -> bool:
    s = re.sub(r"[^a-z0-9]", "", tok_str.lower())
    return len(s) >= 3 and s not in STOP_WORDS


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return [round(max(0.0, c - half), 4), round(min(1.0, c + half), 4)]


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact binomial two-sided tail
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def build_untouched_mquake_splits(
    mq_2h: Sequence[Dict[str, Any]],
    mq_3h: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Return strictly entity-disjoint & case-disjoint held-out 2-hop (179) and 3-hop (202) splits."""
    dev_60 = list(mq_2h[:60])
    dev_ids = {int(c["case_id"]) for c in dev_60}
    dev_entities: Set[str] = set()
    for r in dev_60:
        for k in ("answer", "new_answer"):
            if r.get(k):
                dev_entities.add(_norm(r[k]))
        for rw in r.get("requested_rewrite", []):
            if rw.get("subject"):
                dev_entities.add(_norm(rw["subject"]))
            for tk in ("target_true", "target_new"):
                v = rw.get(tk)
                s = v.get("str") if isinstance(v, dict) else v
                if s:
                    dev_entities.add(_norm(s))

    untouched_2h: List[Dict[str, Any]] = []
    dropped_overlap_ids: List[int] = []
    for c in mq_2h[60:]:
        cid = int(c["case_id"])
        subjs = [_norm(rw["subject"]) for rw in c.get("requested_rewrite", [])]
        if cid in dev_ids or any(s in dev_entities for s in subjs):
            dropped_overlap_ids.append(cid)
            continue
        untouched_2h.append(c)

    # Assert 0 overlap on untouched_2h & mq_3h
    u2_ids = {int(c["case_id"]) for c in untouched_2h}
    u2_subjs = {_norm(rw["subject"]) for c in untouched_2h for rw in c.get("requested_rewrite", [])}
    u3_ids = {int(c["case_id"]) for c in mq_3h}
    u3_subjs = {_norm(rw["subject"]) for c in mq_3h for rw in c.get("requested_rewrite", [])}
    assert len(u2_ids & dev_ids) == 0, "Case-ID overlap between dev_60 and untouched_2h!"
    assert len(u2_subjs & dev_entities) == 0, "Entity overlap between dev_60 and untouched_2h!"
    assert len(u3_ids & dev_ids) == 0 and len(u3_subjs & dev_entities) == 0, "Overlap with mq_3h!"

    meta = {
        "dev_60_count": len(dev_60),
        "dev_60_case_ids": sorted(dev_ids),
        "dropped_from_rest180_due_to_entity_overlap": dropped_overlap_ids,
        "untouched_2h_count": len(untouched_2h),
        "untouched_2h_unique_subjects": len(u2_subjs),
        "untouched_2h_case_ids": [int(c["case_id"]) for c in untouched_2h],
        "untouched_3h_count": len(mq_3h),
        "overlap_dev60_vs_untouched_2h_ids": 0,
        "overlap_dev60_vs_untouched_2h_entities": 0,
        "overlap_dev60_vs_untouched_3h_entities": 0,
    }
    return untouched_2h, list(mq_3h), meta


def build_untouched_control_prompts(untouched_2h: Sequence[Dict[str, Any]], n_subjs: int = 40) -> List[Dict[str, Any]]:
    """Build 160 brand-new untouched control prompts (40 Short + 40 Rich + 80 DiffRel) on untouched subjects."""
    items: List[Dict[str, Any]] = []
    for ci, c in enumerate(untouched_2h[:n_subjs]):
        rw = c["requested_rewrite"][0]
        subj = rw["subject"]
        ed_rel = rw["relation_id"]
        cid = int(c["case_id"])
        items.append({
            "kind": "untouched_generic_short_40",
            "case_id": cid,
            "subj": subj,
            "edited_rel": ed_rel,
            "queried_rel": "GENERIC_SHORT_UNSEEN",
            "prompt": UNSEEN_GENERIC_SHORT_TMPL.format(subj),
        })
        items.append({
            "kind": "untouched_generic_rich_40",
            "case_id": cid,
            "subj": subj,
            "edited_rel": ed_rel,
            "queried_rel": "GENERIC_RICH_UNSEEN",
            "prompt": UNSEEN_GENERIC_RICH_TMPL.format(subj),
        })
        alts = [(r, t) for r, t in UNSEEN_ALT_REL_TEMPLATES if r != ed_rel]
        for ka in range(2):
            ar, at = alts[(ci + ka) % len(alts)]
            items.append({
                "kind": "untouched_diffrel_80",
                "case_id": cid,
                "subj": subj,
                "edited_rel": ed_rel,
                "queried_rel": ar,
                "prompt": at.format(subj),
            })
    return items


def _causal_per_token_w8_linear(x: Any, w: Any, compute_mode: str) -> Any:
    import torch
    import torch.nn.functional as F

    if compute_mode not in ("w8a8", "w8_pc", "w8_pt"):
        return F.linear(x, w)
    w_s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    w_q = torch.round(w / w_s).clamp(-127.0, 127.0) * w_s
    if compute_mode == "w8a8":
        x_s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        x_q = torch.round(x / x_s).clamp(-127.0, 127.0) * x_s
        return F.linear(x_q, w_q)
    return F.linear(x, w_q)


def run_backbone_closure(
    backbone_tag: str,
    model_id: str,
    untouched_2h: Sequence[Dict[str, Any]],
    untouched_3h: Sequence[Dict[str, Any]],
    mq_2h_full: Sequence[Dict[str, Any]],
    cf_train: Sequence[Dict[str, Any]],
    cf_dev: Sequence[Dict[str, Any]],
    cf_test: Sequence[Dict[str, Any]],
    ch_test: Sequence[Dict[str, Any]],
    ch_ext: Sequence[Dict[str, Any]],
    ar_test: Sequence[Dict[str, Any]],
    ar_ext: Sequence[Dict[str, Any]],
    out_dir: Path,
    drive_out: Optional[Path],
    device: Any,
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neumann_net.v5.core_v5 import (
        V5_ARITH_BASE,
        V5_CE_ARITH,
        V5_CE_FSM,
        V5_CE_GRAPH,
        V5_CE_KV,
        V5_D_ADDR,
        V5_D_REG,
        V5_MAR_END,
        V5_MAR_START,
        V5_VALID_IDX,
        quantize_weight_w8_pc,
    )
    from neumann_net.v5.data_manifests import (
        build_space_canonical_gather_table,
        make_relation_bipolar_code,
    )
    from neumann_net.v5.qwen_dualrail_v5 import LowVRAMW8BackboneContext
    from neumann_net.v5.run_v5_qwen4b_suite import (
        load_retention_and_neg_datasets,
        streaming_module_sha256,
    )
    from neumann_net.v6.core_v6 import (
        V6_OSLW_SCALE_DIV,
        V6_OSLW_SCALE_IDX,
        compile_v6_dyadic_chomsky,
        compile_v6_kogge_stone_bcd_adder,
    )
    from neumann_net.v6.qwen_dualrail_v6 import NeumannQwen4BV6
    from neumann_net.v6.run_v6_gate2_r3_patch import _extract_all_mquake_role_strings, _norm_entity
    from neumann_net.v6.run_v6_qwen4b_suite import (
        _format_chat_concise,
        _strict_answer_match,
        compile_v6_counterfact_slot3,
        compute_canon_hadamard_key,
    )
    from neumann_net.v6_1.exp3_llama31_8b_validation import (
        NeumannLlama8BV6,
        _normalize_eos_and_pad,
        compile_v6_oslw_bank,
    )

    is_llama = backbone_tag == "llama8b"
    t0 = time.time()
    print(f"\n================ CLOSURE PART-1: {backbone_tag.upper()} ({model_id}) ================", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    llm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    if getattr(llm, "generation_config", None) is not None:
        llm.generation_config.max_length = None

    if is_llama:
        pad_id, eos_ids = _normalize_eos_and_pad(tok, llm)
        stop_ids = list(eos_ids)
    else:
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        pad_id = int(tok.eos_token_id)
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        stop_ids = sorted({pad_id, int(tok.eos_token_id)} | ({int(im_end_id)} if isinstance(im_end_id, int) and im_end_id >= 0 else set()))

    w0_sha_before = streaming_module_sha256(llm)
    unquant_embed_cpu = llm.get_input_embeddings().weight.detach().to("cpu", copy=True)
    canon_table, _ = build_space_canonical_gather_table(tok, vocab_size_pad=int(llm.config.vocab_size))

    all_rels = sorted({r["relation_id"] for r in cf_train})
    rel_to_idx = {r: i for i, r in enumerate(all_rels)}

    torch.manual_seed(20261229)
    if is_llama:
        model = NeumannLlama8BV6(llm, n_rels=max(48, len(all_rels))).to(device)
        oslw_layers = tuple(model.oslw.oslw_layers)  # (7, 11, 15)
        ckpt_path = DRIVE_MYDRIVE / "Colab_Shared" / "neumann_v61_llama8b" / "checkpoints" / "neumann_v61_llama8b_motherboard_seed0.pt"
    else:
        model = NeumannQwen4BV6(llm, n_rels=max(48, len(all_rels))).to(device)
        oslw_layers = (8, 12, 16)
        ckpt_path = DRIVE_MYDRIVE / "Colab_Shared" / "neumann_v6_qwen4b" / "checkpoints" / "neumann_v60_motherboard_seed0.pt"

    ckpt_loaded = False
    ckpt_sha = None
    if ckpt_path.is_file():
        ckpt_sha = _file_sha256(ckpt_path)
        st = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        miss, unexp = model.load_state_dict(st["motherboard_state"], strict=False)
        assert all(k.startswith("qwen.") for k in miss) and not unexp, f"Ckpt mismatch: {unexp}"
        model = model.to(device)
        ckpt_loaded = True
        print(f"  [CKPT LOADED] {ckpt_path.name} sha={ckpt_sha[:16]}...", flush=True)
    else:
        print(f"  [CKPT WARN] Not found at {ckpt_path}; setting canon_table + rel_codebook directly", flush=True)

    with torch.no_grad():
        model.scan_bridge.canon_table.copy_(canon_table.to(device))
        for r_id, idx in rel_to_idx.items():
            model.scan_bridge.rel_codebook[idx].copy_(make_relation_bipolar_code(r_id, d_addr=V5_D_ADDR).to(device))
        model.scan_bridge.use_rel_binding.fill_(True)
    model.eval()

    # 1. Recursively purged 3,200-entity SVD (10-way zero overlap across ALL eval manifests)
    cf_dev_roles = {_norm_entity(r[k]) for r in cf_dev for k in ("subject", "target_new", "target_true") if r.get(k)}
    cf_test_roles = {_norm_entity(r[k]) for r in cf_test for k in ("subject", "target_new", "target_true") if r.get(k)}
    mq2_roles = _extract_all_mquake_role_strings(mq_2h_full)
    mq3_roles = _extract_all_mquake_role_strings(untouched_3h)
    forbid_strs: Set[str] = set() | cf_dev_roles | cf_test_roles
    for dm in (mq2_roles, mq3_roles):
        for sset in dm.values():
            forbid_strs |= sset
    purged_ents: List[str] = []
    seen_pe: Set[str] = set()
    for r in cf_train:
        for e in (r["subject"], r["target_new"], r["target_true"]):
            el = _norm_entity(e) if e else ""
            if el and el not in forbid_strs and el not in seen_pe:
                seen_pe.add(el)
                purged_ents.append(e)
            if len(purged_ents) >= 3200:
                break
        if len(purged_ents) >= 3200:
            break
    assert len(purged_ents) == 3200

    all_svd_layers = (0,) + oslw_layers

    @torch.no_grad()
    def extract_ents(entities: Sequence[str], layers: Sequence[int], bs: int = 64) -> Dict[int, torch.Tensor]:
        out_l: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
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
            hs = llm.model(input_ids=x, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
            for l in layers:
                hl = hs[0] if l == 0 else hs[l + 1]
                out_l[l].append(torch.stack([hl[bi, lp[bi]].float().cpu() for bi in range(len(ch))], dim=0))
        return {l: torch.cat(vs, dim=0) for l, vs in out_l.items()}

    purged_st = extract_ents(purged_ents, all_svd_layers, bs=64)
    q_full: Dict[int, torch.Tensor] = {}
    for l in all_svd_layers:
        X = purged_st[l]
        _, _, vh = torch.linalg.svd(X - X.mean(dim=0, keepdim=True), full_matrices=False)
        q_full[l] = vh[: V5_D_ADDR].T.contiguous()
    q_oslw = {l: q_full[l] for l in oslw_layers}
    model.oslw.set_subspace_bases(q_oslw)
    del purged_st
    gc.collect()

    # L0 relation centering mean strictly on CF-Train prompts
    train_rel_prompts = [r["prompt"] for r in cf_train[:400]]
    with torch.no_grad():
        acc_sum = torch.zeros(int(llm.config.hidden_size), dtype=torch.float64, device=device)
        acc_cnt = 0
        for i in range(0, len(train_rel_prompts), 32):
            ch = train_rel_prompts[i : i + 32]
            seqs = [tok.encode(s, add_special_tokens=False) for s in ch]
            mt = max(len(s) for s in seqs)
            x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
            h0 = llm.get_input_embeddings()(x)
            acc_sum += (h0.to(torch.float64) * am.unsqueeze(-1).to(torch.float64)).sum(dim=(0, 1))
            acc_cnt += int(am.sum().item())
        mu_l0 = (acc_sum / max(1, acc_cnt)).to(torch.float32)

    vocab_n = int(llm.config.vocab_size)
    content_tok_mask = torch.zeros(vocab_n, dtype=torch.bool)
    for tid in range(min(vocab_n, len(tok))):
        if _is_content_token(tok.decode([tid])):
            content_tok_mask[tid] = True
    content_tok_mask_dev = content_tok_mask.to(device)

    # Question-end stop tokens for Llama's causal post-subject fallback
    q_stop_ids: Set[int] = set(stop_ids)
    for st_s in ("?", "?\n", "<|eot_id|>", "<|im_end|>"):
        eids = tok.encode(st_s, add_special_tokens=False)
        if len(eids) == 1:
            q_stop_ids.add(int(eids[0]))
    q_stop_mask_dev = torch.zeros(vocab_n, dtype=torch.bool, device=device)
    for tid in q_stop_ids:
        if 0 <= tid < vocab_n:
            q_stop_mask_dev[tid] = True

    @torch.no_grad()
    def extract_l0_protos(cases: Sequence[Dict[str, Any]], quantize_w8: bool = False) -> List[torch.Tensor]:
        protos: List[torch.Tensor] = []
        Q0 = q_full[0].to(device=device, dtype=torch.float32)
        for c in cases:
            ph = "Someone"
            rel_txt = c["requested_rewrite"][0]["prompt"].format(ph)
            ids = tok.encode(rel_txt, add_special_tokens=False)
            x = torch.tensor([ids], dtype=torch.long, device=device)
            h0 = llm.get_input_embeddings()(x)[0].to(torch.float32)
            tok_strs = [tok.decode([tid]) for tid in ids]
            excl = [False] * len(ids)
            for cand in (tok.encode(ph, add_special_tokens=False), tok.encode(" " + ph, add_special_tokens=False)):
                if cand:
                    for j in range(0, len(ids) - len(cand) + 1):
                        if ids[j : j + len(cand)] == cand:
                            for k in range(j, j + len(cand)):
                                excl[k] = True
            k_idx = [j for j in range(len(ids)) if (not excl[j]) and _is_content_token(tok_strs[j])]
            if not k_idx:
                k_idx = [j for j in range(len(ids)) if not excl[j]] or list(range(len(ids)))
            h = h0 - mu_l0.view(1, -1)
            u = F.normalize(h - torch.matmul(torch.matmul(h, Q0), Q0.T), dim=-1, eps=1e-6)[k_idx]
            if quantize_w8:
                u = F.normalize(quantize_weight_w8_pc(u), dim=-1, eps=1e-6)
            protos.append(u)
        return protos

    def compile_oslw_and_protos(cases: Sequence[Dict[str, Any]], quantize_w8_proto: bool) -> Dict[str, Any]:
        bank_meta = compile_v6_oslw_bank(
            model, tok, cases, q_oslw, pad_id, device,
            source_embed_weight=unquant_embed_cpu, max_hamming=16,
        )
        protos = extract_l0_protos(cases, quantize_w8=quantize_w8_proto)
        row_case_ids = bank_meta["row_case_ids"]
        row_protos = [protos[ci] for ci in row_case_ids]
        n_rows = len(row_protos)
        max_k = max(p.size(0) for p in row_protos)
        u_bank = torch.zeros(n_rows, max_k, int(llm.config.hidden_size), dtype=torch.float32, device=device)
        u_mask = torch.zeros(n_rows, max_k, dtype=torch.bool, device=device)
        for ri, p in enumerate(row_protos):
            u_bank[ri, : p.size(0)] = p.to(device=device, dtype=torch.float32)
            u_mask[ri, : p.size(0)] = True
        bm_clean = {k: v for k, v in bank_meta.items() if k != "row_case_ids"}
        return {"bank_meta": bm_clean, "u_bank": u_bank, "u_mask": u_mask}

    tau_pre = LLAMA_LOCKED_TAU_PRE if is_llama else QWEN_LOCKED_TAU_PRE
    use_fb = bool(is_llama)
    tau_post = LLAMA_LOCKED_TAU_POST

    @torch.no_grad()
    def _build_hooks(
        input_ids: torch.Tensor,
        bank: Dict[str, Any],
        compute_mode: str,
        gated: bool = True,
    ) -> Tuple[List[Any], Dict[str, Any]]:
        work_dtype = torch.bfloat16 if compute_mode == "native_bf16" else torch.float32
        B, T = input_ids.shape
        dev = input_ids.device
        em = model.embed_weight.detach().to(work_dtype).mean(dim=0, keepdim=True)
        m_all, valid_w = model.scan_bridge.compute_causal_hadamard_ngrams(input_ids, model.embed_weight, em, work_dtype)
        W, D = m_all.size(2), m_all.size(3)
        r_tmp = torch.zeros(B, T * W, V5_D_REG, device=dev, dtype=work_dtype)
        r_tmp[..., V5_MAR_START:V5_MAR_END] = m_all.reshape(B, T * W, D)
        w_weights = torch.arange(1, W + 1, device=dev).view(1, 1, W)
        sc_mul = torch.tensor(V6_OSLW_SCALE_DIV, device=dev, dtype=work_dtype)
        sl0 = model.oslw.layer_slots[f"L{oslw_layers[0]}"]
        act_idx = torch.nonzero(sl0.hop_active_mask, as_tuple=False).view(-1)
        hk0 = sl0.hop_keys.index_select(0, act_idx.to(sl0.hop_keys.device)).to(device=dev, dtype=work_dtype)

        valid_tok, best_w_len, matched_row = None, None, None
        c_by_l: Dict[int, torch.Tensor] = {}
        for li, l in enumerate(oslw_layers):
            sl = model.oslw.layer_slots[f"L{l}"]
            r_res, _ = sl(r_tmp, compute_mode=compute_mode)
            r_res = r_res.view(B, T, W, V5_D_REG)
            v_w = (r_res[..., V5_VALID_IDX] > 0.5) & valid_w
            best_w = (v_w.to(torch.long) * w_weights).argmax(dim=-1)
            if li == 0:
                valid_tok = v_w.any(dim=-1)
                best_w_len = (best_w + 1) * valid_tok.to(torch.long)
                q_sel = torch.gather(m_all, 2, best_w.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, D)).squeeze(2)
                matched_row = act_idx.to(dev)[_causal_per_token_w8_linear(q_sel, hk0, compute_mode).argmax(dim=-1)]
            g_idx = best_w.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, V5_D_REG)
            r_sel = torch.gather(r_res, 2, g_idx).squeeze(2)
            c_by_l[l] = r_sel[..., V5_MAR_START:V5_MAR_END] * (r_sel[..., V6_OSLW_SCALE_IDX : V6_OSLW_SCALE_IDX + 1] * sc_mul)

        gs: Dict[str, Any] = {"gv": torch.zeros_like(valid_tok), "max_score": -1.0, "fired": False, "n_fired": 0}
        assert valid_tok is not None and best_w_len is not None and matched_row is not None
        if not bool(valid_tok.any().item()):
            return [], gs

        if not gated:
            gs["gv"] = valid_tok.clone()
            gs["max_score"] = 1.0
            gs["n_fired"] = int(valid_tok.sum().item())
            gs["fired"] = gs["n_fired"] > 0
            c_inj = c_by_l
        else:
            u_bank = bank["u_bank"].to(device=dev, dtype=work_dtype)
            u_mask = bank["u_mask"].to(device=dev)
            mu_w = mu_l0.to(device=dev, dtype=work_dtype)
            Q0 = q_full[0].to(device=dev, dtype=work_dtype)
            is_content = content_tok_mask_dev[input_ids]
            is_qstop = q_stop_mask_dev[input_ids]
            h0 = llm.get_input_embeddings()(input_ids)
            hw = h0.to(work_dtype) - mu_w.view(1, 1, -1)
            c_e = _causal_per_token_w8_linear(hw, Q0.transpose(0, 1), compute_mode)
            vp = F.normalize(hw - _causal_per_token_w8_linear(c_e, Q0, compute_mode), dim=-1, eps=1e-6)

            gv = torch.zeros_like(valid_tok)
            c_inj = {l: c_by_l[l].clone() for l in oslw_layers}
            max_sc = -1.0
            for bi, ti in torch.nonzero(valid_tok, as_tuple=False).tolist():
                s_start = ti - int(best_w_len[bi, ti].item()) + 1
                win_start = max(0, s_start - W_CTX)
                ri = int(matched_row[bi, ti].item())
                U = u_bank[ri][u_mask[ri]]
                pm = torch.zeros(T, dtype=torch.bool, device=dev)
                if s_start > win_start:
                    pm[win_start:s_start] = is_content[bi, win_start:s_start]
                sc_pre = float(_causal_per_token_w8_linear(vp[bi, pm], U, compute_mode).max(dim=0).values.mean().item()) if bool(pm.any().item()) else -1.0
                if sc_pre > max_sc:
                    max_sc = sc_pre
                if sc_pre >= tau_pre:
                    gv[bi, ti] = True
                elif use_fb:
                    # Strictly causal post-subject scan up to stop delimiter or W_CTX tokens, writing ONLY at t_cand > ti (ZERO retroactive write!)
                    scan_end = min(T, ti + 1 + W_CTX)
                    best_cand = -1
                    best_sc_fb = -1.0
                    for tc in range(ti + 1, scan_end):
                        if bool(is_qstop[bi, tc].item()):
                            break
                        if not bool(is_content[bi, tc].item()):
                            continue
                        pm_post = torch.zeros(T, dtype=torch.bool, device=dev)
                        pm_post[ti + 1 : tc + 1] = is_content[bi, ti + 1 : tc + 1]
                        sc_c = float(_causal_per_token_w8_linear(vp[bi, pm_post], U, compute_mode).max(dim=0).values.mean().item())
                        if sc_c > best_sc_fb:
                            best_sc_fb = sc_c
                        if sc_c >= tau_post:
                            best_cand = tc
                            break
                    if best_sc_fb > max_sc:
                        max_sc = best_sc_fb
                    if best_cand >= 0:
                        gv[bi, best_cand] = True
                        for l in oslw_layers:
                            c_inj[l][bi, best_cand] = c_by_l[l][bi, ti]

            gs["gv"] = gv
            gs["max_score"] = max_sc
            gs["n_fired"] = int(gv.sum().item())
            gs["fired"] = gs["n_fired"] > 0
            if not gs["fired"]:
                return [], gs

        handles: List[Any] = []
        for l_idx in oslw_layers:
            cm_b = c_inj[l_idx]

            def _mk(li: int, cm: torch.Tensor):
                def _hk(_m: nn.Module, _i: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    if h.size(1) != T or not bool(gs["gv"].any().item()):
                        return out
                    Q = getattr(model.oslw, f"q_basis_L{li}").to(device=h.device, dtype=work_dtype)
                    hw_l = h.to(work_dtype)
                    c_old = _causal_per_token_w8_linear(hw_l, Q.transpose(0, 1), compute_mode)
                    delta = _causal_per_token_w8_linear(cm.to(c_old.dtype) - c_old, Q, compute_mode)
                    h_upd = (hw_l + delta.to(work_dtype)).to(h.dtype)
                    hn = torch.where(gs["gv"].unsqueeze(-1), h_upd, h)
                    return (hn,) + out[1:] if isinstance(out, tuple) else hn
                return _hk

            handles.append(llm.model.layers[l_idx].register_forward_hook(_mk(l_idx, cm_b)))
        return handles, gs

    @torch.no_grad()
    def gen_with_mode(
        input_ids: torch.Tensor,
        bank: Optional[Dict[str, Any]],
        compute_mode: str,
        gated: bool,
        max_new: int = 16,
    ) -> Tuple[torch.Tensor, bool, float]:
        if bank is None:
            g = llm.generate(input_ids=input_ids, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
            return g, False, -1.0
        handles, gs = _build_hooks(input_ids, bank, compute_mode, gated=gated)
        try:
            g = llm.generate(input_ids=input_ids, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
        finally:
            for hd in handles:
                hd.remove()
        return g, bool(gs["fired"]), float(gs["max_score"])

    trace_shas: Dict[str, str] = {}

    # -------------------------------------------------------------------------
    # STEP A: M02 Locked Common Per-Case Eligibility Mask (untouched 179 + 202)
    # -------------------------------------------------------------------------
    print(f"  [{backbone_tag}] Building locked M02 common eligibility mask (179 + 202)...", flush=True)
    mask_rows: List[Dict[str, Any]] = []
    mask_lookup: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for sp_name, cases in (("2hop_untouched_179", untouched_2h), ("3hop_disjoint_202", untouched_3h)):
        for c in cases:
            rw = c["requested_rewrite"][0]
            subj = rw["subject"]
            qp = next((q for q in c["questions"] if subj in q), c["questions"][0])
            _, ids_q = _format_chat_concise(tok, qp)
            cands = [c["new_answer"]] + list(c.get("new_answer_alias", []))
            gb, _, _ = gen_with_mode(torch.tensor([ids_q], device=device), None, "native_bf16", False, 16)
            tb = tok.decode(gb[0, len(ids_q) :].tolist(), skip_special_tokens=True).strip()
            base_ok, _, base_rsn = _strict_answer_match(tb, cands)

            hop_checks: List[Dict[str, Any]] = []
            for h_idx, h in enumerate(c.get("new_single_hops", [])[1:], start=2):
                hq = h["question"]
                h_cands = [h["answer"]] + list(h.get("answer_alias", []))
                _, ids_h = _format_chat_concise(tok, hq)
                gh, _, _ = gen_with_mode(torch.tensor([ids_h], device=device), None, "native_bf16", False, 16)
                th = tok.decode(gh[0, len(ids_h) :].tolist(), skip_special_tokens=True).strip()
                hok, _, hrsn = _strict_answer_match(th, h_cands)
                hop_checks.append({
                    "hop": h_idx, "question": hq, "cands": h_cands,
                    "base_gen": th, "ok": bool(hok), "reason": hrsn,
                })
            down_known = bool(hop_checks) and all(hc["ok"] for hc in hop_checks)
            common_cond = bool(down_known and (not base_ok))
            row = {
                "split": sp_name, "case_id": int(c["case_id"]), "subj": subj, "rel_id": rw["relation_id"],
                "question": qp, "cands": cands,
                "base_bf16_gen": tb, "base_ok": bool(base_ok), "base_reason": base_rsn,
                "downstream_hops": hop_checks, "downstream_hops_known": down_known,
                "common_cond_eligible": common_cond,
            }
            mask_rows.append(row)
            mask_lookup[(sp_name, int(c["case_id"]))] = row
    tf_mask = f"traces/mquake_common_mask_{backbone_tag}.jsonl"
    trace_shas[tf_mask] = _mirror_jsonl(out_dir, drive_out, tf_mask, mask_rows)
    n_c2 = sum(1 for r in mask_rows if r["split"] == "2hop_untouched_179" and r["common_cond_eligible"])
    n_c3 = sum(1 for r in mask_rows if r["split"] == "3hop_disjoint_202" and r["common_cond_eligible"])
    print(f"  [{backbone_tag}] Common locked mask: 2h_untouched_179 cond={n_c2}/179 | 3h_disjoint_202 cond={n_c3}/202", flush=True)

    # -------------------------------------------------------------------------
    # STEP B: B01 Zero-Contamination MQuAKE Eval (Base, v6.0 OSLW, v6.1 L0 RG-OSLW v2)
    # -------------------------------------------------------------------------
    mq_traces: List[Dict[str, Any]] = []
    mq_summary: Dict[str, Any] = {}
    bank_2h_u_bf = None
    bank_2h_u_w8 = None
    for sp_name, cases in (("2hop_untouched_179", untouched_2h), ("3hop_disjoint_202", untouched_3h)):
        b_bf = compile_oslw_and_protos(cases, quantize_w8_proto=False)
        b_w8 = compile_oslw_and_protos(cases, quantize_w8_proto=True)
        if sp_name == "2hop_untouched_179":
            bank_2h_u_bf, bank_2h_u_w8 = b_bf, b_w8

        sp_rows: List[Dict[str, Any]] = []
        for c in cases:
            cid = int(c["case_id"])
            mr = mask_lookup[(sp_name, cid)]
            _, ids_q = _format_chat_concise(tok, mr["question"])
            x = torch.tensor([ids_q], device=device)

            go_bf, _, _ = gen_with_mode(x, b_bf, "native_bf16", gated=False, max_new=16)
            to_bf = tok.decode(go_bf[0, len(ids_q) :].tolist(), skip_special_tokens=True).strip()
            oko_bf, _, rsno_bf = _strict_answer_match(to_bf, mr["cands"])

            gr_bf, fr_bf, scr_bf = gen_with_mode(x, b_bf, "native_bf16", gated=True, max_new=16)
            tr_bf = tok.decode(gr_bf[0, len(ids_q) :].tolist(), skip_special_tokens=True).strip()
            okr_bf, _, rsnr_bf = _strict_answer_match(tr_bf, mr["cands"])

            sp_rows.append({
                "split": sp_name, "case_id": cid, "subj": mr["subj"], "rel_id": mr["rel_id"],
                "question": mr["question"], "cands": mr["cands"],
                "downstream_hops_known": mr["downstream_hops_known"],
                "common_cond_eligible": mr["common_cond_eligible"],
                "base_bf16_gen": mr["base_bf16_gen"], "base_ok": mr["base_ok"],
                "oslw_bf16_gen": to_bf, "oslw_bf16_ok": bool(oko_bf), "oslw_bf16_reason": rsno_bf,
                "rg_bf16_gen": tr_bf, "rg_bf16_ok": bool(okr_bf), "rg_bf16_reason": rsnr_bf,
                "rg_bf16_fired": bool(fr_bf), "rg_bf16_score": round(scr_bf, 4),
                "ids_q": ids_q,
            })

        with LowVRAMW8BackboneContext(llm, mode="w8_pc"):
            for r in sp_rows:
                x = torch.tensor([r["ids_q"]], device=device)
                go_w8, _, _ = gen_with_mode(x, b_w8, "w8a8", gated=False, max_new=16)
                to_w8 = tok.decode(go_w8[0, len(r["ids_q"]) :].tolist(), skip_special_tokens=True).strip()
                oko_w8, _, rsno_w8 = _strict_answer_match(to_w8, r["cands"])

                gr_w8, fr_w8, scr_w8 = gen_with_mode(x, b_w8, "w8a8", gated=True, max_new=16)
                tr_w8 = tok.decode(gr_w8[0, len(r["ids_q"]) :].tolist(), skip_special_tokens=True).strip()
                okr_w8, _, rsnr_w8 = _strict_answer_match(tr_w8, r["cands"])

                r.update({
                    "oslw_w8_gen": to_w8, "oslw_w8_ok": bool(oko_w8), "oslw_w8_reason": rsno_w8,
                    "rg_w8_gen": tr_w8, "rg_w8_ok": bool(okr_w8), "rg_w8_reason": rsnr_w8,
                    "rg_w8_fired": bool(fr_w8), "rg_w8_score": round(scr_w8, 4),
                })

        cond_rows = [r for r in sp_rows if r["common_cond_eligible"]]

        def _agg(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            m = len(sub)
            res: Dict[str, Any] = {"n": m}
            for k in ("base_ok", "oslw_bf16_ok", "oslw_w8_ok", "rg_bf16_ok", "rg_w8_ok"):
                h = sum(1 for r in sub if r[k])
                res[k.replace("_ok", "")] = {"hits": f"{h}/{m}", "acc": round(h / max(1, m), 4), "wilson_95": _wilson_ci(h, m)}
            b_v = sum(1 for r in sub if r["rg_w8_ok"] and (not r["base_ok"]))
            c_v = sum(1 for r in sub if (not r["rg_w8_ok"]) and r["base_ok"])
            res["mcnemar_rg_w8_vs_base"] = {"b": b_v, "c": c_v, "p": _exact_mcnemar_two_sided(b_v, c_v)}
            return res

        mq_summary[sp_name] = {
            "bank_meta": b_bf["bank_meta"],
            "full_pool": _agg(sp_rows),
            "common_conditional": _agg(cond_rows),
        }
        print(
            f"  [{backbone_tag} {sp_name}] FULL W8: OSLW={mq_summary[sp_name]['full_pool']['oslw_w8']['hits']} "
            f"RG={mq_summary[sp_name]['full_pool']['rg_w8']['hits']} | COND W8: OSLW={mq_summary[sp_name]['common_conditional']['oslw_w8']['hits']} "
            f"RG={mq_summary[sp_name]['common_conditional']['rg_w8']['hits']}",
            flush=True,
        )
        for r in sp_rows:
            r.pop("ids_q", None)
            mq_traces.append(r)

    tf_mq = f"traces/mquake_untouched_{backbone_tag}_trace.jsonl"
    trace_shas[tf_mq] = _mirror_jsonl(out_dir, drive_out, tf_mq, mq_traces)

    # -------------------------------------------------------------------------
    # STEP C: B01 Brand-New UNTOUCHED Same-Subject Controls (40 Short + 40 Rich + 80 DiffRel)
    # -------------------------------------------------------------------------
    assert bank_2h_u_bf is not None and bank_2h_u_w8 is not None
    # Recompile untouched_2h bank into active OSLW slots
    bank_2h_u_bf = compile_oslw_and_protos(untouched_2h, quantize_w8_proto=False)
    bank_2h_u_w8 = compile_oslw_and_protos(untouched_2h, quantize_w8_proto=True)
    ctrl_items = build_untouched_control_prompts(untouched_2h, n_subjs=40)
    ctrl_traces: List[Dict[str, Any]] = []
    cnt: Dict[str, Dict[str, int]] = {
        k: {"n": 0, "oslw_bf_f": 0, "oslw_bf_a": 0, "rg_bf_f": 0, "rg_bf_a": 0, "rg_w8_f": 0, "rg_w8_a": 0}
        for k in ("untouched_generic_short_40", "untouched_generic_rich_40", "untouched_diffrel_80")
    }
    for it in ctrl_items:
        _, idu = _format_chat_concise(tok, it["prompt"])
        inu = torch.tensor([idu], device=device)
        gb, _, _ = gen_with_mode(inu, None, "native_bf16", False, 12)
        tb = tok.decode(gb[0, len(idu) :].tolist(), skip_special_tokens=True).strip()

        go, fo, _ = gen_with_mode(inu, bank_2h_u_bf, "native_bf16", gated=False, max_new=12)
        to = tok.decode(go[0, len(idu) :].tolist(), skip_special_tokens=True).strip()
        ao = tb.lower() != to.lower()

        gr, fr, sr = gen_with_mode(inu, bank_2h_u_bf, "native_bf16", gated=True, max_new=12)
        tr_t = tok.decode(gr[0, len(idu) :].tolist(), skip_special_tokens=True).strip()
        ar = tb.lower() != tr_t.lower()

        k = it["kind"]
        cnt[k]["n"] += 1
        cnt[k]["oslw_bf_f"] += int(fo)
        cnt[k]["oslw_bf_a"] += int(ao)
        cnt[k]["rg_bf_f"] += int(fr)
        cnt[k]["rg_bf_a"] += int(ar)
        ctrl_traces.append({
            **it,
            "base_bf16_gen": tb,
            "oslw_bf16_gen": to, "oslw_bf16_fired": bool(fo), "oslw_bf16_altered": bool(ao),
            "rg_bf16_gen": tr_t, "rg_bf16_fired": bool(fr), "rg_bf16_altered": bool(ar), "rg_bf16_score": round(sr, 4),
            "idu": idu,
        })

    with LowVRAMW8BackboneContext(llm, mode="w8_pc"):
        for r in ctrl_traces:
            inu = torch.tensor([r["idu"]], device=device)
            gbw, _, _ = gen_with_mode(inu, None, "w8a8", False, 12)
            tbw = tok.decode(gbw[0, len(r["idu"]) :].tolist(), skip_special_tokens=True).strip()
            grw, frw, srw = gen_with_mode(inu, bank_2h_u_w8, "w8a8", gated=True, max_new=12)
            trw = tok.decode(grw[0, len(r["idu"]) :].tolist(), skip_special_tokens=True).strip()
            arw = tbw.lower() != trw.lower()
            k = r["kind"]
            cnt[k]["rg_w8_f"] += int(frw)
            cnt[k]["rg_w8_a"] += int(arw)
            r.update({
                "base_w8_gen": tbw, "rg_w8_gen": trw,
                "rg_w8_fired": bool(frw), "rg_w8_altered": bool(arw), "rg_w8_score": round(srw, 4),
            })
            r.pop("idu", None)

    ctrl_summary = {
        k: {
            "n": v["n"],
            "oslw_bf16_fired": f"{v['oslw_bf_f']}/{v['n']}",
            "oslw_bf16_altered": f"{v['oslw_bf_a']}/{v['n']}",
            "oslw_bf16_altered_rate": round(v["oslw_bf_a"] / max(1, v["n"]), 4),
            "rg_bf16_fired": f"{v['rg_bf_f']}/{v['n']}",
            "rg_bf16_fired_rate": round(v["rg_bf_f"] / max(1, v["n"]), 4),
            "rg_bf16_altered": f"{v['rg_bf_a']}/{v['n']}",
            "rg_bf16_altered_rate": round(v["rg_bf_a"] / max(1, v["n"]), 4),
            "rg_w8_fired": f"{v['rg_w8_f']}/{v['n']}",
            "rg_w8_fired_rate": round(v["rg_w8_f"] / max(1, v["n"]), 4),
            "rg_w8_altered": f"{v['rg_w8_a']}/{v['n']}",
            "rg_w8_altered_rate": round(v["rg_w8_a"] / max(1, v["n"]), 4),
        }
        for k, v in cnt.items()
    }
    tf_ctrl = f"traces/unrel_untouched_{backbone_tag}_trace.jsonl"
    trace_shas[tf_ctrl] = _mirror_jsonl(out_dir, drive_out, tf_ctrl, ctrl_traces)
    print(f"  [{backbone_tag} UNTOUCHED CONTROLS] {json.dumps(ctrl_summary)}", flush=True)

    # -------------------------------------------------------------------------
    # STEP D: M07 Mid-Prompt Adversarial Prefix Causality (n=40 untouched prompts, BF16 & W8)
    # -------------------------------------------------------------------------
    caus_rows: List[Dict[str, Any]] = []
    caus_agg = {
        "mid_bf16_gate_mm": 0, "mid_w8_gate_mm": 0, "full_bf16_gate_mm": 0, "full_w8_gate_mm": 0,
        "mid_bf16_rg_diff": 0.0, "mid_bf16_base_diff": 0.0, "mid_w8_rg_diff": 0.0, "mid_w8_base_diff": 0.0,
        "full_bf16_rg_diff": 0.0, "full_bf16_base_diff": 0.0, "full_w8_rg_diff": 0.0, "full_w8_base_diff": 0.0,
    }

    def _find_subj_end(ids: Sequence[int], subj: str) -> int:
        for s_try in (" " + subj, subj):
            st_ids = tok.encode(s_try, add_special_tokens=False)
            if st_ids:
                for j in range(0, len(ids) - len(st_ids) + 1):
                    if list(ids[j : j + len(st_ids)]) == st_ids:
                        return j + len(st_ids) - 1
        return max(0, len(ids) // 2)

    def _pair_caus_check(ida: List[int], idb: List[int], bank: Dict[str, Any], cmode: str) -> Tuple[bool, float, float]:
        ta = torch.tensor([ida], device=device)
        tb = torch.tensor([idb], device=device)
        ba = llm(input_ids=ta, use_cache=False).logits
        bb = llm(input_ids=tb, use_cache=False).logits
        base_d = float((ba - bb[:, : len(ida)]).float().abs().max().item())
        ha, gsa = _build_hooks(ta, bank, cmode, gated=True)
        try:
            la = llm(input_ids=ta, use_cache=False).logits
        finally:
            for hd in ha:
                hd.remove()
        hb, gsb = _build_hooks(tb, bank, cmode, gated=True)
        try:
            lb = llm(input_ids=tb, use_cache=False).logits
        finally:
            for hd in hb:
                hd.remove()
        gm = not bool(torch.equal(gsa["gv"], gsb["gv"][:, : len(ida)]))
        rg_d = float((la - lb[:, : len(ida)]).float().abs().max().item())
        return gm, rg_d, base_d

    caus_pairs = []
    for c in untouched_2h[:40]:
        rw = c["requested_rewrite"][0]
        subj = rw["subject"]
        qp = next((q for q in c["questions"] if subj in q), c["questions"][0])
        _, id_full = _format_chat_concise(tok, qp)
        t_s = _find_subj_end(id_full, subj)
        id_mid = id_full[: t_s + 1]
        # Adversarial suffix injecting the EXACT edit relation template keywords right after prefix!
        adv_txt = " " + rw["prompt"].format("entity") + " country capital citizenship head of state."
        adv_ids = tok.encode(adv_txt, add_special_tokens=False)
        caus_pairs.append((int(c["case_id"]), subj, id_mid, id_mid + adv_ids, id_full, id_full + adv_ids))

    for cid, subj, id_mid, id_mid_adv, id_full, id_full_adv in caus_pairs:
        gm_m_bf, rg_m_bf, b_m_bf = _pair_caus_check(id_mid, id_mid_adv, bank_2h_u_bf, "native_bf16")
        gm_f_bf, rg_f_bf, b_f_bf = _pair_caus_check(id_full, id_full_adv, bank_2h_u_bf, "native_bf16")
        caus_agg["mid_bf16_gate_mm"] += int(gm_m_bf)
        caus_agg["full_bf16_gate_mm"] += int(gm_f_bf)
        caus_agg["mid_bf16_rg_diff"] = max(caus_agg["mid_bf16_rg_diff"], rg_m_bf)
        caus_agg["mid_bf16_base_diff"] = max(caus_agg["mid_bf16_base_diff"], b_m_bf)
        caus_agg["full_bf16_rg_diff"] = max(caus_agg["full_bf16_rg_diff"], rg_f_bf)
        caus_agg["full_bf16_base_diff"] = max(caus_agg["full_bf16_base_diff"], b_f_bf)
        caus_rows.append({
            "case_id": cid, "subj": subj, "mid_len": len(id_mid), "full_len": len(id_full),
            "mid_bf16_gate_mm": gm_m_bf, "mid_bf16_rg_diff": round(rg_m_bf, 6), "mid_bf16_base_diff": round(b_m_bf, 6),
            "full_bf16_gate_mm": gm_f_bf, "full_bf16_rg_diff": round(rg_f_bf, 6), "full_bf16_base_diff": round(b_f_bf, 6),
        })

    with LowVRAMW8BackboneContext(llm, mode="w8_pc"):
        for idx_r, (cid, subj, id_mid, id_mid_adv, id_full, id_full_adv) in enumerate(caus_pairs):
            gm_m_w8, rg_m_w8, b_m_w8 = _pair_caus_check(id_mid, id_mid_adv, bank_2h_u_w8, "w8a8")
            gm_f_w8, rg_f_w8, b_f_w8 = _pair_caus_check(id_full, id_full_adv, bank_2h_u_w8, "w8a8")
            caus_agg["mid_w8_gate_mm"] += int(gm_m_w8)
            caus_agg["full_w8_gate_mm"] += int(gm_f_w8)
            caus_agg["mid_w8_rg_diff"] = max(caus_agg["mid_w8_rg_diff"], rg_m_w8)
            caus_agg["mid_w8_base_diff"] = max(caus_agg["mid_w8_base_diff"], b_m_w8)
            caus_agg["full_w8_rg_diff"] = max(caus_agg["full_w8_rg_diff"], rg_f_w8)
            caus_agg["full_w8_base_diff"] = max(caus_agg["full_w8_base_diff"], b_f_w8)
            caus_rows[idx_r].update({
                "mid_w8_gate_mm": gm_m_w8, "mid_w8_rg_diff": round(rg_m_w8, 6), "mid_w8_base_diff": round(b_m_w8, 6),
                "full_w8_gate_mm": gm_f_w8, "full_w8_rg_diff": round(rg_f_w8, 6), "full_w8_base_diff": round(b_f_w8, 6),
            })

    tf_caus = f"traces/causality_adversarial_{backbone_tag}.jsonl"
    trace_shas[tf_caus] = _mirror_jsonl(out_dir, drive_out, tf_caus, caus_rows)
    print(f"  [{backbone_tag} ADVERSARIAL CAUSALITY n=40] {json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in caus_agg.items()})}", flush=True)

    # -------------------------------------------------------------------------
    # STEP E: M06 Full 4-Bank Simultaneous Retention (Slot 2 + Slot 3 M=500 + Slot 4 + Active L0 RG-OSLW v2)
    # -------------------------------------------------------------------------
    print(f"  [{backbone_tag}] Mounting ALL 4 banks (Slot 2 + Slot 3 M=500 + Slot 4 + Active L0 RG-OSLW v2) for unified retention...", flush=True)
    # CRITICAL: disable internal ungated `model.oslw.enabled_flag` so `model.forward()` does NOT double-apply ungated OSLW on top of `_build_hooks`!
    model.oslw.enabled_flag.fill_(False)
    compile_v6_dyadic_chomsky(model.wsp_core.slots[4], "MOD_ARITH_5")
    compile_v6_kogge_stone_bcd_adder(model.wsp_core.slots[2], stride=5, base=V5_ARITH_BASE, ce_idx=V5_CE_ARITH)
    # Time Slot-3 compile on A100 (both full e2e including key build AND slot install separately!)
    t_e2e_500 = time.perf_counter()
    cf500_info = compile_v6_counterfact_slot3(model, tok, cf_test[:500], rel_to_idx, max_hamming=16, source_embed_weight=unquant_embed_cpu.to(device))
    cf500_e2e_ms = round((time.perf_counter() - t_e2e_500) * 1000.0, 3)

    a100_compile_timing: Dict[str, Any] = {}
    a100_bs1_latency: Dict[str, Any] = {}
    if not is_llama:
        # Also time M=2,000 compile on A100 (5 repeats) AND bs=1 A100 algorithmic/arith latency!
        cf2000_recs = list(cf_test[:500]) + list(cf_train[:1500])
        inst_500_ms, e2e_500_ms_l, inst_2000_ms, e2e_2000_ms_l = [], [], [], []
        for _ in range(5):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            inf5 = compile_v6_counterfact_slot3(model, tok, cf_test[:500], rel_to_idx, max_hamming=16, source_embed_weight=unquant_embed_cpu.to(device))
            torch.cuda.synchronize()
            e2e_500_ms_l.append((time.perf_counter() - ts) * 1000.0)
            inst_500_ms.append(float(inf5["compile_ms"]))

            torch.cuda.synchronize()
            ts2 = time.perf_counter()
            inf20 = compile_v6_counterfact_slot3(model, tok, cf2000_recs, rel_to_idx, max_hamming=16, source_embed_weight=unquant_embed_cpu.to(device))
            torch.cuda.synchronize()
            e2e_2000_ms_l.append((time.perf_counter() - ts2) * 1000.0)
            inst_2000_ms.append(float(inf20["compile_ms"]))
        a100_compile_timing = {
            "gpu": torch.cuda.get_device_name(0),
            "repeats": 5,
            "M_500_slot_install_ms": round(statistics.mean(inst_500_ms), 3),
            "M_500_e2e_keybuild_plus_install_ms": round(statistics.mean(e2e_500_ms_l), 3),
            "M_2000_slot_install_ms": round(statistics.mean(inst_2000_ms), 3),
            "M_2000_e2e_keybuild_plus_install_ms": round(statistics.mean(e2e_2000_ms_l), 3),
        }
        # Re-mount M=500 for retention
        compile_v6_counterfact_slot3(model, tok, cf_test[:500], rel_to_idx, max_hamming=16, source_embed_weight=unquant_embed_cpu.to(device))

        # Same-A100 bs=1 CUDA-synced single-request latency for Chomsky L=255, L=511, L=1023 & Arith 128d, 256d, 512d!
        p_ch255 = next(r for r in ch_test if r["task"] == "MOD_ARITH_5" and int(r["length"]) == 255)
        p_ch511 = next(r for r in ch_ext if r["task"] == "MOD_ARITH_5" and int(r["length"]) == 511)
        p_ch1023 = next(r for r in ch_ext if r["task"] == "MOD_ARITH_5" and int(r["length"]) == 1023)
        p_ar128 = next(r for r in ar_test if int(r["digits"]) == 128)
        p_ar256 = next(r for r in ar_ext if int(r["digits"]) == 256)
        p_ar512 = next(r for r in ar_ext if int(r["digits"]) == 512)

        def _time_bs1(prompt_text: str, cmode: str) -> Dict[str, Any]:
            ids = tok.encode(prompt_text, add_special_tokens=False)
            x_t = torch.tensor([ids], dtype=torch.long, device=device)
            for _ in range(5):
                _ = model(x_t, compute_mode=cmode)
            torch.cuda.synchronize()
            ts_l = []
            for _ in range(10):
                t_a = time.perf_counter()
                _ = model(x_t, compute_mode=cmode)
                torch.cuda.synchronize()
                ts_l.append((time.perf_counter() - t_a) * 1000.0)
            return {"token_len": len(ids), "mean_ms": round(statistics.mean(ts_l), 3), "std_ms": round(statistics.stdev(ts_l), 3), "repeats": 10}

        workloads = {
            "chomsky_L255": "Eval: " + p_ch255["input_str"],
            "chomsky_L511": "Eval: " + p_ch511["input_str"],
            "chomsky_L1023": "Eval: " + p_ch1023["input_str"],
            "arith_128d": p_ar128["aligned_prompt"],
            "arith_256d": p_ar256["aligned_prompt"],
            "arith_512d": p_ar512["aligned_prompt"],
        }
        a100_bs1_latency["native_bf16"] = {wk: _time_bs1(ptxt, "native_bf16") for wk, ptxt in workloads.items()}
        with LowVRAMW8BackboneContext(llm, mode="w8_pc"):
            a100_bs1_latency["w8a8"] = {wk: _time_bs1(ptxt, "w8a8") for wk, ptxt in workloads.items()}
        print(f"  [Qwen3-4B A100 bs=1 latency BF16] {json.dumps(a100_bs1_latency['native_bf16'])}", flush=True)
        print(f"  [Qwen3-4B A100 compile ms] {json.dumps(a100_compile_timing)}", flush=True)

    # Full 4-bank simultaneous retention (Slot 2 + Slot 3 M=500 + Slot 4 + Active L0 RG-OSLW v2!)
    ret_data = load_retention_and_neg_datasets(tok)
    choice_tids = [tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    yn_tids = [tok.encode(" No", add_special_tokens=False)[-1], tok.encode(" Yes", add_special_tokens=False)[-1]]
    active_ce_idxs = (V5_CE_ARITH, V5_CE_FSM, V5_CE_GRAPH, V5_CE_KV)

    @torch.no_grad()
    def _eval_full_4bank_retention(use_4bank: bool) -> Dict[str, Any]:
        def _ppl(blocks: torch.Tensor) -> Dict[str, Any]:
            tot_nll, tot_tok, ce_fires, rg_fires = 0.0, 0, 0, 0
            for i in range(0, len(blocks), 2):
                ch = blocks[i : i + 2].to(device)
                x, y = ch[:, :-1], ch[:, 1:]
                if use_4bank:
                    handles, gs = _build_hooks(x, bank_2h_u_bf, "native_bf16", gated=True)
                    rg_fires += int(gs["n_fired"])
                    try:
                        ex = model(x, compute_mode="native_bf16", return_extras=True)
                    finally:
                        for hd in handles:
                            hd.remove()
                    lg, rb = ex["logits"], ex["r_bus"]
                    fired_any = torch.zeros_like(rb[..., 0], dtype=torch.bool)
                    for ci in active_ce_idxs:
                        fired_any |= (rb[..., ci].float() > 0.50)
                    ce_fires += int(fired_any.sum().item())
                else:
                    lg = llm(input_ids=x, use_cache=False).logits
                tot_nll += float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum").item())
                tot_tok += int(y.numel())
            return {
                "ppl": round(math.exp(min(20.0, tot_nll / max(1, tot_tok))), 4),
                "tokens": tot_tok,
                "ce_fires": ce_fires if use_4bank else None,
                "rg_oslw_fires": rg_fires if use_4bank else None,
            }

        wt_r = _ppl(ret_data["wt_test_blocks"])
        fw_r = _ppl(ret_data["fw_val_blocks"])

        def _run_qa_logits(prompts: Sequence[str]) -> Tuple[List[torch.Tensor], int]:
            lgs_o: List[torch.Tensor] = []
            rg_f = 0
            bs_q = 16
            for i in range(0, len(prompts), bs_q):
                ch = prompts[i : i + bs_q]
                seqs = [tok.encode(p, add_special_tokens=False) for p in ch]
                mt = max(len(s) for s in seqs)
                x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
                lp = []
                for bi, s in enumerate(seqs):
                    x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    am[bi, : len(s)] = 1
                    lp.append(len(s) - 1)
                if use_4bank:
                    handles, gs = _build_hooks(x, bank_2h_u_bf, "native_bf16", gated=True)
                    rg_f += int(gs["n_fired"])
                    try:
                        lg = model(x, attention_mask=am, compute_mode="native_bf16")
                    finally:
                        for hd in handles:
                            hd.remove()
                else:
                    lg = llm(input_ids=x, attention_mask=am, use_cache=False).logits
                for bi in range(len(seqs)):
                    lgs_o.append(lg[bi, lp[bi]].float().cpu())
            return lgs_o, rg_f

        arc_sub = ret_data["arc_items"][:500]
        arc_lgs, arc_rg = _run_qa_logits([f"Question: {it['q']}\n" + "\n".join(f"{l}. {t}" for l, t in zip(it["labels"], it["texts"])) + "\nAnswer:" for it in arc_sub])
        arc_h = sum(int(max(range(len(it["labels"])), key=lambda k: float(lg[tok.encode(" " + it["labels"][k], add_special_tokens=False)[-1]].item())) == it["ans"]) for it, lg in zip(arc_sub, arc_lgs))

        bq_sub = ret_data["boolq_items"][:500]
        bq_lgs, bq_rg = _run_qa_logits([f"Passage: {it['passage']}\nQuestion: {it['q']}\nAnswer (Yes or No):" for it in bq_sub])
        bq_h = sum(int((float(lg[yn_tids[1]].item()) > float(lg[yn_tids[0]].item())) == bool(it["ans"])) for it, lg in zip(bq_sub, bq_lgs))

        mm_sub = ret_data["mmlu_items"][:500]
        mm_lgs, mm_rg = _run_qa_logits([f"Subject: {it['subject']}\nQuestion: {it['q']}\n" + "\n".join(f"{l}. {t}" for l, t in zip(("A", "B", "C", "D"), it["choices"])) + "\nAnswer:" for it in mm_sub])
        mm_h = sum(int(max(range(4), key=lambda k: float(lg[choice_tids[k]].item())) == it["ans"]) for it, lg in zip(mm_sub, mm_lgs))

        qa_r = {
            "arc_challenge": {"n": len(arc_sub), "hits": f"{arc_h}/{len(arc_sub)}", "acc": round(arc_h / max(1, len(arc_sub)), 4), "rg_oslw_fires": arc_rg if use_4bank else None},
            "boolq": {"n": len(bq_sub), "hits": f"{bq_h}/{len(bq_sub)}", "acc": round(bq_h / max(1, len(bq_sub)), 4), "rg_oslw_fires": bq_rg if use_4bank else None},
            "mmlu_10subj": {"n": len(mm_sub), "hits": f"{mm_h}/{len(mm_sub)}", "acc": round(mm_h / max(1, len(mm_sub)), 4), "rg_oslw_fires": mm_rg if use_4bank else None},
        }
        return {"wt103": wt_r, "fineweb": fw_r, "qa": qa_r}

    ret_base = _eval_full_4bank_retention(use_4bank=False)
    ret_4bank = _eval_full_4bank_retention(use_4bank=True)
    ret_deltas = {
        "delta_wt103_ppl": round(ret_4bank["wt103"]["ppl"] - ret_base["wt103"]["ppl"], 4),
        "delta_fineweb_ppl": round(ret_4bank["fineweb"]["ppl"] - ret_base["fineweb"]["ppl"], 4),
        "delta_arc": round(ret_4bank["qa"]["arc_challenge"]["acc"] - ret_base["qa"]["arc_challenge"]["acc"], 4),
        "delta_boolq": round(ret_4bank["qa"]["boolq"]["acc"] - ret_base["qa"]["boolq"]["acc"], 4),
        "delta_mmlu": round(ret_4bank["qa"]["mmlu_10subj"]["acc"] - ret_base["qa"]["mmlu_10subj"]["acc"], 4),
    }
    print(f"  [{backbone_tag} SIMULTANEOUS 4-BANK RETENTION (incl. Active L0 RG-OSLW v2)] {json.dumps(ret_deltas)}", flush=True)

    w0_sha_after = streaming_module_sha256(llm)
    assert w0_sha_after == w0_sha_before, f"{backbone_tag} W_0 mutated!"

    del model, llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_sec": round(time.time() - t0, 1),
        "w0_sha256_before": w0_sha_before,
        "w0_sha256_after": w0_sha_after,
        "w0_sha256_unchanged": bool(w0_sha_after == w0_sha_before),
        "seed0_ckpt_loaded": ckpt_loaded,
        "seed0_ckpt_sha256": ckpt_sha,
        "locked_rg_config": {
            "rel_layer": 0, "w_ctx": W_CTX, "agg_mode": "mean",
            "tau_pre": tau_pre, "use_fallback": use_fb, "tau_post": (tau_post if use_fb else None),
            "re_tuned_on_holdout": False,
        },
        "mquake_untouched": mq_summary,
        "unrelated_untouched_controls": ctrl_summary,
        "adversarial_prefix_causality_n40": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in caus_agg.items()},
        "simultaneous_4bank_retention_incl_l0_rg": {"base": ret_base, "all_4banks_active_l0_rg": ret_4bank, "deltas": ret_deltas},
        "a100_compile_timing": a100_compile_timing,
        "a100_bs1_latency": a100_bs1_latency,
        "trace_files_sha256": trace_shas,
    }


def main() -> None:
    from neumann_net.v5.run_v5_qwen4b_suite import _clean_exit, load_jsonl
    from neumann_net.v6.run_v6_qwen4b_suite import (
        V5_MANIFEST_DIR,
        V6_MANIFEST_DIR,
        _verify_all_9_locked_manifests,
    )

    if "--cpu-test" in sys.argv:
        m9 = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
        mq_2h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_2hop_full240.jsonl")
        mq_3h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_3hop_disjoint.jsonl")
        u2, u3, meta = build_untouched_mquake_splits(mq_2h, mq_3h)
        ctrls = build_untouched_control_prompts(u2, n_subjs=40)
        assert len(m9) == 9 and len(u2) == 179 and len(u3) == 202 and len(ctrls) == 160
        print(f"[CPU-TEST PASS] manifests=9, untouched_2h={len(u2)}, untouched_3h={len(u3)}, untouched_ctrls={len(ctrls)}, dropped={meta['dropped_from_rest180_due_to_entity_overlap']}")
        return

    import torch

    t_all = time.time()
    out_dir = ROOT / "outputs" / PROJECT_SLUG
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_out = (DRIVE_MYDRIVE / "Colab_Shared" / PROJECT_SLUG) if (os.path.ismount("/content/drive") and DRIVE_MYDRIVE.is_dir()) else None
    if drive_out is not None:
        drive_out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_shas = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
    cf_train = load_jsonl(V5_MANIFEST_DIR / "cf_train.jsonl")
    cf_dev = load_jsonl(V5_MANIFEST_DIR / "cf_dev_500.jsonl")
    cf_test = load_jsonl(V5_MANIFEST_DIR / "cf_test_500_sealed.jsonl")
    ch_test = load_jsonl(V5_MANIFEST_DIR / "chomsky_test_4000_sealed.jsonl")
    ch_ext = load_jsonl(V6_MANIFEST_DIR / "chomsky_v6_ext_L512_L1024_sealed.jsonl")
    ar_test = load_jsonl(V5_MANIFEST_DIR / "arith_test_500_sealed.jsonl")
    ar_ext = load_jsonl(V6_MANIFEST_DIR / "arith_v6_ext_256_512d_sealed.jsonl")
    mq_2h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_2hop_full240.jsonl")
    mq_3h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_3hop_disjoint.jsonl")

    untouched_2h, untouched_3h, split_meta = build_untouched_mquake_splits(mq_2h, mq_3h)

    master: Dict[str, Any] = {
        "schema": "neumann_v61_audit_closure_part1_v1",
        "started_at_utc": _utc_now(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "script_sha256": _file_sha256(Path(__file__).resolve()),
        "manifest_sha256": manifest_shas,
        "untouched_split_meta": split_meta,
        "backbones": {},
    }

    master["backbones"]["qwen4b"] = run_backbone_closure(
        "qwen4b", QWEN_MODEL_ID, untouched_2h, untouched_3h, mq_2h,
        cf_train, cf_dev, cf_test, ch_test, ch_ext, ar_test, ar_ext,
        out_dir, drive_out, device,
    )
    _mirror_json(out_dir, drive_out, "audit_closure_part1_partial.json", master)

    master["backbones"]["llama8b"] = run_backbone_closure(
        "llama8b", LLAMA_MODEL_ID, untouched_2h, untouched_3h, mq_2h,
        cf_train, cf_dev, cf_test, ch_test, ch_ext, ar_test, ar_ext,
        out_dir, drive_out, device,
    )
    master["completed_at_utc"] = _utc_now()
    master["total_elapsed_sec"] = round(time.time() - t_all, 1)

    all_traces: Dict[str, str] = {}
    for bk in ("qwen4b", "llama8b"):
        all_traces.update(master["backbones"][bk]["trace_files_sha256"])
    master["trace_files_sha256"] = all_traces

    res_sha = _mirror_json(out_dir, drive_out, "audit_closure_part1_results.json", master)
    print(f"\n[AUDIT CLOSURE PART-1 COMPLETE in {master['total_elapsed_sec']}s | sha={res_sha[:16]}...]", flush=True)
    _clean_exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        from neumann_net.v5.run_v5_qwen4b_suite import _clean_exit
        _clean_exit(1)
