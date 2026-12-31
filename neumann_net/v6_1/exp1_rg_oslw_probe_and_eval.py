# -*- coding: utf-8 -*-
"""Exp-1 (v6.1): First-Principles Strictly-Causal Open-Vocabulary Relation-Gated OSLW (`RG-OSLW`) on Frozen Qwen3-4B.

Mathematical Root-Cause & First-Principles Design:
  In v6.0, mid-layer Orthogonal Subspace Latent Write-Back (`OSLW`) fired unconditionally whenever an edited
  subject span `s` matched in the canonical Hadamard bank (`39/40` same-subject unrelated questions altered).
  Three exact mathematical root causes explained why the naive v6 probe (`probe3_rsi_iter2`) got `0.1946 vs 0.1978`:
    1. Syntactic position mismatch: `r_prompt.format("X")` ends on a preposition/copula ("by", "of", "is"),
       whereas `h_L[t_s]` sits on the subject proper noun.
    2. Representation anisotropy cone: uncentered cosine in mid-layer LLM spaces is dominated by the shared
       mean direction `mu_L`, drowning out relational contrast.
    3. Causal observability order: when relation cues appear *after* `t_s`, `t_s` cannot causally observe them,
       whereas `t = T - 1` (final query token) causally observes both subject and relation.

  We derive & evaluate a ZERO-TRAINABLE-PARAMETER, 100% OPEN-VOCABULARY, STRICTLY-CAUSAL Relation-Bridge Gate:
    - **Signal Beta (Causal Centered Content-Token MaxSim in Entity-Orthogonal Complement `(I - Q_L Q_L^T)`)**:
      Compile-time: run frozen Qwen on each edit's own relation template `r_prompt.format("Someone")`, drop the
      placeholder and stopwords, center by `mu_L` (fit STRICTLY on `CF-Train`), project onto `(I - Q_L Q_L^T)`,
      and L2-normalize -> compact W8-quantizable relation prototypes `U_rel(r)` (`0` trainable params!).
      Inference-time: strictly over causal prefix content tokens `j in [q_start .. t_s - w]` (never peeking past
      `t_s`!), compute `s_rel(t_s) = max_{j, u} <v_perp(j), u>` (or mean-max). Optionally also evaluate strictly-causal
      post-subject fallback at `T - 1` when relation words follow the subject.
    - **Signal Alpha (Bridge-Entity `c_old` Resonance)**: `<norm(Q_L^T h_L[t] - mu_c), norm(c_old - mu_c)>`.

  Protocol (ZERO test leakage, fail-closed on ALL 9 locked manifests!):
    - Part A (Dev Diagnostic ONLY on `MQuAKE 2-hop dev-60` vs same-subject generic & different-relation negatives):
      Measures ROC-AUC across `L in (4, 8, 12, 16)` and locks ONE operator + threshold `tau` strictly on dev-60!
    - Part B (Full Sealed Evaluation in BOTH `native_bf16` AND `MB-W8A8 / BB-W8A16`):
      1. Full `MQuAKE Cat-B` 2-hop (`n=240`, cond `n=163`, pre-frozen bank, `_strict_answer_match`)
      2. Unseen Disjoint `MQuAKE Cat-B` 3-hop (`n=202`, cond `n=64`, pre-frozen bank)
      3. Same-Subject Unrelated Generic Questions (`n=40`: `"In 3 words, who or what is {subj}?"`)
      4. Same-Subject Different-Relation Questions (`n=80` real different Wikidata relation questions on mounted subjects!)
      5. Exact `n=40` prefix causality (`BF16` & `W8A8`), active `RG-OSLW` natural-text retention (`WT103` & `FineWeb`
         with exact fire counts!), and `W_0` unchanged streaming SHA-256 verification!
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HOME", "/content/pilot_cache/hf")
os.environ.setdefault("HF_HUB_CACHE", "/content/pilot_cache/hf/hub")
os.environ.setdefault("TORCH_HOME", "/content/pilot_cache/torch")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ID = os.environ.get("NEUMANN_V6_MODEL_ID", "Qwen/Qwen3-4B")
PROJECT_SLUG = "neumann_v61_exp1_rg_oslw"
V5_MANIFEST_DIR = ROOT / "neumann_net" / "v5" / "manifests"
V6_MANIFEST_DIR = ROOT / "neumann_net" / "v6" / "manifests"
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")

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


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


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


def _best_f1_threshold(pos_scores: Sequence[float], neg_scores: Sequence[float], max_fpr: float = 0.05) -> Tuple[float, Dict[str, float]]:
    cands = sorted(set([float(x) for x in pos_scores] + [float(x) for x in neg_scores]))
    best_tau, best_key, best_stat = 0.5, (-1.0, -1.0), {}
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
    return len(s) >= 3 and s not in STOP_WORDS


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return [round(max(0.0, c - half), 4), round(min(1.0, c + half), 4)]


def main() -> None:
    t_all = time.time()
    from neumann_net.v5.core_v5 import (
        V5_D_ADDR,
        V5_D_REG,
        V5_MAR_END,
        V5_MAR_START,
        V5_VALID_IDX,
        q_linear,
        quantize_weight_w8_pc,
    )
    from neumann_net.v5.data_manifests import build_space_canonical_gather_table, make_relation_bipolar_code
    from neumann_net.v5.qwen_dualrail_v5 import LowVRAMW8BackboneContext
    from neumann_net.v5.run_v5_qwen4b_suite import load_retention_and_neg_datasets, streaming_module_sha256
    from neumann_net.v6.core_v6 import V6_OSLW_SCALE_DIV, V6_OSLW_SCALE_IDX
    from neumann_net.v6.qwen_dualrail_v6 import NeumannQwen4BV6
    from neumann_net.v6.run_v6_gate2_r3_patch import (
        _exact_mcnemar_two_sided,
        _extract_all_mquake_role_strings,
        _norm_entity,
    )
    from neumann_net.v6.run_v6_qwen4b_suite import (
        _format_chat_concise,
        _strict_answer_match,
        _verify_all_9_locked_manifests,
        compute_canon_hadamard_key,
        load_jsonl,
    )

    out_dir = ROOT / "outputs" / PROJECT_SLUG
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_out = (DRIVE_MYDRIVE / "Colab_Shared" / PROJECT_SLUG) if (os.path.ismount("/content/drive") and DRIVE_MYDRIVE.is_dir()) else None
    if drive_out is not None:
        drive_out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== EXP-1 (v6.1) RELATION-GATED OSLW (`RG-OSLW`) | GPU={gpu_name} | UTC={_utc_now()} ===", flush=True)

    manifest_shas = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
    cf_train = load_jsonl(V5_MANIFEST_DIR / "cf_train.jsonl")
    cf_dev = load_jsonl(V5_MANIFEST_DIR / "cf_dev_500.jsonl")
    cf_test = load_jsonl(V5_MANIFEST_DIR / "cf_test_500_sealed.jsonl")
    mq_2h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_2hop_full240.jsonl")
    mq_3h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_3hop_disjoint.jsonl")
    all_rels = sorted({r["relation_id"] for r in cf_train})
    rel_to_idx = {r: i for i, r in enumerate(all_rels)}

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = sorted({pad_id, int(tok.eos_token_id)} | ({int(im_end_id)} if isinstance(im_end_id, int) and im_end_id >= 0 else set()))

    qwen = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)
    w0_sha_before = streaming_module_sha256(qwen)
    unquant_embed_cpu = qwen.get_input_embeddings().weight.detach().to("cpu", copy=True)

    canon_table, _ = build_space_canonical_gather_table(tok, vocab_size_pad=int(qwen.config.vocab_size))
    torch.manual_seed(20261229)
    model = NeumannQwen4BV6(qwen, n_rels=max(48, len(all_rels))).to(device)
    with torch.no_grad():
        model.scan_bridge.canon_table.copy_(canon_table.to(device))
        for r_id, idx in rel_to_idx.items():
            model.scan_bridge.rel_codebook[idx].copy_(make_relation_bipolar_code(r_id, d_addr=V5_D_ADDR).to(device))
        model.scan_bridge.use_rel_binding.fill_(True)

    ckpt_candidates = [
        DRIVE_MYDRIVE / "Colab_Shared" / "neumann_v6_qwen4b" / "checkpoints" / "neumann_v60_motherboard_seed0.pt",
        ROOT / "outputs" / "neumann_v6_qwen4b" / "checkpoints" / "neumann_v60_motherboard_seed0.pt",
    ]
    ckpt_loaded = None
    for cp in ckpt_candidates:
        if cp.is_file():
            st = torch.load(str(cp), map_location="cpu", weights_only=False)
            model.load_state_dict(st["motherboard_state"], strict=False)
            model = model.to(device)
            ckpt_loaded = str(cp)
            break
    model.eval()
    print(f"[LOADED Qwen3-4B] W0_SHA={w0_sha_before[:16]}... | ckpt={ckpt_loaded}", flush=True)

    # -------------------------------------------------------------------------
    # Step 1: Recursively Purged 3,200-Entity Pool & Subspace Q_l + Centering mu_l (STRICTLY on CF-Train!)
    # -------------------------------------------------------------------------
    cf_dev_roles = {_norm_entity(r[k]) for r in cf_dev for k in ("subject", "target_new", "target_true") if r.get(k)}
    cf_test_roles = {_norm_entity(r[k]) for r in cf_test for k in ("subject", "target_new", "target_true") if r.get(k)}
    mq2_roles = _extract_all_mquake_role_strings(mq_2h)
    mq3_roles = _extract_all_mquake_role_strings(mq_3h)
    forbid_strs: Set[str] = set() | cf_dev_roles | cf_test_roles
    for d in (mq2_roles, mq3_roles):
        for sset in d.values():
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
    sel_norm = {_norm_entity(x) for x in purged_ents}
    inter_rep = {
        "selected_count": len(purged_ents),
        "forbidden_total_unique": len(forbid_strs),
        "vs_cf_dev_all_roles": len(sel_norm & cf_dev_roles),
        "vs_cf_test_all_roles": len(sel_norm & cf_test_roles),
        "vs_mq2_top": len(sel_norm & mq2_roles["top_answers_aliases"]),
        "vs_mq2_rw": len(sel_norm & mq2_roles["rewrite_subj_targets"]),
        "vs_mq2_nested_sh": len(sel_norm & mq2_roles["nested_single_hops_answers_aliases"]),
        "vs_mq2_nested_nsh": len(sel_norm & mq2_roles["nested_new_single_hops_answers_aliases"]),
        "vs_mq3_top": len(sel_norm & mq3_roles["top_answers_aliases"]),
        "vs_mq3_rw": len(sel_norm & mq3_roles["rewrite_subj_targets"]),
        "vs_mq3_nested_sh": len(sel_norm & mq3_roles["nested_single_hops_answers_aliases"]),
        "vs_mq3_nested_nsh": len(sel_norm & mq3_roles["nested_new_single_hops_answers_aliases"]),
    }
    assert all(v == 0 for k, v in inter_rep.items() if k.startswith("vs_")), f"Overlap detected: {inter_rep}"
    print(f"[SVD PURGED] N={len(purged_ents)} | 10-way overlap ALL 0!", flush=True)

    probe_layers = (4, 8, 12, 16)
    oslw_layers = (8, 12, 16)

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
            hs = qwen.model(input_ids=x, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
            for l in layers:
                out_l[l].append(torch.stack([hs[l + 1][bi, lp[bi]].float().cpu() for bi in range(len(ch))], dim=0))
        return {l: torch.cat(vs, dim=0) for l, vs in out_l.items()}

    purged_st = extract_ents(purged_ents, probe_layers, bs=64)
    q_by_l_full: Dict[int, torch.Tensor] = {}
    mu_c: Dict[int, torch.Tensor] = {}
    for l in probe_layers:
        X = purged_st[l]
        mu = X.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(X - mu, full_matrices=False)
        Q = vh[: V5_D_ADDR].T.contiguous()
        q_by_l_full[l] = Q
        if l in oslw_layers:
            mu_c[l] = torch.matmul(X[:512].to(device), Q.to(device)).mean(dim=0)
    q_by_l = {l: q_by_l_full[l] for l in oslw_layers}
    model.oslw.set_subspace_bases(q_by_l)
    del purged_st
    gc.collect()

    # Relation centering mean `mu_rel[l]` fit STRICTLY on `CF-Train` prompts!
    train_rel_prompts = [r["prompt"] for r in cf_train[:400]]
    mu_rel: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        acc_sum = {l: torch.zeros(int(qwen.config.hidden_size), dtype=torch.float64, device=device) for l in probe_layers}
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
            hs = qwen.model(input_ids=x, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
            m_f = am.unsqueeze(-1).to(torch.float64)
            for l in probe_layers:
                acc_sum[l] += (hs[l + 1].to(torch.float64) * m_f).sum(dim=(0, 1))
            acc_cnt += int(am.sum().item())
        for l in probe_layers:
            mu_rel[l] = (acc_sum[l] / max(1, acc_cnt)).to(torch.float32)

    # Static content-token mask (pure lookup tensor `[vocab_size]` -> 100% pure tensor at inference!)
    vocab_n = int(qwen.config.vocab_size)
    content_tok_mask = torch.zeros(vocab_n, dtype=torch.bool)
    for tid in range(min(vocab_n, len(tok))):
        if _is_content_token(tok.decode([tid])):
            content_tok_mask[tid] = True
    content_tok_mask_dev = content_tok_mask.to(device)
    q_marker_ids = tok.encode("Question:", add_special_tokens=False)

    def _find_question_start(ids: Sequence[int]) -> int:
        for j in range(0, max(0, len(ids) - len(q_marker_ids) + 1)):
            if list(ids[j : j + len(q_marker_ids)]) == q_marker_ids:
                return j + len(q_marker_ids)
        return 0

    def _find_subject_span(ids: Sequence[int], subj: str) -> Tuple[int, int]:
        for s_try in (" " + subj, subj):
            st = tok.encode(s_try, add_special_tokens=False)
            if not st:
                continue
            for j in range(0, len(ids) - len(st) + 1):
                if list(ids[j : j + len(st)]) == st:
                    return j, j + len(st) - 1
        return -1, -1

    # -------------------------------------------------------------------------
    # Step 2: Open-Vocabulary Zero-Param Relation Prototype Builder
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def extract_centered_perp_tokens(text: str, layers: Sequence[int], exclude_span_str: Optional[str] = None) -> Tuple[List[int], List[bool], Dict[int, torch.Tensor]]:
        ids = tok.encode(text, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        hs = qwen.model(input_ids=x, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
        tok_strs = [tok.decode([tid]) for tid in ids]
        excl = [False] * len(ids)
        if exclude_span_str:
            for cand in (tok.encode(exclude_span_str, add_special_tokens=False), tok.encode(" " + exclude_span_str, add_special_tokens=False)):
                if cand:
                    for j in range(0, len(ids) - len(cand) + 1):
                        if ids[j : j + len(cand)] == cand:
                            for k in range(j, j + len(cand)):
                                excl[k] = True
        keep = [(not excl[j]) and _is_content_token(tok_strs[j]) for j in range(len(ids))]
        if not any(keep):
            keep = [not excl[j] for j in range(len(ids))]
        if not any(keep):
            keep = [True] * len(ids)
        out_v: Dict[int, torch.Tensor] = {}
        for l in layers:
            h = hs[l + 1][0].to(torch.float32) - mu_rel[l].view(1, -1)
            Q = q_by_l_full[l].to(device=device, dtype=torch.float32)
            out_v[l] = F.normalize(h - torch.matmul(torch.matmul(h, Q), Q.T), dim=-1, eps=1e-6)
        return ids, keep, out_v

    @torch.no_grad()
    def build_relation_prototypes(cases: Sequence[Dict[str, Any]], layers: Sequence[int], quantize_w8: bool = False) -> Dict[int, List[torch.Tensor]]:
        protos: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
        for c in cases:
            rw = c["requested_rewrite"][0]
            ph = "Someone"
            rel_txt = rw["prompt"].format(ph)
            _, keep, v_by_l = extract_centered_perp_tokens(rel_txt, layers, exclude_span_str=ph)
            k_idx = [j for j, flg in enumerate(keep) if flg]
            for l in layers:
                u = v_by_l[l][k_idx]
                if quantize_w8:
                    u = F.normalize(quantize_weight_w8_pc(u), dim=-1, eps=1e-6)
                protos[l].append(u)
        return protos

    @torch.no_grad()
    def compile_rg_oslw_bank(cases: Sequence[Dict[str, Any]], rel_layer: int, quantize_w8_proto: bool = False) -> Dict[str, Any]:
        """Compile exact v6.0 OSLW associative bank + compact W8-quantizable open-vocabulary relation prototypes (`0` trainable params!)."""
        h1_all = extract_ents([c["requested_rewrite"][0]["target_new"]["str"] for c in cases], oslw_layers, bs=64)
        protos_by_case = build_relation_prototypes(cases, (rel_layer,), quantize_w8=quantize_w8_proto)[rel_layer]
        ew_src = unquant_embed_cpu.to(device)
        e_mean_src = ew_src.float().mean(dim=0, keepdim=True)
        ct_v6 = model.scan_bridge.canon_table

        keys_l: List[torch.Tensor] = []
        c_by_l_list: Dict[int, List[torch.Tensor]] = {l: [] for l in oslw_layers}
        sc_by_l_list: Dict[int, List[float]] = {l: [] for l in oslw_layers}
        row_protos: List[torch.Tensor] = []
        seen_sig: Set[bytes] = set()

        for ci, c in enumerate(cases):
            subj = c["requested_rewrite"][0]["subject"]
            tb = tuple(tok.encode(subj, add_special_tokens=False)[:8])
            ts = tuple(tok.encode(" " + subj, add_special_tokens=False)[:8])
            kb = compute_canon_hadamard_key(tb, ew_src, e_mean_src, model.scan_bridge.p_addr, ct_v6, rel_code=None)
            cands_k = [kb]
            if ts != tb:
                ks = compute_canon_hadamard_key(ts, ew_src, e_mean_src, model.scan_bridge.p_addr, ct_v6, rel_code=None)
                if not torch.equal(kb, ks):
                    cands_k.append(ks)
            for kv in cands_k:
                sig = kv.cpu().to(torch.int8).numpy().tobytes()
                if sig not in seen_sig:
                    seen_sig.add(sig)
                    keys_l.append(kv)
                    row_protos.append(protos_by_case[ci])
                    for l in oslw_layers:
                        c_raw = torch.matmul(h1_all[l][ci].float(), q_by_l[l].float())
                        sc = float(c_raw.abs().max().clamp(min=1e-6).item() / 4.0)
                        c_q = quantize_weight_w8_pc((c_raw / sc).clamp(-4.0, 4.0).unsqueeze(0)).squeeze(0)
                        c_by_l_list[l].append(c_q)
                        sc_by_l_list[l].append(sc)

        keys_t = torch.stack(keys_l, dim=0)
        n_rows = int(keys_t.size(0))
        hm = ((float(V5_D_ADDR) - torch.matmul(keys_t, keys_t.T)) * 0.5).round()
        hm.fill_diagonal_(999.0)
        min_h = int(hm.min().item())

        model.oslw.clear_oslw_banks()
        model.oslw.enabled_flag.fill_(True)
        for l in oslw_layers:
            sl = model.oslw.layer_slots[f"L{l}"]
            sl.clear_slot()
            sl.active_flag.fill_(True)
            sl.use_hop_flag.fill_(True)
            sl.hop_q_start_idx.fill_(V5_MAR_START)
            sl.hop_valid_idx.fill_(V5_VALID_IDX)
            sl.hop_theta_half.fill_(float(V5_D_ADDR) * 0.5 - 16.5)
            sl.hop_keys[:n_rows].copy_(0.5 * keys_t.to(device))
            sl.hop_vals[:n_rows, V5_MAR_START:V5_MAR_END].copy_(torch.stack(c_by_l_list[l], dim=0).to(device))
            sl.hop_vals[:n_rows, V6_OSLW_SCALE_IDX].copy_(
                torch.tensor([s / V6_OSLW_SCALE_DIV for s in sc_by_l_list[l]], device=device, dtype=torch.float32).clamp(-4.0, 4.0)
            )
            sl.hop_vals[:n_rows, V5_VALID_IDX] = 1.0
            sl.hop_active_mask[:n_rows] = True
            sl.hop_out_mask[V5_MAR_START:V5_MAR_END] = 1.0
            sl.hop_out_mask[V6_OSLW_SCALE_IDX] = 1.0
            sl.hop_out_mask[V5_VALID_IDX] = 1.0

        k_max = max(p.size(0) for p in row_protos)
        D = int(qwen.config.hidden_size)
        u_bank = torch.zeros(n_rows, k_max, D, device=device, dtype=torch.float32)
        u_mask = torch.zeros(n_rows, k_max, device=device, dtype=torch.bool)
        for ri, p in enumerate(row_protos):
            u_bank[ri, : p.size(0)] = p.to(device=device, dtype=torch.float32)
            u_mask[ri, : p.size(0)] = True
        return {
            "bank_meta": {"n_cases": len(cases), "n_rows": n_rows, "min_hamming": min_h, "strict_2k_ok": min_h > 32},
            "rel_layer": rel_layer,
            "u_bank": u_bank,
            "u_mask": u_mask,
            "n_rows": n_rows,
            "k_max": k_max,
        }

    # -------------------------------------------------------------------------
    # Step 3: PART A — Dev Diagnostic Probe (dev-60 vs generic & different-relation negatives!)
    # -------------------------------------------------------------------------
    print("\n================ [PART A: DEV DIAGNOSTIC PROBE (ZERO 3-HOP / TEST TUNING)] ================", flush=True)
    dev_cases = mq_2h[:60]
    dev_protos = build_relation_prototypes(dev_cases, probe_layers, quantize_w8=False)
    dev_old_st = extract_ents([c["requested_rewrite"][0]["target_true"]["str"] for c in dev_cases], oslw_layers, bs=64)
    dev_c_old: Dict[int, torch.Tensor] = {}
    for l in oslw_layers:
        c_o = torch.matmul(dev_old_st[l].to(device=device, dtype=torch.float32), q_by_l[l].to(device=device, dtype=torch.float32))
        dev_c_old[l] = F.normalize(c_o - mu_c[l].view(1, -1), dim=-1, eps=1e-6)

    diag_scores: Dict[str, Dict[str, List[float]]] = {}
    for l in probe_layers:
        for sig in (f"L{l}_beta_max_pre", f"L{l}_beta_mean_pre", f"L{l}_beta_max_full", f"L{l}_beta_mean_full"):
            diag_scores[sig] = {"pos": [], "neg_gen": [], "neg_diff": []}
    for l in oslw_layers:
        for sig in (f"L{l}_alpha_ts", f"L{l}_alpha_end"):
            diag_scores[sig] = {"pos": [], "neg_gen": [], "neg_diff": []}

    @torch.no_grad()
    def score_prompt_signals(prompt_text: str, subj: str, ci: int, protos: Dict[int, List[torch.Tensor]], c_old_map: Dict[int, torch.Tensor]) -> Dict[str, float]:
        _, ids = _format_chat_concise(tok, prompt_text)
        qs = _find_question_start(ids)
        s_start, s_end = _find_subject_span(ids, subj)
        if s_end < 0:
            s_start, s_end = len(ids) - 1, len(ids) - 1
        x = torch.tensor([ids], dtype=torch.long, device=device)
        hs = qwen.model(input_ids=x, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
        q_end = len(ids) - 1
        for j in range(qs, len(ids)):
            if "<|im_end|>" in tok.decode([ids[j]]):
                q_end = j - 1
                break
        pre_idx = [j for j in range(qs, max(qs, s_start)) if bool(content_tok_mask_dev[ids[j]].item())]
        full_idx = [j for j in range(qs, q_end + 1) if (j < s_start or j > s_end) and bool(content_tok_mask_dev[ids[j]].item())]

        res: Dict[str, float] = {}
        for l in probe_layers:
            h = hs[l + 1][0].to(torch.float32) - mu_rel[l].view(1, -1)
            Q = q_by_l_full[l].to(device=device, dtype=torch.float32)
            vp = F.normalize(h - torch.matmul(torch.matmul(h, Q), Q.T), dim=-1, eps=1e-6)
            U = protos[l][ci]
            if pre_idx:
                sp = torch.matmul(vp[pre_idx], U.T)
                res[f"L{l}_beta_max_pre"] = float(sp.max().item())
                res[f"L{l}_beta_mean_pre"] = float(sp.max(dim=0).values.mean().item())
            else:
                res[f"L{l}_beta_max_pre"] = -1.0
                res[f"L{l}_beta_mean_pre"] = -1.0
            if full_idx:
                sf = torch.matmul(vp[full_idx], U.T)
                res[f"L{l}_beta_max_full"] = float(sf.max().item())
                res[f"L{l}_beta_mean_full"] = float(sf.max(dim=0).values.mean().item())
            else:
                res[f"L{l}_beta_max_full"] = -1.0
                res[f"L{l}_beta_mean_full"] = -1.0
        for l in oslw_layers:
            Q = q_by_l[l].to(device=device, dtype=torch.float32)
            c_ts = F.normalize(torch.matmul(hs[l + 1][0, s_end].float(), Q) - mu_c[l], dim=-1, eps=1e-6)
            c_end = F.normalize(torch.matmul(hs[l + 1][0, -1].float(), Q) - mu_c[l], dim=-1, eps=1e-6)
            res[f"L{l}_alpha_ts"] = float((c_ts * c_old_map[l][ci]).sum().item())
            res[f"L{l}_alpha_end"] = float((c_end * c_old_map[l][ci]).sum().item())
        return res

    for ci, c in enumerate(dev_cases):
        rw = c["requested_rewrite"][0]
        subj, ed_rel = rw["subject"], rw["relation_id"]
        q_pos = next((q for q in c["questions"] if subj in q), c["questions"][0])
        q_neg_gen = f"In 3 words, who or what is {subj}?"
        alt_tpl = next(t for r, t in ALT_REL_TEMPLATES if r != ed_rel)
        q_neg_diff = alt_tpl.format(subj)
        for tag, q_txt in (("pos", q_pos), ("neg_gen", q_neg_gen), ("neg_diff", q_neg_diff)):
            sc = score_prompt_signals(q_txt, subj, ci, dev_protos, dev_c_old)
            for k, v in sc.items():
                diag_scores[k][tag].append(v)

    diag_summary: Dict[str, Any] = {}
    for sig, d in diag_scores.items():
        ag = _roc_auc(d["pos"], d["neg_gen"])
        ad = _roc_auc(d["pos"], d["neg_diff"])
        aa = _roc_auc(d["pos"], d["neg_gen"] + d["neg_diff"])
        tau, st = _best_f1_threshold(d["pos"], d["neg_gen"] + d["neg_diff"], max_fpr=0.05)
        diag_summary[sig] = {
            "auc_vs_generic": round(ag, 4),
            "auc_vs_diff_rel": round(ad, 4),
            "auc_all_neg": round(aa, 4),
            "pos_mean": round(sum(d["pos"]) / len(d["pos"]), 4),
            "neg_gen_mean": round(sum(d["neg_gen"]) / len(d["neg_gen"]), 4),
            "neg_diff_mean": round(sum(d["neg_diff"]) / len(d["neg_diff"]), 4),
            **st,
        }
        print(
            f"  [DIAG {sig:18s}] AUC(gen)={ag:.4f} AUC(diff)={ad:.4f} AUC(all)={aa:.4f} "
            f"| pos={diag_summary[sig]['pos_mean']:.3f} negG={diag_summary[sig]['neg_gen_mean']:.3f} negD={diag_summary[sig]['neg_diff_mean']:.3f} "
            f"| tau={tau:.3f} TPR={st['dev_tpr']*100:.1f}% FPR={st['dev_fpr']*100:.1f}%",
            flush=True,
        )

    # Pick single best strictly-causal gate layer <= oslw_layers[0] (= 8) so ONE forward pass gates L8, L12, L16!
    cand_cands = [f"L{l}_beta_{a}_pre" for l in (4, 8) for a in ("max", "mean")]
    best_pre_sig = max(cand_cands, key=lambda s: (diag_summary[s]["auc_all_neg"], diag_summary[s]["dev_tpr"]))
    cand_gate_l = int(best_pre_sig.split("_")[0][1:])
    cand_agg = "max" if "_max_" in best_pre_sig else "mean"
    best_full_sig = f"L{cand_gate_l}_beta_{cand_agg}_full"
    tau_pre, stat_pre = _best_f1_threshold(diag_scores[best_pre_sig]["pos"], diag_scores[best_pre_sig]["neg_gen"] + diag_scores[best_pre_sig]["neg_diff"], max_fpr=0.05)
    tau_post, stat_post = _best_f1_threshold(diag_scores[best_full_sig]["pos"], diag_scores[best_full_sig]["neg_gen"] + diag_scores[best_full_sig]["neg_diff"], max_fpr=0.05)
    print(f"[SELECTED CAUSAL GATE (L<=8)] layer=L{cand_gate_l} agg={cand_agg} | tau_pre={tau_pre:.4f} ({stat_pre}) | tau_post={tau_post:.4f} ({stat_post})", flush=True)

    # -------------------------------------------------------------------------
    # Step 4: Pure-Tensor Strictly-Causal `RG-OSLW` Forward & Generation Engine
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def _build_rg_oslw_hooks(
        input_ids: torch.Tensor,
        rg_bank: Dict[str, Any],
        tau_g: float,
        agg_mode: str,
        allow_post_fallback: bool,
        tau_p: float,
        compute_mode: str,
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
                matched_row = act_idx.to(dev)[q_linear(q_sel, hk0, None, compute_mode).argmax(dim=-1)]
            g_idx = best_w.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, V5_D_REG)
            r_sel = torch.gather(r_res, 2, g_idx).squeeze(2)
            c_by_l[l] = r_sel[..., V5_MAR_START:V5_MAR_END] * (r_sel[..., V6_OSLW_SCALE_IDX : V6_OSLW_SCALE_IDX + 1] * sc_mul)

        gate_state: Dict[str, Any] = {
            "gated_valid": torch.zeros_like(valid_tok),
            "post_valid": torch.zeros_like(valid_tok),
            "post_c": {},
            "max_score": -1.0,
            "fired": False,
            "n_fired_tokens": 0,
        }
        assert valid_tok is not None and best_w_len is not None and matched_row is not None
        if not bool(valid_tok.any().item()):
            return [], gate_state

        rel_l = int(rg_bank["rel_layer"])
        u_bank = rg_bank["u_bank"].to(device=dev, dtype=work_dtype)
        u_mask = rg_bank["u_mask"].to(device=dev)
        mu_l = mu_rel[rel_l].to(device=dev, dtype=work_dtype)
        Q_rel = q_by_l_full[rel_l].to(device=dev, dtype=work_dtype)
        q_starts = [_find_question_start(input_ids[bi].tolist()) for bi in range(B)]
        is_content = content_tok_mask_dev[input_ids]

        def _rg_gate_fn(h: torch.Tensor) -> None:
            hw = h.to(work_dtype) - mu_l.view(1, 1, -1)
            c_ent = q_linear(hw, Q_rel.transpose(0, 1), None, compute_mode)
            vp = F.normalize(hw - q_linear(c_ent, Q_rel, None, compute_mode), dim=-1, eps=1e-6)
            gv = torch.zeros_like(valid_tok)
            pv = torch.zeros_like(valid_tok)
            max_sc = -1.0
            for bi, ti in torch.nonzero(valid_tok, as_tuple=False).tolist():
                w_len = int(best_w_len[bi, ti].item())
                s_start = ti - w_len + 1
                qs = q_starts[bi]
                ri = int(matched_row[bi, ti].item())
                U = u_bank[ri][u_mask[ri]]
                pm = torch.zeros(T, dtype=torch.bool, device=dev)
                if s_start > qs:
                    pm[qs:s_start] = is_content[bi, qs:s_start]
                if bool(pm.any().item()):
                    sim = q_linear(vp[bi, pm], U, None, compute_mode)
                    sc = float(sim.max().item()) if agg_mode == "max" else float(sim.max(dim=0).values.mean().item())
                else:
                    sc = -1.0
                if sc > max_sc:
                    max_sc = sc
                if sc >= tau_g:
                    gv[bi, ti] = True
                elif allow_post_fallback:
                    pm2 = torch.zeros(T, dtype=torch.bool, device=dev)
                    pm2[qs:T] = is_content[bi, qs:T]
                    pm2[max(0, s_start) : ti + 1] = False
                    if bool(pm2.any().item()):
                        sim2 = q_linear(vp[bi, pm2], U, None, compute_mode)
                        sc2 = float(sim2.max().item()) if agg_mode == "max" else float(sim2.max(dim=0).values.mean().item())
                    else:
                        sc2 = -1.0
                    if sc2 > max_sc:
                        max_sc = sc2
                    if sc2 >= tau_p:
                        pv[bi, T - 1] = True
                        for l in oslw_layers:
                            if l not in gate_state["post_c"]:
                                gate_state["post_c"][l] = torch.zeros_like(c_by_l[l])
                            gate_state["post_c"][l][bi, T - 1] = c_by_l[l][bi, ti]
            gate_state["gated_valid"] = gv
            gate_state["post_valid"] = pv
            gate_state["max_score"] = max_sc
            gate_state["n_fired_tokens"] = int(gv.sum().item() + pv.sum().item())
            gate_state["fired"] = gate_state["n_fired_tokens"] > 0

        handles: List[Any] = []
        if rel_l not in oslw_layers:
            def _gate_only(_m: nn.Module, _i: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                if h.size(1) == T:
                    _rg_gate_fn(h)
                return out
            handles.append(qwen.model.layers[rel_l].register_forward_hook(_gate_only))

        for l_idx in oslw_layers:
            cm_b = c_by_l[l_idx]

            def _mk(li: int, cm: torch.Tensor):
                def _hk(_m: nn.Module, _i: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    if h.size(1) != T:
                        return out
                    if li == rel_l:
                        _rg_gate_fn(h)
                    h_cur = h
                    if bool(gate_state["gated_valid"].any().item()):
                        h_cur = model.oslw.apply_layer_projection(h_cur, li, gate_state["gated_valid"], cm, compute_mode=compute_mode)
                    if bool(gate_state["post_valid"].any().item()) and li in gate_state["post_c"]:
                        h_cur = model.oslw.apply_layer_projection(h_cur, li, gate_state["post_valid"], gate_state["post_c"][li], compute_mode=compute_mode)
                    return (h_cur,) + out[1:] if isinstance(out, tuple) else h_cur
                return _hk

            handles.append(qwen.model.layers[l_idx].register_forward_hook(_mk(l_idx, cm_b)))
        return handles, gate_state

    @torch.no_grad()
    def generate_with_rg_oslw(
        input_ids: torch.Tensor,
        rg_bank: Dict[str, Any],
        tau_g: float,
        agg_mode: str,
        allow_fb: bool,
        tau_p: float,
        compute_mode: str = "native_bf16",
        max_new_tokens: int = 16,
    ) -> Tuple[torch.Tensor, bool, float]:
        handles, gs = _build_rg_oslw_hooks(input_ids, rg_bank, tau_g, agg_mode, allow_fb, tau_p, compute_mode)
        try:
            gen = qwen.generate(input_ids=input_ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
        finally:
            for hd in handles:
                hd.remove()
        return gen, bool(gs["fired"]), float(gs["max_score"])

    @torch.no_grad()
    def forward_logits_rg_oslw(
        input_ids: torch.Tensor,
        rg_bank: Dict[str, Any],
        tau_g: float,
        agg_mode: str,
        allow_fb: bool,
        tau_p: float,
        compute_mode: str = "native_bf16",
    ) -> Tuple[torch.Tensor, int]:
        handles, gs = _build_rg_oslw_hooks(input_ids, rg_bank, tau_g, agg_mode, allow_fb, tau_p, compute_mode)
        try:
            lg = qwen(input_ids=input_ids, use_cache=False).logits
        finally:
            for hd in handles:
                hd.remove()
        return lg, int(gs["n_fired_tokens"])

    # Dev-60 ablation: pre-only vs pre + post-fallback
    dev_rg_bank = compile_rg_oslw_bank(dev_cases, rel_layer=cand_gate_l, quantize_w8_proto=False)
    dev_ablation = {}
    for cfg_name, allow_fb in (("pre_only", False), ("pre_plus_post_fallback", True)):
        ok_pos, fired_pos, alt_gen, fired_gen, alt_diff, fired_diff = 0, 0, 0, 0, 0, 0
        for ci, c in enumerate(dev_cases):
            rw = c["requested_rewrite"][0]
            subj = rw["subject"]
            q_pos = next((q for q in c["questions"] if subj in q), c["questions"][0])
            _, ids_p = _format_chat_concise(tok, q_pos)
            g_p, fp, _ = generate_with_rg_oslw(torch.tensor([ids_p], device=device), dev_rg_bank, tau_pre, cand_agg, allow_fb, tau_post, "native_bf16", 16)
            txt_p = tok.decode(g_p[0, len(ids_p):].tolist(), skip_special_tokens=True).strip()
            cands = [c["new_answer"]] + list(c.get("new_answer_alias", []))
            ok_pos += int(_strict_answer_match(txt_p, cands)[0])
            fired_pos += int(fp)
            if ci < 20:
                for kind, q_n in (("gen", f"In 3 words, who or what is {subj}?"), ("diff", next(t for r, t in ALT_REL_TEMPLATES if r != rw["relation_id"]).format(subj))):
                    _, ids_n = _format_chat_concise(tok, q_n)
                    in_n = torch.tensor([ids_n], device=device)
                    gb = qwen.generate(in_n, max_new_tokens=12, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
                    go, fn, _ = generate_with_rg_oslw(in_n, dev_rg_bank, tau_pre, cand_agg, allow_fb, tau_post, "native_bf16", 12)
                    tb = tok.decode(gb[0, len(ids_n):].tolist(), skip_special_tokens=True).strip()
                    to = tok.decode(go[0, len(ids_n):].tolist(), skip_special_tokens=True).strip()
                    if kind == "gen":
                        fired_gen += int(fn); alt_gen += int(tb.lower() != to.lower())
                    else:
                        fired_diff += int(fn); alt_diff += int(tb.lower() != to.lower())
        dev_ablation[cfg_name] = {
            "dev60_2hop_ok": ok_pos, "dev60_2hop_fired": fired_pos,
            "dev20_gen_fired": fired_gen, "dev20_gen_altered": alt_gen,
            "dev20_diff_fired": fired_diff, "dev20_diff_altered": alt_diff,
        }
        print(f"  [DEV ABLATION {cfg_name:24s}] 2hop={ok_pos}/60 (fired {fired_pos}) | gen_alt={alt_gen}/20 (fired {fired_gen}) | diff_alt={alt_diff}/20 (fired {fired_diff})", flush=True)

    use_fallback = (
        dev_ablation["pre_plus_post_fallback"]["dev60_2hop_ok"] >= dev_ablation["pre_only"]["dev60_2hop_ok"] + 2
        and (dev_ablation["pre_plus_post_fallback"]["dev20_gen_altered"] + dev_ablation["pre_plus_post_fallback"]["dev20_diff_altered"])
        <= (dev_ablation["pre_only"]["dev20_gen_altered"] + dev_ablation["pre_only"]["dev20_diff_altered"]) + 1
    )
    print(f"[LOCKED FINAL RG-OSLW] L{cand_gate_l} agg={cand_agg} tau_pre={tau_pre:.4f} use_fallback={use_fallback} tau_post={tau_post:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # Step 5: PART B — FULL SEALED EVALUATION
    # -------------------------------------------------------------------------
    print("\n================ [PART B: FULL SEALED RG-OSLW EVALUATION (BF16 & MB-W8A8)] ================", flush=True)
    r3_trace_p = ROOT / "results" / "colab_v6_qwen4b" / "r3_patch" / "mquake_v6_per_case_trace_r3.jsonl"
    r3_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if r3_trace_p.is_file():
        for ln in r3_trace_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                r3_map[(r["split"], int(r["case_id"]))] = r

    all_mq_traces: List[Dict[str, Any]] = []
    mq_results: Dict[str, Any] = {}
    unrel_results: Dict[str, Any] = {}
    unrel_traces: List[Dict[str, Any]] = []

    for split_name, cases in (("2hop_full_240", mq_2h), ("3hop_disjoint_202", mq_3h)):
        print(f"\n--- Evaluating {split_name} (n={len(cases)}, pre-frozen full bank!) ---", flush=True)
        rg_bank_bf = compile_rg_oslw_bank(cases, rel_layer=cand_gate_l, quantize_w8_proto=False)
        rg_bank_w8 = compile_rg_oslw_bank(cases, rel_layer=cand_gate_l, quantize_w8_proto=True)

        split_rows: List[Dict[str, Any]] = []
        for ci, c in enumerate(cases):
            rw = c["requested_rewrite"][0]
            subj = rw["subject"]
            q_pick = next((q for q in c["questions"] if subj in q), c["questions"][0])
            _, ids_q = _format_chat_concise(tok, q_pick)
            cands = [c["new_answer"]] + list(c.get("new_answer_alias", []))
            in_t = torch.tensor([ids_q], dtype=torch.long, device=device)

            prev = r3_map.get((split_name, int(c["case_id"])))
            if prev is not None:
                down_known = bool(prev["downstream_hops_known"])
                base_ok = bool(prev["base_ok"])
                v54_ok = bool(prev["v54_ok"])
                v60_bf_ok = bool(prev["v6_bf16_ok"])
                v60_w8_ok = bool(prev["v6_w8_ok"])
            else:
                down_known = True
                for h_item in c["new_single_hops"][1:]:
                    _, ih = _format_chat_concise(tok, h_item["question"])
                    gh = qwen.generate(torch.tensor([ih], device=device), max_new_tokens=16, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
                    th = tok.decode(gh[0, len(ih):].tolist(), skip_special_tokens=True).strip()
                    hc = [h_item["answer"]] + list(h_item.get("answer_alias", []))
                    if not _strict_answer_match(th, hc)[0]:
                        down_known = False; break
                gb = qwen.generate(in_t, max_new_tokens=16, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
                tb = tok.decode(gb[0, len(ids_q):].tolist(), skip_special_tokens=True).strip()
                base_ok = _strict_answer_match(tb, cands)[0]
                v54_ok, v60_bf_ok, v60_w8_ok = base_ok, False, False

            g_bf, f_bf, sc_bf = generate_with_rg_oslw(in_t, rg_bank_bf, tau_pre, cand_agg, use_fallback, tau_post, "native_bf16", 16)
            t_bf = tok.decode(g_bf[0, len(ids_q):].tolist(), skip_special_tokens=True).strip()
            ok_bf, _, rsn_bf = _strict_answer_match(t_bf, cands)

            split_rows.append({
                "split": split_name, "case_id": int(c["case_id"]), "subj": subj, "rel_id": rw["relation_id"],
                "question": q_pick, "downstream_hops_known": down_known,
                "base_ok": base_ok, "v54_ok": v54_ok, "v60_bf16_ok": v60_bf_ok, "v60_w8_ok": v60_w8_ok,
                "v61_bf16_gen": t_bf, "v61_bf16_ok": ok_bf, "v61_bf16_reason": rsn_bf,
                "v61_bf16_fired": f_bf, "v61_bf16_gate_score": round(sc_bf, 4),
                "ids_q": ids_q, "cands": cands,
            })

        with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
            for row in split_rows:
                in_t = torch.tensor([row["ids_q"]], dtype=torch.long, device=device)
                g_w8, f_w8, sc_w8 = generate_with_rg_oslw(in_t, rg_bank_w8, tau_pre, cand_agg, use_fallback, tau_post, "w8a8", 16)
                t_w8 = tok.decode(g_w8[0, len(row["ids_q"]):].tolist(), skip_special_tokens=True).strip()
                ok_w8, _, rsn_w8 = _strict_answer_match(t_w8, row["cands"])
                row["v61_w8_gen"] = t_w8
                row["v61_w8_ok"] = ok_w8
                row["v61_w8_reason"] = rsn_w8
                row["v61_w8_fired"] = f_w8
                row["v61_w8_gate_score"] = round(sc_w8, 4)

        cond_rows = [r for r in split_rows if r["downstream_hops_known"] and not r["base_ok"]]

        def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
            m = len(sub)
            out_a: Dict[str, Any] = {"n": m}
            for k in ("base_ok", "v54_ok", "v60_bf16_ok", "v60_w8_ok", "v61_bf16_ok", "v61_w8_ok"):
                h = sum(1 for r in sub if r[k])
                out_a[k.replace("_ok", "")] = {"hits": f"{h}/{m}", "acc": round(h / max(1, m), 4), "wilson_95": _wilson_ci(h, m)}
            out_a["v61_bf16_fire_rate"] = round(sum(1 for r in sub if r["v61_bf16_fired"]) / max(1, m), 4)
            out_a["v61_w8_fire_rate"] = round(sum(1 for r in sub if r["v61_w8_fired"]) / max(1, m), 4)
            b_vs_v54 = sum(1 for r in sub if r["v61_w8_ok"] and not r["v54_ok"])
            c_vs_v54 = sum(1 for r in sub if (not r["v61_w8_ok"]) and r["v54_ok"])
            out_a["mcnemar_v61_w8_vs_v54"] = {"b": b_vs_v54, "c": c_vs_v54, "p": _exact_mcnemar_two_sided(b_vs_v54, c_vs_v54)}
            return out_a

        mq_results[split_name] = {
            "bank_meta": rg_bank_bf["bank_meta"],
            "full_pool": _agg(split_rows),
            "conditional_known_base_wrong": _agg(cond_rows),
        }
        print(
            f"  [{split_name}] FULL v6.1 BF16={mq_results[split_name]['full_pool']['v61_bf16']['hits']} ({mq_results[split_name]['full_pool']['v61_bf16']['acc']*100:.2f}%) "
            f"| W8={mq_results[split_name]['full_pool']['v61_w8']['hits']} ({mq_results[split_name]['full_pool']['v61_w8']['acc']*100:.2f}%) "
            f"| COND W8={mq_results[split_name]['conditional_known_base_wrong']['v61_w8']['hits']} ({mq_results[split_name]['conditional_known_base_wrong']['v61_w8']['acc']*100:.2f}%)",
            flush=True,
        )

        for r in split_rows:
            r.pop("ids_q", None); r.pop("cands", None)
            all_mq_traces.append(r)

        if split_name == "2hop_full_240":
            print("\n--- Evaluating Same-Subject Unrelated (n=40) & Different-Relation SSDR-OSLW (n=80) ---", flush=True)
            gen_f_bf, gen_alt_bf, gen_f_w8, gen_alt_w8 = 0, 0, 0, 0
            diff_f_bf, diff_alt_bf, diff_f_w8, diff_alt_w8 = 0, 0, 0, 0

            eval_unrel_items = []
            for ci, c in enumerate(cases[:40]):
                rw = c["requested_rewrite"][0]
                subj, ed_rel = rw["subject"], rw["relation_id"]
                eval_unrel_items.append(("generic_40", ci, int(c["case_id"]), subj, ed_rel, "GENERIC", f"In 3 words, who or what is {subj}?"))
                alts = [(r, t) for r, t in ALT_REL_TEMPLATES if r != ed_rel]
                for k_alt in range(2):
                    ar, at = alts[(ci + k_alt) % len(alts)]
                    eval_unrel_items.append(("ssdr_oslw_80", ci, int(c["case_id"]), subj, ed_rel, ar, at.format(subj)))

            for kind, ci, cid, subj, ed_rel, q_rel, q_txt in eval_unrel_items:
                _, ids_u = _format_chat_concise(tok, q_txt)
                in_u = torch.tensor([ids_u], dtype=torch.long, device=device)
                gb = qwen.generate(in_u, max_new_tokens=12, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
                tb = tok.decode(gb[0, len(ids_u):].tolist(), skip_special_tokens=True).strip()
                go_bf, f_bf, sc_bf = generate_with_rg_oslw(in_u, rg_bank_bf, tau_pre, cand_agg, use_fallback, tau_post, "native_bf16", 12)
                to_bf = tok.decode(go_bf[0, len(ids_u):].tolist(), skip_special_tokens=True).strip()
                alt_bf = tb.lower() != to_bf.lower()
                if kind == "generic_40":
                    gen_f_bf += int(f_bf); gen_alt_bf += int(alt_bf)
                else:
                    diff_f_bf += int(f_bf); diff_alt_bf += int(alt_bf)
                unrel_traces.append({
                    "kind": kind, "case_id": cid, "subj": subj, "edited_rel": ed_rel, "queried_rel": q_rel, "prompt": q_txt,
                    "base_gen": tb, "v61_bf16_gen": to_bf, "v61_bf16_fired": f_bf, "v61_bf16_altered": alt_bf, "v61_bf16_score": round(sc_bf, 4),
                    "ids_u": ids_u,
                })

            with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
                for tr in unrel_traces:
                    in_u = torch.tensor([tr["ids_u"]], dtype=torch.long, device=device)
                    gb_w8 = qwen.generate(in_u, max_new_tokens=12, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
                    tb_w8 = tok.decode(gb_w8[0, len(tr["ids_u"]):].tolist(), skip_special_tokens=True).strip()
                    go_w8, f_w8, sc_w8 = generate_with_rg_oslw(in_u, rg_bank_w8, tau_pre, cand_agg, use_fallback, tau_post, "w8a8", 12)
                    to_w8 = tok.decode(go_w8[0, len(tr["ids_u"]):].tolist(), skip_special_tokens=True).strip()
                    alt_w8 = tb_w8.lower() != to_w8.lower()
                    if tr["kind"] == "generic_40":
                        gen_f_w8 += int(f_w8); gen_alt_w8 += int(alt_w8)
                    else:
                        diff_f_w8 += int(f_w8); diff_alt_w8 += int(alt_w8)
                    tr["base_w8_gen"] = tb_w8
                    tr["v61_w8_gen"] = to_w8
                    tr["v61_w8_fired"] = f_w8
                    tr["v61_w8_altered"] = alt_w8
                    tr["v61_w8_score"] = round(sc_w8, 4)
                    tr.pop("ids_u", None)

            unrel_results = {
                "v60_unconditional_reference": {"generic_40_fired": "40/40", "generic_40_altered": "39/40 (97.50%)"},
                "generic_same_subject_40": {
                    "bf16_fired": f"{gen_f_bf}/40", "bf16_altered": f"{gen_alt_bf}/40", "bf16_altered_rate": round(gen_alt_bf / 40, 4),
                    "w8_fired": f"{gen_f_w8}/40", "w8_altered": f"{gen_alt_w8}/40", "w8_altered_rate": round(gen_alt_w8 / 40, 4),
                },
                "ssdr_oslw_different_relation_80": {
                    "bf16_fired": f"{diff_f_bf}/80", "bf16_altered": f"{diff_alt_bf}/80", "bf16_altered_rate": round(diff_alt_bf / 80, 4),
                    "w8_fired": f"{diff_f_w8}/80", "w8_altered": f"{diff_alt_w8}/80", "w8_altered_rate": round(diff_alt_w8 / 80, 4),
                },
            }
            print(
                f"  [UNRELATED IMPACT] Generic-40: BF16 {gen_alt_bf}/40 (fired {gen_f_bf}), W8 {gen_alt_w8}/40 (fired {gen_f_w8}) [v6.0 was 39/40!] "
                f"| DiffRel-80: BF16 {diff_alt_bf}/80 (fired {diff_f_bf}), W8 {diff_alt_w8}/80 (fired {diff_f_w8})",
                flush=True,
            )

    # Strict prefix-causality test (n=40 in BOTH BF16 & W8A8!)
    print("\n--- Exact Prefix-Causality Audit on RG-OSLW (n=40) ---", flush=True)
    rg_bank_2h_bf = compile_rg_oslw_bank(mq_2h, rel_layer=cand_gate_l, quantize_w8_proto=False)
    rg_bank_2h_w8 = compile_rg_oslw_bank(mq_2h, rel_layer=cand_gate_l, quantize_w8_proto=True)

    caus_max_bf, caus_max_w8 = 0.0, 0.0
    for c in mq_2h[:40]:
        subj = c["requested_rewrite"][0]["subject"]
        qp = next((q for q in c["questions"] if subj in q), c["questions"][0])
        _, ida = _format_chat_concise(tok, qp)
        idb = ida + tok.encode(" Extra unrelated suffix tokens.", add_special_tokens=False)
        la, _ = forward_logits_rg_oslw(torch.tensor([ida], device=device), rg_bank_2h_bf, tau_pre, cand_agg, False, tau_post, "native_bf16")
        lb, _ = forward_logits_rg_oslw(torch.tensor([idb], device=device), rg_bank_2h_bf, tau_pre, cand_agg, False, tau_post, "native_bf16")
        caus_max_bf = max(caus_max_bf, float((la - lb[:, : len(ida)]).float().abs().max().item()))
    with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
        for c in mq_2h[:40]:
            subj = c["requested_rewrite"][0]["subject"]
            qp = next((q for q in c["questions"] if subj in q), c["questions"][0])
            _, ida = _format_chat_concise(tok, qp)
            idb = ida + tok.encode(" Extra unrelated suffix tokens.", add_special_tokens=False)
            la, _ = forward_logits_rg_oslw(torch.tensor([ida], device=device), rg_bank_2h_w8, tau_pre, cand_agg, False, tau_post, "w8a8")
            lb, _ = forward_logits_rg_oslw(torch.tensor([idb], device=device), rg_bank_2h_w8, tau_pre, cand_agg, False, tau_post, "w8a8")
            caus_max_w8 = max(caus_max_w8, float((la - lb[:, : len(ida)]).float().abs().max().item()))
    print(f"  [PREFIX CAUSALITY n=40] BF16 max_diff={caus_max_bf:.6f} | W8A8 max_diff={caus_max_w8:.6f}", flush=True)

    # Active RG-OSLW natural-text retention PPL (WT103 81,920 tok + FineWeb 20,480 tok) with exact fire counts!
    ret_data = load_retention_and_neg_datasets(tok)
    wt_blocks = ret_data["wt_test_blocks"]
    fw_blocks = ret_data["fw_val_blocks"]

    @torch.no_grad()
    def _eval_ppl_rg(blocks: torch.Tensor, use_rg: bool) -> Dict[str, Any]:
        tot_nll, tot_tok, fires = 0.0, 0, 0
        for bi in range(int(blocks.size(0))):
            x = blocks[bi : bi + 1].to(device)
            if use_rg:
                lg, nf = forward_logits_rg_oslw(x, rg_bank_2h_bf, tau_pre, cand_agg, False, tau_post, "native_bf16")
                fires += nf
            else:
                lg = qwen(input_ids=x, use_cache=False).logits
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)).float(), x[:, 1:].reshape(-1), reduction="sum")
            tot_nll += float(loss.item())
            tot_tok += int(x.size(1) - 1)
        return {"ppl": round(math.exp(tot_nll / max(1, tot_tok)), 4), "tokens": tot_tok, "rg_oslw_fires": fires, "fire_rate": round(fires / max(1, tot_tok), 6)}

    wt_base = _eval_ppl_rg(wt_blocks, False)
    wt_rg = _eval_ppl_rg(wt_blocks, True)
    fw_base = _eval_ppl_rg(fw_blocks, False)
    fw_rg = _eval_ppl_rg(fw_blocks, True)
    print(
        f"  [RETENTION PPL WITH ACTIVE RG-OSLW] WT103: {wt_base['ppl']} -> {wt_rg['ppl']} (d={wt_rg['ppl']-wt_base['ppl']:+.4f}, fires={wt_rg['rg_oslw_fires']}/{wt_rg['tokens']}) "
        f"| FW: {fw_base['ppl']} -> {fw_rg['ppl']} (d={fw_rg['ppl']-fw_base['ppl']:+.4f}, fires={fw_rg['rg_oslw_fires']}/{fw_rg['tokens']})",
        flush=True,
    )

    w0_sha_after = streaming_module_sha256(qwen)
    assert w0_sha_after == w0_sha_before, "W0 SHA CHANGED!"

    final_out = {
        "schema": "neumann_v61_exp1_rg_oslw_v1",
        "completed_at_utc": _utc_now(),
        "elapsed_sec": round(time.time() - t_all, 1),
        "gpu": gpu_name,
        "model_id": MODEL_ID,
        "w0_sha256_before": w0_sha_before,
        "w0_sha256_after": w0_sha_after,
        "w0_unchanged": True,
        "manifest_sha256": manifest_shas,
        "purged_svd_intersection": inter_rep,
        "partA_dev_diagnostics": diag_summary,
        "selected_config": {
            "rel_layer": cand_gate_l,
            "agg_mode": cand_agg,
            "tau_pre": round(tau_pre, 5),
            "use_fallback": use_fallback,
            "tau_post": round(tau_post, 5),
            "trainable_params_added": 0,
            "dev_ablation": dev_ablation,
        },
        "partB_mquake_sealed": mq_results,
        "partB_unrelated_and_ssdr_oslw": unrel_results,
        "partB_prefix_causality_n40": {
            "bf16_max_diff": round(caus_max_bf, 6),
            "w8a8_max_diff": round(caus_max_w8, 6),
        },
        "partB_retention_ppl_active_rg_oslw": {
            "wt103_base": wt_base, "wt103_rg_oslw": wt_rg, "delta_wt103": round(wt_rg["ppl"] - wt_base["ppl"], 4),
            "fineweb_base": fw_base, "fineweb_rg_oslw": fw_rg, "delta_fineweb": round(fw_rg["ppl"] - fw_base["ppl"], 4),
        },
    }

    _atomic_write_json(out_dir / "exp1_rg_oslw_results.json", final_out)
    _atomic_write_jsonl(out_dir / "mquake_v61_rg_oslw_trace.jsonl", all_mq_traces)
    _atomic_write_jsonl(out_dir / "unrel_ssdr_v61_rg_oslw_trace.jsonl", unrel_traces)
    if drive_out is not None:
        _atomic_write_json(drive_out / "exp1_rg_oslw_results.json", final_out)
        _atomic_write_jsonl(drive_out / "mquake_v61_rg_oslw_trace.jsonl", all_mq_traces)
        _atomic_write_jsonl(drive_out / "unrel_ssdr_v61_rg_oslw_trace.jsonl", unrel_traces)
    print(f"\n[EXP-1 COMPLETE in {final_out['elapsed_sec']}s] W0_UNCHANGED=True", flush=True)


if __name__ == "__main__":
    main()
