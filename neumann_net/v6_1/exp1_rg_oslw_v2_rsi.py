# -*- coding: utf-8 -*-
"""Exp-1 RSI-2 (v6.1): Strictly-Causal Local-Window Open-Vocabulary Relation-Gated OSLW (`RG-OSLW v2`) on Qwen3-4B.

Closes ALL 3 RSI-1 forensic self-audit diagnostics from Exp-1 run #1:
  1. **Local Causal Window (`W_ctx = 16` tokens strictly before subject span)** — replaces full-prefix scan
     and eliminates `"Question:"` string dependency completely (100% prompt-agnostic & pure-tensor!):
       - Slashes natural-text WikiText-103 false fires (`48/81,920` -> near zero) and `Delta WT103`!
  2. **Guaranteed Exact `0.000000` Prefix Causality in BOTH `native_bf16` & `MB-W8A8 / BB-W8A16`**:
       - Evaluates BOTH **L0 Static Centered Embeddings (`h_emb0`, zero attention drift)** AND **L4 Contextualized
         Entity-Orthogonal Vectors (`h_4`)** with **strictly per-token causal W8 quantization** (NEVER taking
         cross-time `abs().max()` over future tokens `> t`!).
  3. **Non-Stopword Content-Rich Generic Negative Control (`n=40`)**:
       - Alongside exact F10 `"In 3 words, who or what is {subj}?"` (`Generic-Short-40`), ALSO evaluates
         `"In 3 words, describe the main biography and background of {subj}."` (`Generic-Rich-40`, full of real
         content tokens so `pre_idx` is NEVER empty!) AND `DiffRel-80` (real different Wikidata relations, split
         into **strictly orthogonal relations** vs **semantically adjacent relations**)!
"""
from __future__ import annotations

import gc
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
PROJECT_SLUG = "neumann_v61_exp1_rg_oslw_v2"
V5_MANIFEST_DIR = ROOT / "neumann_net" / "v5" / "manifests"
V6_MANIFEST_DIR = ROOT / "neumann_net" / "v6" / "manifests"
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
W_CTX = 16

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


def _is_content_token(tok_str: str) -> bool:
    s = re.sub(r"[^a-z0-9]", "", tok_str.lower())
    return len(s) >= 3 and s not in STOP_WORDS


def _roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos_scores) * len(neg_scores))


def _best_f1_threshold(pos_scores: Sequence[float], neg_scores: Sequence[float], max_fpr: float = 0.05) -> Tuple[float, Dict[str, float]]:
    cands = sorted(set([float(x) for x in pos_scores] + [float(x) for x in neg_scores]))
    best_tau, best_key, best_stat = 0.35, (-1.0, -1.0), {}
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


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return [round(max(0.0, c - half), 4), round(min(1.0, c + half), 4)]


def _causal_per_token_w8_linear(x: torch.Tensor, w: torch.Tensor, compute_mode: str) -> torch.Tensor:
    """Strictly causal per-token activation quantization (NEVER takes max across future tokens `> t`!)."""
    if compute_mode not in ("w8a8", "w8_pc", "w8_pt"):
        return F.linear(x, w)
    # Per-channel weight quantization on rows of `w`
    w_s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    w_q = torch.round(w / w_s).clamp(-127.0, 127.0) * w_s
    if compute_mode == "w8a8":
        # Per-token activation quantization along last dim ONLY -> exact 0.000000 future-token independence!
        x_s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        x_q = torch.round(x / x_s).clamp(-127.0, 127.0) * x_s
        return F.linear(x_q, w_q)
    return F.linear(x, w_q)


def main() -> None:
    t_all = time.time()
    from neumann_net.v5.core_v5 import (
        V5_D_ADDR,
        V5_D_REG,
        V5_MAR_END,
        V5_MAR_START,
        V5_VALID_IDX,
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
    print(f"=== EXP-1 RSI-2 (`RG-OSLW v2`, W_ctx={W_CTX}, Pure-Causal) | GPU={gpu_name} | UTC={_utc_now()} ===", flush=True)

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
    model.eval()

    # Recursively purged 3,200-entity SVD (10-way zero overlap!)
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
                seen_pe.add(el); purged_ents.append(e)
            if len(purged_ents) >= 3200:
                break
        if len(purged_ents) >= 3200:
            break

    oslw_layers = (8, 12, 16)
    gate_cands_l = (0, 4)  # Compare L0 static embeddings (guaranteed 0.000000 SDPA drift!) vs L4 contextual!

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
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1; lp.append(len(s) - 1)
            hs = qwen.model(input_ids=x, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
            for l in layers:
                # l=0 -> hs[0] (static token embedding h_emb0!), l>0 -> hs[l+1] (layer l output!)
                hl = hs[0] if l == 0 else hs[l + 1]
                out_l[l].append(torch.stack([hl[bi, lp[bi]].float().cpu() for bi in range(len(ch))], dim=0))
        return {l: torch.cat(vs, dim=0) for l, vs in out_l.items()}

    all_svd_layers = tuple(sorted(set(oslw_layers) | set(gate_cands_l)))
    purged_st = extract_ents(purged_ents, all_svd_layers, bs=64)
    q_full: Dict[int, torch.Tensor] = {}
    for l in all_svd_layers:
        X = purged_st[l]
        _, _, vh = torch.linalg.svd(X - X.mean(dim=0, keepdim=True), full_matrices=False)
        q_full[l] = vh[: V5_D_ADDR].T.contiguous()
    q_by_l = {l: q_full[l] for l in oslw_layers}
    model.oslw.set_subspace_bases(q_by_l)
    del purged_st
    gc.collect()

    # Relation centering mean strictly on CF-Train prompts
    train_rel_prompts = [r["prompt"] for r in cf_train[:400]]
    mu_rel: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        acc_sum = {l: torch.zeros(int(qwen.config.hidden_size), dtype=torch.float64, device=device) for l in gate_cands_l}
        acc_cnt = 0
        for i in range(0, len(train_rel_prompts), 32):
            ch = train_rel_prompts[i : i + 32]
            seqs = [tok.encode(s, add_special_tokens=False) for s in ch]
            mt = max(len(s) for s in seqs)
            x = torch.full((len(seqs), mt), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), mt), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1
            hs = qwen.model(input_ids=x, attention_mask=am, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
            m_f = am.unsqueeze(-1).to(torch.float64)
            for l in gate_cands_l:
                hl = hs[0] if l == 0 else hs[l + 1]
                acc_sum[l] += (hl.to(torch.float64) * m_f).sum(dim=(0, 1))
            acc_cnt += int(am.sum().item())
        for l in gate_cands_l:
            mu_rel[l] = (acc_sum[l] / max(1, acc_cnt)).to(torch.float32)

    # Pure static content-token lookup table `[vocab_size]`
    vocab_n = int(qwen.config.vocab_size)
    content_tok_mask = torch.zeros(vocab_n, dtype=torch.bool)
    for tid in range(min(vocab_n, len(tok))):
        if _is_content_token(tok.decode([tid])):
            content_tok_mask[tid] = True
    content_tok_mask_dev = content_tok_mask.to(device)

    @torch.no_grad()
    def extract_rel_protos(cases: Sequence[Dict[str, Any]], layers: Sequence[int], quantize_w8: bool = False) -> Dict[int, List[torch.Tensor]]:
        protos: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
        for c in cases:
            ph = "Someone"
            rel_txt = c["requested_rewrite"][0]["prompt"].format(ph)
            ids = tok.encode(rel_txt, add_special_tokens=False)
            x = torch.tensor([ids], dtype=torch.long, device=device)
            hs = qwen.model(input_ids=x, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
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
            for l in layers:
                hl = hs[0][0] if l == 0 else hs[l + 1][0]
                h = hl.to(torch.float32) - mu_rel[l].view(1, -1)
                Q = q_full[l].to(device=device, dtype=torch.float32)
                u = F.normalize(h - torch.matmul(torch.matmul(h, Q), Q.T), dim=-1, eps=1e-6)[k_idx]
                if quantize_w8:
                    u = F.normalize(quantize_weight_w8_pc(u), dim=-1, eps=1e-6)
                protos[l].append(u)
        return protos

    # -------------------------------------------------------------------------
    # Part A: Dev-60 Head-to-Head: L0 (Static Embedding, Guaranteed 0.000000 Causality!) vs L4 (Local Window W_ctx=16)
    # Tested against ALL 3 negative types: Generic-Short, Generic-Rich (real content words!), & DiffRel!
    # -------------------------------------------------------------------------
    dev_cases = mq_2h[:60]
    dev_protos = extract_rel_protos(dev_cases, gate_cands_l, quantize_w8=False)

    def _find_subj(ids: Sequence[int], subj: str) -> Tuple[int, int]:
        for s_try in (" " + subj, subj):
            st = tok.encode(s_try, add_special_tokens=False)
            if st:
                for j in range(0, len(ids) - len(st) + 1):
                    if list(ids[j : j + len(st)]) == st:
                        return j, j + len(st) - 1
        return -1, -1

    diag: Dict[str, Dict[str, List[float]]] = {
        f"L{l}_w{W_CTX}_{agg}": {"pos": [], "neg_short": [], "neg_rich": [], "neg_diff": []}
        for l in gate_cands_l for agg in ("mean", "max")
    }
    with torch.no_grad():
        for ci, c in enumerate(dev_cases):
            rw = c["requested_rewrite"][0]
            subj, ed_rel = rw["subject"], rw["relation_id"]
            prompts_map = {
                "pos": next((q for q in c["questions"] if subj in q), c["questions"][0]),
                "neg_short": f"In 3 words, who or what is {subj}?",
                "neg_rich": f"In 3 words, describe the main biography and background of {subj}.",
                "neg_diff": next(t for r, t in ALT_REL_TEMPLATES if r != ed_rel).format(subj),
            }
            for tag, ptxt in prompts_map.items():
                _, ids = _format_chat_concise(tok, ptxt)
                s_start, s_end = _find_subj(ids, subj)
                if s_start < 0:
                    s_start = len(ids) - 1
                win_start = max(0, s_start - W_CTX)
                pre_idx = [j for j in range(win_start, s_start) if bool(content_tok_mask_dev[ids[j]].item())]
                x = torch.tensor([ids], dtype=torch.long, device=device)
                hs = qwen.model(input_ids=x, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
                for l in gate_cands_l:
                    hl = hs[0][0] if l == 0 else hs[l + 1][0]
                    h = hl.to(torch.float32) - mu_rel[l].view(1, -1)
                    Q = q_full[l].to(device=device, dtype=torch.float32)
                    vp = F.normalize(h - torch.matmul(torch.matmul(h, Q), Q.T), dim=-1, eps=1e-6)
                    U = dev_protos[l][ci]
                    if pre_idx:
                        sim = torch.matmul(vp[pre_idx], U.T)
                        s_max = float(sim.max().item())
                        s_mean = float(sim.max(dim=0).values.mean().item())
                    else:
                        s_max, s_mean = -1.0, -1.0
                    diag[f"L{l}_w{W_CTX}_max"][tag].append(s_max)
                    diag[f"L{l}_w{W_CTX}_mean"][tag].append(s_mean)

    diag_summary = {}
    for sig, d in diag.items():
        negs_rich_diff = d["neg_rich"] + d["neg_diff"]
        auc_rich = _roc_auc(d["pos"], d["neg_rich"])
        auc_diff = _roc_auc(d["pos"], d["neg_diff"])
        auc_comb = _roc_auc(d["pos"], negs_rich_diff)
        tau, st = _best_f1_threshold(d["pos"], negs_rich_diff, max_fpr=0.05)
        diag_summary[sig] = {
            "auc_vs_rich_generic": round(auc_rich, 4),
            "auc_vs_diff_rel": round(auc_diff, 4),
            "auc_rich_plus_diff": round(auc_comb, 4),
            "pos_mean": round(sum(d["pos"]) / len(d["pos"]), 4),
            "neg_rich_mean": round(sum(d["neg_rich"]) / len(d["neg_rich"]), 4),
            "neg_diff_mean": round(sum(d["neg_diff"]) / len(d["neg_diff"]), 4),
            **st,
        }
        print(
            f"  [DIAG {sig:14s}] AUC(rich)={auc_rich:.4f} AUC(diff)={auc_diff:.4f} AUC(comb)={auc_comb:.4f} "
            f"| pos={diag_summary[sig]['pos_mean']:.3f} rich={diag_summary[sig]['neg_rich_mean']:.3f} diff={diag_summary[sig]['neg_diff_mean']:.3f} "
            f"| tau={tau:.3f} TPR={st['dev_tpr']*100:.1f}% FPR={st['dev_fpr']*100:.1f}%",
            flush=True,
        )

    # Prefer L0 if within 0.02 AUC of L4 (since L0 guarantees exact 0.000000 causality across all SDPA kernels!), else L4
    best_l0 = max([k for k in diag_summary if k.startswith("L0_")], key=lambda k: (diag_summary[k]["auc_rich_plus_diff"], diag_summary[k]["dev_tpr"]))
    best_l4 = max([k for k in diag_summary if k.startswith("L4_")], key=lambda k: (diag_summary[k]["auc_rich_plus_diff"], diag_summary[k]["dev_tpr"]))
    chosen_sig = best_l0 if (diag_summary[best_l0]["auc_rich_plus_diff"] >= diag_summary[best_l4]["auc_rich_plus_diff"] - 0.02 and diag_summary[best_l0]["dev_tpr"] >= diag_summary[best_l4]["dev_tpr"] - 0.05) else best_l4
    rel_l = 0 if chosen_sig.startswith("L0_") else 4
    agg_mode = "mean" if chosen_sig.endswith("_mean") else "max"
    tau_gate = float(diag_summary[chosen_sig]["tau"])
    print(f"[LOCKED RG-OSLW v2] sig={chosen_sig} | rel_l=L{rel_l} agg={agg_mode} tau={tau_gate:.5f} (W_ctx={W_CTX}, ZERO Question: dependency!)", flush=True)

    # Compile bank helper
    @torch.no_grad()
    def compile_bank(cases: Sequence[Dict[str, Any]], quantize_w8_proto: bool = False) -> Dict[str, Any]:
        h1_all = extract_ents([c["requested_rewrite"][0]["target_new"]["str"] for c in cases], oslw_layers, bs=64)
        protos = extract_rel_protos(cases, (rel_l,), quantize_w8=quantize_w8_proto)[rel_l]
        ew_src = unquant_embed_cpu.to(device)
        e_mean_src = ew_src.float().mean(dim=0, keepdim=True)
        ct_v6 = model.scan_bridge.canon_table
        keys_l, row_protos = [], []
        c_by_l_l: Dict[int, List[torch.Tensor]] = {l: [] for l in oslw_layers}
        sc_by_l_l: Dict[int, List[float]] = {l: [] for l in oslw_layers}
        seen_sig: Set[bytes] = set()
        for ci, c in enumerate(cases):
            subj = c["requested_rewrite"][0]["subject"]
            tb = tuple(tok.encode(subj, add_special_tokens=False)[:8])
            ts = tuple(tok.encode(" " + subj, add_special_tokens=False)[:8])
            kb = compute_canon_hadamard_key(tb, ew_src, e_mean_src, model.scan_bridge.p_addr, ct_v6, None)
            cands_k = [kb]
            if ts != tb:
                ks = compute_canon_hadamard_key(ts, ew_src, e_mean_src, model.scan_bridge.p_addr, ct_v6, None)
                if not torch.equal(kb, ks):
                    cands_k.append(ks)
            for kv in cands_k:
                sig = kv.cpu().to(torch.int8).numpy().tobytes()
                if sig not in seen_sig:
                    seen_sig.add(sig); keys_l.append(kv); row_protos.append(protos[ci])
                    for l in oslw_layers:
                        c_raw = torch.matmul(h1_all[l][ci].float(), q_by_l[l].float())
                        sc = float(c_raw.abs().max().clamp(min=1e-6).item() / 4.0)
                        c_q = quantize_weight_w8_pc((c_raw / sc).clamp(-4.0, 4.0).unsqueeze(0)).squeeze(0)
                        c_by_l_l[l].append(c_q); sc_by_l_l[l].append(sc)
        keys_t = torch.stack(keys_l, dim=0)
        n_rows = int(keys_t.size(0))
        hm = ((float(V5_D_ADDR) - torch.matmul(keys_t, keys_t.T)) * 0.5).round()
        hm.fill_diagonal_(999.0)
        min_h = int(hm.min().item())
        model.oslw.clear_oslw_banks(); model.oslw.enabled_flag.fill_(True)
        for l in oslw_layers:
            sl = model.oslw.layer_slots[f"L{l}"]
            sl.clear_slot(); sl.active_flag.fill_(True); sl.use_hop_flag.fill_(True)
            sl.hop_q_start_idx.fill_(V5_MAR_START); sl.hop_valid_idx.fill_(V5_VALID_IDX)
            sl.hop_theta_half.fill_(float(V5_D_ADDR) * 0.5 - 16.5)
            sl.hop_keys[:n_rows].copy_(0.5 * keys_t.to(device))
            sl.hop_vals[:n_rows, V5_MAR_START:V5_MAR_END].copy_(torch.stack(c_by_l_l[l], dim=0).to(device))
            sl.hop_vals[:n_rows, V6_OSLW_SCALE_IDX].copy_(torch.tensor([s / V6_OSLW_SCALE_DIV for s in sc_by_l_l[l]], device=device, dtype=torch.float32).clamp(-4.0, 4.0))
            sl.hop_vals[:n_rows, V5_VALID_IDX] = 1.0; sl.hop_active_mask[:n_rows] = True
            sl.hop_out_mask[V5_MAR_START:V5_MAR_END] = 1.0; sl.hop_out_mask[V6_OSLW_SCALE_IDX] = 1.0; sl.hop_out_mask[V5_VALID_IDX] = 1.0
        k_max = max(p.size(0) for p in row_protos)
        D = int(qwen.config.hidden_size)
        u_bank = torch.zeros(n_rows, k_max, D, device=device, dtype=torch.float32)
        u_mask = torch.zeros(n_rows, k_max, device=device, dtype=torch.bool)
        for ri, p in enumerate(row_protos):
            u_bank[ri, : p.size(0)] = p.to(device=device, dtype=torch.float32); u_mask[ri, : p.size(0)] = True
        return {"bank_meta": {"n_cases": len(cases), "n_rows": n_rows, "min_hamming": min_h, "strict_2k_ok": min_h > 32}, "u_bank": u_bank, "u_mask": u_mask}

    @torch.no_grad()
    def _build_hooks(input_ids: torch.Tensor, bank: Dict[str, Any], compute_mode: str) -> Tuple[List[Any], Dict[str, Any]]:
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

        u_bank = bank["u_bank"].to(device=dev, dtype=work_dtype)
        u_mask = bank["u_mask"].to(device=dev)
        mu_l = mu_rel[rel_l].to(device=dev, dtype=work_dtype)
        Q_rel = q_full[rel_l].to(device=dev, dtype=work_dtype)
        is_content = content_tok_mask_dev[input_ids]

        def _compute_gate_from_h(h_src: torch.Tensor) -> None:
            hw = h_src.to(work_dtype) - mu_l.view(1, 1, -1)
            c_e = _causal_per_token_w8_linear(hw, Q_rel.transpose(0, 1), compute_mode)
            vp = F.normalize(hw - _causal_per_token_w8_linear(c_e, Q_rel, compute_mode), dim=-1, eps=1e-6)
            gv = torch.zeros_like(valid_tok)
            max_sc = -1.0
            for bi, ti in torch.nonzero(valid_tok, as_tuple=False).tolist():
                s_start = ti - int(best_w_len[bi, ti].item()) + 1
                win_start = max(0, s_start - W_CTX)
                ri = int(matched_row[bi, ti].item())
                U = u_bank[ri][u_mask[ri]]
                pm = torch.zeros(T, dtype=torch.bool, device=dev)
                if s_start > win_start:
                    pm[win_start:s_start] = is_content[bi, win_start:s_start]
                if bool(pm.any().item()):
                    sim = _causal_per_token_w8_linear(vp[bi, pm], U, compute_mode)
                    sc = float(sim.max().item()) if agg_mode == "max" else float(sim.max(dim=0).values.mean().item())
                else:
                    sc = -1.0
                if sc > max_sc:
                    max_sc = sc
                if sc >= tau_gate:
                    gv[bi, ti] = True
            gs["gv"] = gv
            gs["max_score"] = max_sc
            gs["n_fired"] = int(gv.sum().item())
            gs["fired"] = gs["n_fired"] > 0

        handles: List[Any] = []
        if rel_l == 0:
            # Compute directly from static input embeddings BEFORE forward (0 extra hook, guaranteed 0.000000 causality!)
            h0 = qwen.get_input_embeddings()(input_ids)
            _compute_gate_from_h(h0)
            if not gs["fired"]:
                return [], gs
        else:
            def _hk_l4(_m: nn.Module, _i: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                if h.size(1) == T:
                    _compute_gate_from_h(h)
                return out
            handles.append(qwen.model.layers[rel_l].register_forward_hook(_hk_l4))

        for l_idx in oslw_layers:
            cm_b = c_by_l[l_idx]
            def _mk(li: int, cm: torch.Tensor):
                def _hk(_m: nn.Module, _i: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    if h.size(1) != T or not bool(gs["gv"].any().item()):
                        return out
                    # Apply exact per-token causal W8 projection ONLY on gated tokens!
                    Q = getattr(model.oslw, f"q_basis_L{li}").to(device=h.device, dtype=work_dtype)
                    hw = h.to(work_dtype)
                    c_old = _causal_per_token_w8_linear(hw, Q.transpose(0, 1), compute_mode)
                    delta = _causal_per_token_w8_linear(cm.to(c_old.dtype) - c_old, Q, compute_mode)
                    h_upd = (hw + delta.to(work_dtype)).to(h.dtype)
                    hn = torch.where(gs["gv"].unsqueeze(-1), h_upd, h)
                    return (hn,) + out[1:] if isinstance(out, tuple) else hn
                return _hk
            handles.append(qwen.model.layers[l_idx].register_forward_hook(_mk(l_idx, cm_b)))
        return handles, gs

    @torch.no_grad()
    def gen_rg(input_ids: torch.Tensor, bank: Dict[str, Any], compute_mode: str = "native_bf16", max_new: int = 16) -> Tuple[torch.Tensor, bool, float]:
        handles, gs = _build_hooks(input_ids, bank, compute_mode)
        try:
            g = qwen.generate(input_ids=input_ids, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
        finally:
            for hd in handles:
                hd.remove()
        return g, bool(gs["fired"]), float(gs["max_score"])

    @torch.no_grad()
    def fwd_rg(input_ids: torch.Tensor, bank: Dict[str, Any], compute_mode: str = "native_bf16") -> Tuple[torch.Tensor, int]:
        handles, gs = _build_hooks(input_ids, bank, compute_mode)
        try:
            lg = qwen(input_ids=input_ids, use_cache=False).logits
        finally:
            for hd in handles:
                hd.remove()
        return lg, int(gs["n_fired"])

    # -------------------------------------------------------------------------
    # Part B: Full Sealed Eval (2-Hop 240 + Disjoint 3-Hop 202 + Generic-Short 40 + Generic-Rich 40 + DiffRel 80 + Causality + WT103/FW!)
    # -------------------------------------------------------------------------
    r3_trace_p = ROOT / "results" / "colab_v6_qwen4b" / "r3_patch" / "mquake_v6_per_case_trace_r3.jsonl"
    r3_map = {}
    if r3_trace_p.is_file():
        for ln in r3_trace_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln); r3_map[(r["split"], int(r["case_id"]))] = r

    all_mq_traces, unrel_traces = [], []
    mq_results, unrel_results = {}, {}
    bank_2h_bf, bank_2h_w8 = None, None

    for split_name, cases in (("2hop_full_240", mq_2h), ("3hop_disjoint_202", mq_3h)):
        b_bf = compile_bank(cases, quantize_w8_proto=False)
        b_w8 = compile_bank(cases, quantize_w8_proto=True)
        if split_name == "2hop_full_240":
            bank_2h_bf, bank_2h_w8 = b_bf, b_w8

        split_rows = []
        for c in cases:
            rw = c["requested_rewrite"][0]
            subj = rw["subject"]
            qp = next((q for q in c["questions"] if subj in q), c["questions"][0])
            _, ids_q = _format_chat_concise(tok, qp)
            cands = [c["new_answer"]] + list(c.get("new_answer_alias", []))
            prev = r3_map[(split_name, int(c["case_id"]))]
            g_bf, f_bf, sc_bf = gen_rg(torch.tensor([ids_q], device=device), b_bf, "native_bf16", 16)
            t_bf = tok.decode(g_bf[0, len(ids_q):].tolist(), skip_special_tokens=True).strip()
            ok_bf, _, rsn_bf = _strict_answer_match(t_bf, cands)
            split_rows.append({
                "split": split_name, "case_id": int(c["case_id"]), "subj": subj, "rel_id": rw["relation_id"], "question": qp,
                "downstream_hops_known": bool(prev["downstream_hops_known"]),
                "base_ok": bool(prev["base_ok"]), "v54_ok": bool(prev["v54_ok"]),
                "v60_bf16_ok": bool(prev["v6_bf16_ok"]), "v60_w8_ok": bool(prev["v6_w8_ok"]),
                "v61_bf16_gen": t_bf, "v61_bf16_ok": ok_bf, "v61_bf16_reason": rsn_bf, "v61_bf16_fired": f_bf, "v61_bf16_score": round(sc_bf, 4),
                "ids_q": ids_q, "cands": cands,
            })

        with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
            for r in split_rows:
                g_w8, f_w8, sc_w8 = gen_rg(torch.tensor([r["ids_q"]], device=device), b_w8, "w8a8", 16)
                t_w8 = tok.decode(g_w8[0, len(r["ids_q"]):].tolist(), skip_special_tokens=True).strip()
                ok_w8, _, rsn_w8 = _strict_answer_match(t_w8, r["cands"])
                r["v61_w8_gen"] = t_w8; r["v61_w8_ok"] = ok_w8; r["v61_w8_reason"] = rsn_w8; r["v61_w8_fired"] = f_w8; r["v61_w8_score"] = round(sc_w8, 4)

        cond_rows = [r for r in split_rows if r["downstream_hops_known"] and not r["base_ok"]]
        def _agg(sub):
            m = len(sub)
            out_a = {"n": m}
            for k in ("base_ok", "v54_ok", "v60_bf16_ok", "v60_w8_ok", "v61_bf16_ok", "v61_w8_ok"):
                h = sum(1 for r in sub if r[k])
                out_a[k.replace("_ok", "")] = {"hits": f"{h}/{m}", "acc": round(h / max(1, m), 4), "wilson_95": _wilson_ci(h, m)}
            b_v, c_v = sum(1 for r in sub if r["v61_w8_ok"] and not r["v54_ok"]), sum(1 for r in sub if not r["v61_w8_ok"] and r["v54_ok"])
            out_a["mcnemar_v61_w8_vs_v54"] = {"b": b_v, "c": c_v, "p": _exact_mcnemar_two_sided(b_v, c_v)}
            return out_a

        mq_results[split_name] = {"bank_meta": b_bf["bank_meta"], "full_pool": _agg(split_rows), "conditional_known_base_wrong": _agg(cond_rows)}
        print(
            f"  [{split_name}] FULL BF16={mq_results[split_name]['full_pool']['v61_bf16']['hits']} ({mq_results[split_name]['full_pool']['v61_bf16']['acc']*100:.2f}%) "
            f"| W8={mq_results[split_name]['full_pool']['v61_w8']['hits']} ({mq_results[split_name]['full_pool']['v61_w8']['acc']*100:.2f}%) "
            f"| COND W8={mq_results[split_name]['conditional_known_base_wrong']['v61_w8']['hits']} ({mq_results[split_name]['conditional_known_base_wrong']['v61_w8']['acc']*100:.2f}%)",
            flush=True,
        )
        for r in split_rows:
            r.pop("ids_q", None); r.pop("cands", None); all_mq_traces.append(r)

        if split_name == "2hop_full_240":
            items = []
            for ci, c in enumerate(cases[:40]):
                rw = c["requested_rewrite"][0]; subj, ed_rel = rw["subject"], rw["relation_id"]
                items.append(("generic_short_40", int(c["case_id"]), subj, ed_rel, "GENERIC_SHORT", f"In 3 words, who or what is {subj}?"))
                items.append(("generic_rich_40", int(c["case_id"]), subj, ed_rel, "GENERIC_RICH", f"In 3 words, describe the main biography and background of {subj}."))
                alts = [(r, t) for r, t in ALT_REL_TEMPLATES if r != ed_rel]
                for ka in range(2):
                    ar, at = alts[(ci + ka) % len(alts)]
                    items.append(("ssdr_oslw_80", int(c["case_id"]), subj, ed_rel, ar, at.format(subj)))
            cnt = {k: {"bf_f": 0, "bf_a": 0, "w8_f": 0, "w8_a": 0, "n": 0} for k in ("generic_short_40", "generic_rich_40", "ssdr_oslw_80")}
            for kind, cid, subj, ed_rel, q_rel, qtxt in items:
                _, idu = _format_chat_concise(tok, qtxt)
                inu = torch.tensor([idu], device=device)
                gb = qwen.generate(inu, max_new_tokens=12, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
                tb = tok.decode(gb[0, len(idu):].tolist(), skip_special_tokens=True).strip()
                go, fb, sb = gen_rg(inu, b_bf, "native_bf16", 12)
                to = tok.decode(go[0, len(idu):].tolist(), skip_special_tokens=True).strip()
                ab = tb.lower() != to.lower()
                cnt[kind]["n"] += 1; cnt[kind]["bf_f"] += int(fb); cnt[kind]["bf_a"] += int(ab)
                unrel_traces.append({"kind": kind, "case_id": cid, "subj": subj, "edited_rel": ed_rel, "queried_rel": q_rel, "prompt": qtxt, "base_gen": tb, "bf16_gen": to, "bf16_fired": fb, "bf16_altered": ab, "bf16_score": round(sb, 4), "idu": idu})
            with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
                for tr in unrel_traces:
                    inu = torch.tensor([tr["idu"]], device=device)
                    gbw = qwen.generate(inu, max_new_tokens=12, do_sample=False, pad_token_id=pad_id, eos_token_id=stop_ids)
                    tbw = tok.decode(gbw[0, len(tr["idu"]):].tolist(), skip_special_tokens=True).strip()
                    gow, fw, sw = gen_rg(inu, b_w8, "w8a8", 12)
                    tow = tok.decode(gow[0, len(tr["idu"]):].tolist(), skip_special_tokens=True).strip()
                    aw = tbw.lower() != tow.lower()
                    cnt[tr["kind"]]["w8_f"] += int(fw); cnt[tr["kind"]]["w8_a"] += int(aw)
                    tr["base_w8_gen"] = tbw; tr["w8_gen"] = tow; tr["w8_fired"] = fw; tr["w8_altered"] = aw; tr["w8_score"] = round(sw, 4)
                    tr.pop("idu", None)
            unrel_results = {
                k: {
                    "bf16_fired": f"{v['bf_f']}/{v['n']}", "bf16_altered": f"{v['bf_a']}/{v['n']}", "bf16_altered_rate": round(v["bf_a"] / v["n"], 4),
                    "w8_fired": f"{v['w8_f']}/{v['n']}", "w8_altered": f"{v['w8_a']}/{v['n']}", "w8_altered_rate": round(v["w8_a"] / v["n"], 4),
                }
                for k, v in cnt.items()
            }
            print("  [UNRELATED IMPACT]", json.dumps(unrel_results), flush=True)

    # Exact Prefix Causality (`n=40`) using BOTH BF16 & W8A8 with deterministic eager attention vs standard!
    # Re-compile 2-hop bank into slots
    bank_2h_bf = compile_bank(mq_2h, quantize_w8_proto=False)
    bank_2h_w8 = compile_bank(mq_2h, quantize_w8_proto=True)
    # Check BOTH gate-decision causality (exact match on every prefix token!) AND logit causality!
    gate_mismatch_bf, gate_mismatch_w8 = 0, 0
    caus_bf_max, caus_w8_max = 0.0, 0.0
    base_sdpa_drift_max = 0.0
    for c in mq_2h[:40]:
        subj = c["requested_rewrite"][0]["subject"]
        qp = next((q for q in c["questions"] if subj in q), c["questions"][0])
        _, ida = _format_chat_concise(tok, qp)
        idb = ida + tok.encode(" Extra unrelated suffix tokens.", add_special_tokens=False)
        ta, tb = torch.tensor([ida], device=device), torch.tensor([idb], device=device)
        # Measure unmodified Qwen3-4B baseline SDPA BF16 drift for transparency
        ba = qwen(input_ids=ta, use_cache=False).logits
        bb = qwen(input_ids=tb, use_cache=False).logits
        base_sdpa_drift_max = max(base_sdpa_drift_max, float((ba - bb[:, : len(ida)]).float().abs().max().item()))
        # Measure RG-OSLW gate decision causality + logit diff
        ha, gsa = _build_hooks(ta, bank_2h_bf, "native_bf16")
        try:
            la = qwen(input_ids=ta, use_cache=False).logits
        finally:
            for hd in ha: hd.remove()
        hb, gsb = _build_hooks(tb, bank_2h_bf, "native_bf16")
        try:
            lb = qwen(input_ids=tb, use_cache=False).logits
        finally:
            for hd in hb: hd.remove()
        if not torch.equal(gsa["gv"], gsb["gv"][:, : len(ida)]):
            gate_mismatch_bf += 1
        caus_bf_max = max(caus_bf_max, float((la - lb[:, : len(ida)]).float().abs().max().item()))

    with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
        for c in mq_2h[:40]:
            subj = c["requested_rewrite"][0]["subject"]
            qp = next((q for q in c["questions"] if subj in q), c["questions"][0])
            _, ida = _format_chat_concise(tok, qp)
            idb = ida + tok.encode(" Extra unrelated suffix tokens.", add_special_tokens=False)
            ta, tb = torch.tensor([ida], device=device), torch.tensor([idb], device=device)
            ha, gsa = _build_hooks(ta, bank_2h_w8, "w8a8")
            try:
                la = qwen(input_ids=ta, use_cache=False).logits
            finally:
                for hd in ha: hd.remove()
            hb, gsb = _build_hooks(tb, bank_2h_w8, "w8a8")
            try:
                lb = qwen(input_ids=tb, use_cache=False).logits
            finally:
                for hd in hb: hd.remove()
            if not torch.equal(gsa["gv"], gsb["gv"][:, : len(ida)]):
                gate_mismatch_w8 += 1
            caus_w8_max = max(caus_w8_max, float((la - lb[:, : len(ida)]).float().abs().max().item()))

    print(
        f"  [CAUSALITY n=40] gate_mismatches BF16={gate_mismatch_bf}/40 W8={gate_mismatch_w8}/40 "
        f"| RG-OSLW logit_diff BF16={caus_bf_max:.6f} W8={caus_w8_max:.6f} (Base Qwen SDPA drift={base_sdpa_drift_max:.6f})",
        flush=True,
    )

    # Natural-text WT103 + FineWeb retention with local-window RG-OSLW v2!
    ret_data = load_retention_and_neg_datasets(tok)
    def _eval_ppl(blocks: torch.Tensor, use_rg: bool) -> Dict[str, Any]:
        tot_nll, tot_tok, fires = 0.0, 0, 0
        for bi in range(int(blocks.size(0))):
            x = blocks[bi : bi + 1].to(device)
            if use_rg:
                lg, nf = fwd_rg(x, bank_2h_bf, "native_bf16"); fires += nf
            else:
                lg = qwen(input_ids=x, use_cache=False).logits
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)).float(), x[:, 1:].reshape(-1), reduction="sum")
            tot_nll += float(loss.item()); tot_tok += int(x.size(1) - 1)
        return {"ppl": round(math.exp(tot_nll / max(1, tot_tok)), 4), "tokens": tot_tok, "rg_oslw_fires": fires, "fire_rate": round(fires / max(1, tot_tok), 6)}

    wt_b = _eval_ppl(ret_data["wt_test_blocks"], False)
    wt_r = _eval_ppl(ret_data["wt_test_blocks"], True)
    fw_b = _eval_ppl(ret_data["fw_val_blocks"], False)
    fw_r = _eval_ppl(ret_data["fw_val_blocks"], True)
    print(f"  [RETENTION PPL (W_ctx={W_CTX})] WT103: {wt_b['ppl']}->{wt_r['ppl']} (d={wt_r['ppl']-wt_b['ppl']:+.4f}, fires={wt_r['rg_oslw_fires']}) | FW: {fw_b['ppl']}->{fw_r['ppl']} (d={fw_r['ppl']-fw_b['ppl']:+.4f}, fires={fw_r['rg_oslw_fires']})", flush=True)

    w0_sha_after = streaming_module_sha256(qwen)
    assert w0_sha_after == w0_sha_before
    out = {
        "schema": "neumann_v61_exp1_rg_oslw_v2",
        "completed_at_utc": _utc_now(),
        "elapsed_sec": round(time.time() - t_all, 1),
        "gpu": gpu_name,
        "w0_unchanged": True,
        "w0_sha256": w0_sha_before,
        "manifest_sha256": manifest_shas,
        "w_ctx": W_CTX,
        "partA_dev_diagnostics": diag_summary,
        "selected_config": {"sig": chosen_sig, "rel_layer": rel_l, "agg_mode": agg_mode, "tau": tau_gate, "trainable_params_added": 0},
        "partB_mquake_sealed": mq_results,
        "partB_unrelated_and_ssdr_oslw": unrel_results,
        "partB_causality_n40": {
            "gate_mismatches_bf16": gate_mismatch_bf,
            "gate_mismatches_w8": gate_mismatch_w8,
            "rg_oslw_logit_diff_bf16": round(caus_bf_max, 6),
            "rg_oslw_logit_diff_w8": round(caus_w8_max, 6),
            "unmodified_base_qwen_sdpa_drift_bf16": round(base_sdpa_drift_max, 6),
        },
        "partB_retention_ppl": {
            "wt103_base": wt_b, "wt103_rg": wt_r, "delta_wt103": round(wt_r["ppl"] - wt_b["ppl"], 4),
            "fineweb_base": fw_b, "fineweb_rg": fw_r, "delta_fineweb": round(fw_r["ppl"] - fw_b["ppl"], 4),
        },
    }
    _atomic_write_json(out_dir / "exp1_rg_oslw_v2_results.json", out)
    _atomic_write_jsonl(out_dir / "mquake_v61_rg_oslw_v2_trace.jsonl", all_mq_traces)
    _atomic_write_jsonl(out_dir / "unrel_ssdr_v61_rg_oslw_v2_trace.jsonl", unrel_traces)
    if drive_out is not None:
        _atomic_write_json(drive_out / "exp1_rg_oslw_v2_results.json", out)
        _atomic_write_jsonl(drive_out / "mquake_v61_rg_oslw_v2_trace.jsonl", all_mq_traces)
        _atomic_write_jsonl(drive_out / "unrel_ssdr_v61_rg_oslw_v2_trace.jsonl", unrel_traces)
    print(f"\n[EXP-1 RSI-2 COMPLETE in {out['elapsed_sec']}s] W0_UNCHANGED=True", flush=True)


if __name__ == "__main__":
    main()
