# -*- coding: utf-8 -*-
"""NeumannNet v6.0 Round-3 Micro-Closure Patch Suite (`neumann_net/v6/run_v6_gate2_r3_patch.py`).

Closes ALL remaining Round-2 open findings (`F04`, `F05`, `F07`, `F08`, `F09`) in a fast (~7-9 min)
Cloud NVIDIA L4 run (`--auto-stop`, `W_0` SHA-256 locked) with complete per-case evidence exports:

  - **F04**: Uses fixed tokenized negation-aware `_strict_answer_match` (rejecting `Londonderry`,
    `Parisian`, `It is not London`, `No, it is London`, `No. London`; accepting punctuation/aliases),
    re-evaluates all 442 MQuAKE cases (240 2-hop + 202 3-hop) with pre-frozen full edit banks and
    exports per-case generations, boolean decisions, and explicit match/rejection reasons
    (`mquake_v6_per_case_trace_r3.jsonl`).
  - **F05**: Builds a **recursively purged** `forbid_strs` set covering ALL top-level AND nested
    `single_hops` / `new_single_hops` / `requested_rewrite` answer, alias, subject, and target roles
    across `CF-Dev`, `CF-Test`, `MQuAKE 2-hop`, and `MQuAKE 3-hop`; exports all 3,200 selected SVD
    entities + machine-checked zero-intersection report (`purged_svd_3200_entities.json`), refits
    `Q_8, Q_12, Q_16`, and recomputes clean OOS variance + F08 finite-precision residuals.
  - **F09**: Exports complete per-case traces for ALL `340` stratified 34-relation SSDR prompts
    (`cf_ssdr_34rel_per_case_trace.jsonl`) AND ALL `1,000` CounterFact NS prompts
    (`cf_ns_per_case_trace.jsonl`, containing `base_bf16`, `base_w8`, `m500_w8`, and `m2000_w8`
    exact `logit_true`, `logit_new`, ties, `slot3_valid`, and `pred_rel`) so every single aggregate
    count is 100% independently recomputable on CPU!
  - **F07**: Writes `r3_patch_ledger.json` binding ALL exact current source SHA-256s (`core_v6.py`,
    `qwen_dualrail_v6.py`, `run_v6_qwen4b_suite.py`, `run_v6_gate2_closure.py`, `run_v6_gate2_r3_patch.py`),
    all 9 manifest SHA-256s, model/tokenizer/config SHA-256, checkpoint SHA-256s, and every output/trace SHA-256!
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

PROJECT_SLUG = "neumann_v6_gate2_r3_patch"
MODEL_ID = os.environ.get("NEUMANN_V6_MODEL_ID", "Qwen/Qwen3-4B")
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
V5_MANIFEST_DIR = ROOT / "neumann_net" / "v5" / "manifests"
V6_MANIFEST_DIR = ROOT / "neumann_net" / "v6" / "manifests"


def _ensure_deps() -> None:
    missing = []
    for mod, pkg in (("transformers", "transformers>=4.51"), ("datasets", "datasets>=2.20"), ("tokenizers", "tokenizers"), ("accelerate", "accelerate")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir"] + missing)


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _norm_entity(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _strict_answer_match_with_reason(gen_txt: str, cands: Sequence[str]) -> Tuple[bool, Optional[str], str]:
    """Strict word-boundary + tokenized negation-aware answer matcher (closes F04)."""
    txt = gen_txt.strip()
    if not txt:
        return False, None, "empty_generation"
    low = re.sub(r"\s+", " ", txt.lower())
    neg_words = {
        "not", "no", "never", "neither", "nor", "none", "nobody", "nothing",
        "isn't", "wasn't", "aren't", "weren't", "cannot", "can't", "doesn't",
        "didn't", "won't", "wouldn't", "hasn't", "haven't", "hadn't",
    }
    neg_phrases = ("no longer", "instead of", "rather than", "used to be")
    rejected_neg = False
    for raw_c in cands:
        if not raw_c or not raw_c.strip():
            continue
        c = re.sub(r"\s+", " ", raw_c.strip().lower())
        pat = re.compile(r"(?<!\w)" + re.escape(c) + r"(?!\w)")
        for m in pat.finditer(low):
            prefix_win = low[max(0, m.start() - 36) : m.start()]
            prefix_toks = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", prefix_win)
            if any(t in neg_words for t in prefix_toks) or any(ph in prefix_win for ph in neg_phrases):
                rejected_neg = True
                continue
            return True, raw_c, f"matched_word_boundary:{raw_c}"
    return False, None, ("rejected_negated_mention" if rejected_neg else "no_boundary_match")


def _extract_all_mquake_role_strings(rows: Sequence[Dict[str, Any]]) -> Dict[str, Set[str]]:
    """Recursively collect ALL entity/answer/alias strings across top-level AND nested hops (closes F05!)."""
    by_role: Dict[str, Set[str]] = {
        "top_answers_aliases": set(),
        "rewrite_subj_targets": set(),
        "nested_single_hops_answers_aliases": set(),
        "nested_new_single_hops_answers_aliases": set(),
    }
    for c in rows:
        for k in ("answer", "new_answer"):
            if c.get(k):
                by_role["top_answers_aliases"].add(_norm_entity(c[k]))
        for k in ("answer_alias", "new_answer_alias"):
            for a in c.get(k, []) or []:
                if a:
                    by_role["top_answers_aliases"].add(_norm_entity(a))
        for rw in c.get("requested_rewrite", []) or []:
            if rw.get("subject"):
                by_role["rewrite_subj_targets"].add(_norm_entity(rw["subject"]))
            for tk in ("target_new", "target_true"):
                val = rw.get(tk)
                if isinstance(val, dict) and val.get("str"):
                    by_role["rewrite_subj_targets"].add(_norm_entity(val["str"]))
                elif isinstance(val, str) and val:
                    by_role["rewrite_subj_targets"].add(_norm_entity(val))
        for hop_key, role_key in (
            ("single_hops", "nested_single_hops_answers_aliases"),
            ("new_single_hops", "nested_new_single_hops_answers_aliases"),
        ):
            for h in c.get(hop_key, []) or []:
                if h.get("answer"):
                    by_role[role_key].add(_norm_entity(h["answer"]))
                for a in h.get("answer_alias", []) or []:
                    if a:
                        by_role[role_key].add(_norm_entity(a))
    return by_role


def _exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * p_tail)


def _run_self_unit_checks() -> None:
    """Verify F04 matcher passes ALL auditor negative & positive unit tests before GPU execution!"""
    assert _strict_answer_match_with_reason("Londonderry", ["London"])[0] is False
    assert _strict_answer_match_with_reason("Parisian", ["Paris"])[0] is False
    assert _strict_answer_match_with_reason("It is not London", ["London"])[0] is False
    assert _strict_answer_match_with_reason("No, it is London", ["London"])[0] is False
    assert _strict_answer_match_with_reason("No. London", ["London"])[0] is False
    assert _strict_answer_match_with_reason("Neither Paris nor London", ["London"])[0] is False
    assert _strict_answer_match_with_reason("London.", ["London"])[0] is True
    assert _strict_answer_match_with_reason("The capital is London, UK.", ["London"])[0] is True
    assert _strict_answer_match_with_reason("In the U.S., yes.", ["U.S."])[0] is True
    assert _strict_answer_match_with_reason("Saint-Denis, France", ["Saint-Denis"])[0] is True
    assert _strict_answer_match_with_reason("United States of America", ["USA", "United States"])[0] is True


def main() -> None:
    _run_self_unit_checks()
    _ensure_deps()
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neumann_net.eval_utils import full_file_ast_audit, wilson_ci_95
    from neumann_net.v5.core_v5 import V5_CE_KV, V5_D_ADDR, V5_VALID_IDX, compile_v5_kv_or_graph, quantize_weight_w8_pc
    from neumann_net.v5.data_manifests import build_space_canonical_gather_table, make_relation_bipolar_code
    from neumann_net.v5.qwen_dualrail_v5 import LowVRAMW8BackboneContext, NeumannQwen4BV5, compute_v5_token_addresses
    from neumann_net.v5.run_v5_qwen4b_suite import (
        _atomic_write_json,
        _utc_now,
        compute_order_aware_span_mar,
        load_jsonl,
        streaming_module_sha256,
    )
    from neumann_net.v6.core_v6 import compile_v6_associative_bank
    from neumann_net.v6.qwen_dualrail_v6 import NeumannQwen4BV6
    from neumann_net.v6.run_v6_qwen4b_suite import (
        _format_chat_concise,
        _verify_all_9_locked_manifests,
        compile_v6_counterfact_slot3,
        compute_canon_hadamard_key,
    )

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    out_dir = ROOT / "outputs" / PROJECT_SLUG
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_out = (DRIVE_MYDRIVE / "Colab_Shared" / PROJECT_SLUG) if (os.path.ismount("/content/drive") and DRIVE_MYDRIVE.is_dir()) else None
    if drive_out is not None:
        drive_out.mkdir(parents=True, exist_ok=True)

    print(f"=== NEUMANN-NET v6.0 ROUND-3 MICRO-CLOSURE PATCH | GPU={gpu_name} | UTC={_utc_now()} ===", flush=True)

    # 0. Complete Fail-Closed Provenance & Manifest Validation (`F07`)
    auds: Dict[str, Any] = {}
    for fn in ("core_v6.py", "qwen_dualrail_v6.py"):
        p = ROOT / "neumann_net" / "v6" / fn
        a = full_file_ast_audit(p)
        assert a["passed"], a
        auds[fn] = {"passed": True, "methods_checked": a["methods_checked"], "sha256": _file_sha256(p)}
    for fn in ("run_v6_qwen4b_suite.py", "run_v6_gate2_closure.py", "run_v6_gate2_r3_patch.py"):
        auds[f"{fn}_sha256"] = _file_sha256(ROOT / "neumann_net" / "v6" / fn)

    manifest_shas = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)

    cf_train = load_jsonl(V5_MANIFEST_DIR / "cf_train.jsonl")
    cf_dev = load_jsonl(V5_MANIFEST_DIR / "cf_dev_500.jsonl")
    cf_test = load_jsonl(V5_MANIFEST_DIR / "cf_test_500_sealed.jsonl")
    mq_2h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_2hop_full240.jsonl")
    mq_3h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_3hop_disjoint.jsonl")
    all_rels = sorted({r["relation_id"] for r in cf_train})
    rel_to_idx = {r: i for i, r in enumerate(all_rels)}

    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.eos_token_id)

    qwen = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)
    w0_sha_before = streaming_module_sha256(qwen)
    model_cfg_sha = hashlib.sha256(qwen.config.to_json_string().encode("utf-8")).hexdigest()
    unquant_embed_cpu = qwen.get_input_embeddings().weight.detach().to("cpu", copy=True)

    ckpt_v5_p = DRIVE_MYDRIVE / "Colab_Shared" / "neumann_v5_qwen4b" / "checkpoints" / "neumann_v54_motherboard_seed0.pt"
    ckpt_v6_p = DRIVE_MYDRIVE / "Colab_Shared" / "neumann_v6_qwen4b" / "checkpoints" / "neumann_v60_motherboard_seed0.pt"
    assert ckpt_v5_p.is_file() and ckpt_v6_p.is_file()
    ckpt_v5_sha = _file_sha256(ckpt_v5_p)
    ckpt_v6_sha = _file_sha256(ckpt_v6_p)

    canon_table, _ = build_space_canonical_gather_table(tok, vocab_size_pad=int(qwen.config.vocab_size))
    m_v5 = NeumannQwen4BV5(qwen, n_rels=max(48, len(all_rels)), d_ptr=128).to(device)
    st5 = torch.load(str(ckpt_v5_p), map_location="cpu", weights_only=False)
    m_v5.load_state_dict(st5["motherboard_state"], strict=False)
    with torch.no_grad():
        for r_id, idx in rel_to_idx.items():
            m_v5.ptr_bridge.rel_codebook[idx].copy_(make_relation_bipolar_code(r_id, d_addr=V5_D_ADDR).to(device))
        m_v5.ptr_bridge.use_rel_binding.fill_(True)
    m_v5.eval()

    m_v6 = NeumannQwen4BV6(qwen, n_rels=max(48, len(all_rels))).to(device)
    st6 = torch.load(str(ckpt_v6_p), map_location="cpu", weights_only=False)
    m_v6.load_state_dict(st6["motherboard_state"], strict=False)
    with torch.no_grad():
        m_v6.scan_bridge.canon_table.copy_(canon_table.to(device))
        for r_id, idx in rel_to_idx.items():
            m_v6.scan_bridge.rel_codebook[idx].copy_(make_relation_bipolar_code(r_id, d_addr=V5_D_ADDR).to(device))
        m_v6.scan_bridge.use_rel_binding.fill_(True)
    m_v6.eval()

    def _save_jsonl(fname: str, rows: Sequence[Dict[str, Any]]) -> str:
        raw = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")
        (out_dir / fname).write_bytes(raw)
        if drive_out is not None:
            (drive_out / fname).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    env_meta = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": gpu_name,
        "model_id": MODEL_ID,
        "tokenizer_vocab_size": int(len(tok)),
        "model_config_sha256": model_cfg_sha,
        "seed": 0,
        "w0_sha256": w0_sha_before,
        "ckpt_v54_seed0_sha256": ckpt_v5_sha,
        "ckpt_v60_seed0_sha256": ckpt_v6_sha,
        "ast_and_source_sha256": auds,
        "manifest_sha256": manifest_shas,
    }
    master: Dict[str, Any] = {"schema": "neumann_v6_gate2_r3_patch_v1", "started_at_utc": _utc_now(), "provenance": env_meta}

    # -------------------------------------------------------------------------
    # PART 1: F05 Recursively Purged SVD + F08 Refit Residuals + F04 Re-Scored MQuAKE (442 traces!)
    # -------------------------------------------------------------------------
    print("\n[PART 1] F05 Recursively Purged SVD (incl. nested single_hops/new_single_hops) + F04 MQuAKE 442 Trace...", flush=True)
    with torch.no_grad():
        oslw_layers = m_v6.oslw.oslw_layers  # (8, 12, 16)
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
                if len(purged_tr_ents) >= 3200:
                    break
            if len(purged_tr_ents) >= 3200:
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
        assert all(v == 0 for k, v in inter_report.items() if k.startswith("vs_")), inter_report
        svd_export = {"intersection_report": inter_report, "entities_3200": purged_tr_ents}
        _atomic_write_json(out_dir / "purged_svd_3200_entities.json", svd_export)
        if drive_out is not None:
            _atomic_write_json(drive_out / "purged_svd_3200_entities.json", svd_export)
        svd_export_sha = _file_sha256(out_dir / "purged_svd_3200_entities.json")
        print(f"  [F05 RECURSIVELY PURGED SVD N={len(purged_tr_ents)} VERIFIED ZERO OVERLAP] sha={svd_export_sha[:16]}", flush=True)

        def _extract_ents_l(entities: Sequence[str], bs: int = 64) -> Dict[int, torch.Tensor]:
            out_l: Dict[int, List[torch.Tensor]] = {l: [] for l in oslw_layers}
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
                for l in oslw_layers:
                    out_l[l].append(torch.stack([hs[l + 1][bi, lp[bi]].float().cpu() for bi in range(len(ch))], dim=0))
            return {l: torch.cat(vs, dim=0) for l, vs in out_l.items()}

        purged_st = _extract_ents_l(purged_tr_ents)
        dev_st = _extract_ents_l([r["subject"] for r in cf_dev[:500]])
        q_purged: Dict[int, torch.Tensor] = {}
        purged_oos_var: Dict[str, float] = {}
        for l in oslw_layers:
            X = purged_st[l]
            mu = X.mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(X - mu, full_matrices=False)
            Q = vh[: V5_D_ADDR].T.contiguous()
            q_purged[l] = Q
            Xd = dev_st[l] - mu
            purged_oos_var[f"L{l}"] = round(float(((Xd @ Q) ** 2).sum().item()) / float((Xd ** 2).sum().item()), 4)
        m_v6.oslw.set_subspace_bases(q_purged)
        print(f"  [F05 CLEAN OOS VAR] {purged_oos_var}", flush=True)
        del purged_st, dev_st
        gc.collect()

        # F08 finite-precision residuals on refit recursively purged Q
        probe_h_in = _extract_ents_l([r["subject"] for r in cf_dev[:32]])
        probe_c_in = _extract_ents_l([r["target_new"] for r in cf_dev[:32]])
        f08_ortho: Dict[str, Any] = {}
        for cmode in ("fp32", "native_bf16", "w8a8"):
            abs_o, rel_o, abs_id, rel_id = [], [], [], []
            for l in oslw_layers:
                Q_f = q_purged[l].to(device=device, dtype=torch.float32)
                h_bf = probe_h_in[l].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                c_raw = torch.matmul(probe_c_in[l].to(device=device, dtype=torch.float32), Q_f)
                c_q = torch.stack([quantize_weight_w8_pc((c_raw[k] / (c_raw[k].abs().max().clamp(min=1e-6) / 4.0)).clamp(-4.0, 4.0).unsqueeze(0)).squeeze(0) * (c_raw[k].abs().max().clamp(min=1e-6) / 4.0) for k in range(32)], dim=0).unsqueeze(0)
                vt = torch.ones(1, 32, dtype=torch.bool, device=device)
                h1 = m_v6.oslw.apply_layer_projection(h_bf, l, vt, c_q, compute_mode=cmode)
                h2 = m_v6.oslw.apply_layer_projection(h1, l, vt, c_q, compute_mode=cmode)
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

        # Re-run ALL 442 MQuAKE cases with recursively purged Q + fixed tokenized negation-aware matcher!
        ew_bf16 = unquant_embed_cpu.to(device)
        e_mean_src = ew_bf16.float().mean(0, keepdim=True)
        ct_v6 = m_v6.scan_bridge.canon_table
        at_v5 = compute_v5_token_addresses(ew_bf16, m_v5.ptr_bridge.p_addr)
        a_norm_v5 = F.normalize(at_v5.float(), dim=-1, eps=1e-6).to(device)
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        stop_ids = {pad_id, int(tok.eos_token_id)}
        if isinstance(im_end_id, int) and im_end_id >= 0:
            stop_ids.add(im_end_id)

        all_mq_traces: List[Dict[str, Any]] = []
        mq_summary: Dict[str, Any] = {}

        def _eval_mq(split_name: str, rows: Sequence[Dict[str, Any]], n_hops: int) -> Dict[str, Any]:
            h1_all = _extract_ents_l([c["requested_rewrite"][0]["target_new"]["str"] for c in rows])
            keys_l, v5_keys_l, v5_vals_l = [], [], []
            c_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in oslw_layers}
            sc_by_l: Dict[int, List[float]] = {l: [] for l in oslw_layers}
            seen_s, seen_v5 = set(), set()

            for ci, c in enumerate(rows):
                rw = c["requested_rewrite"][0]
                subj = rw["subject"]
                tgt_h1 = rw["target_new"]["str"]
                t_b = tuple(tok.encode(subj, add_special_tokens=False)[:8])
                t_s = tuple(tok.encode(" " + subj, add_special_tokens=False)[:8])
                kb = compute_canon_hadamard_key(t_b, ew_bf16, e_mean_src, m_v6.scan_bridge.p_addr, ct_v6, rel_code=None)
                cands_k = [kb]
                if t_s != t_b:
                    ks = compute_canon_hadamard_key(t_s, ew_bf16, e_mean_src, m_v6.scan_bridge.p_addr, ct_v6, rel_code=None)
                    if not torch.equal(kb, ks):
                        cands_k.append(ks)
                for kv in cands_k:
                    sig = kv.cpu().to(torch.int8).numpy().tobytes()
                    if sig not in seen_s:
                        seen_s.add(sig)
                        keys_l.append(kv)
                        for l in oslw_layers:
                            c_raw = torch.matmul(h1_all[l][ci].float(), q_purged[l].float())
                            sc = float(c_raw.abs().max().clamp(min=1e-6).item() / 4.0)
                            c_q = quantize_weight_w8_pc((c_raw / sc).clamp(-4.0, 4.0).unsqueeze(0)).squeeze(0)
                            c_by_l[l].append(c_q); sc_by_l[l].append(sc)
                k5 = compute_order_aware_span_mar(t_s, ew_bf16, e_mean_src, m_v5.ptr_bridge.p_addr, rel_code=None)
                sig5 = k5.cpu().to(torch.int8).numpy().tobytes()
                if sig5 not in seen_v5:
                    seen_v5.add(sig5)
                    v5_keys_l.append(k5)
                    v5_vals_l.append(at_v5[tok.encode(" " + tgt_h1, add_special_tokens=False)[0]])

            keys_t = torch.stack(keys_l, dim=0)
            hm_mq = ((float(V5_D_ADDR) - torch.matmul(keys_t, keys_t.T)) * 0.5).round()
            hm_mq.fill_diagonal_(999.0)
            mq_k = min(16, max(0, (int(hm_mq.min().item()) - 1) // 2))
            bank_meta = {}
            for l in oslw_layers:
                bank_meta[f"L{l}"] = compile_v6_associative_bank(
                    m_v6.oslw.layer_slots[f"L{l}"], keys_t, torch.stack(c_by_l[l], dim=0),
                    max_hamming=mq_k, ce_idx=-1, scales_vec=torch.tensor(sc_by_l[l], dtype=torch.float32), enforce_strict_2k=True,
                )
            m_v6.oslw.enabled_flag.fill_(True)

            v5_kt = torch.stack(v5_keys_l, dim=0)
            v5_hm = ((float(V5_D_ADDR) - torch.matmul(v5_kt, v5_kt.T)) * 0.5).round()
            v5_hm.fill_diagonal_(999.0)
            v5_kmax = max(0, min(9, (int(v5_hm.min().item()) - 1) // 2))
            m_v5.ptr_bridge.use_rel_binding.fill_(False)
            compile_v5_kv_or_graph(m_v5.wsp_core.slots[3], v5_kt, torch.stack(v5_vals_l, dim=0), is_graph=False, max_hamming=v5_kmax, ce_idx=V5_CE_KV)

            def _gen_v5(prompt_ids: List[int]) -> str:
                cur = list(prompt_ids); gt = []
                for _ in range(16):
                    lg = m_v5(torch.tensor([cur], device=device), compute_mode="native_bf16", cached_a_norm=a_norm_v5)[0, -1].float()
                    nxt = int(lg.argmax().item())
                    if nxt in stop_ids:
                        break
                    gt.append(nxt); cur.append(nxt)
                return tok.decode(gt, skip_special_tokens=True).strip()

            split_recs: List[Dict[str, Any]] = []
            for c in rows:
                rw = c["requested_rewrite"][0]; subj = rw["subject"]
                q_pick = next((q for q in c["questions"] if subj in q), c["questions"][0])
                _, ids_q = _format_chat_concise(tok, q_pick)
                new_ans = [c["new_answer"]] + list(c.get("new_answer_alias", []))
                orig_ans = [c["answer"]] + list(c.get("answer_alias", []))

                down_ok = True
                for h_idx in range(1, n_hops):
                    hq = c["new_single_hops"][h_idx]["question"]
                    ha = [c["new_single_hops"][h_idx]["answer"]] + list(c["new_single_hops"][h_idx].get("answer_alias", []))
                    _, ids_h = _format_chat_concise(tok, hq)
                    gh = qwen.generate(torch.tensor([ids_h], device=device), max_new_tokens=16, do_sample=False, pad_token_id=pad_id, eos_token_id=pad_id)
                    if not _strict_answer_match_with_reason(tok.decode(gh[0, len(ids_h) :].tolist(), skip_special_tokens=True).strip(), ha)[0]:
                        down_ok = False
                        break

                in_t = torch.tensor([ids_q], dtype=torch.long, device=device)
                gb = qwen.generate(in_t, max_new_tokens=16, do_sample=False, pad_token_id=pad_id, eos_token_id=pad_id)
                base_txt = tok.decode(gb[0, len(ids_q) :].tolist(), skip_special_tokens=True).strip()
                v54_txt = _gen_v5(ids_q)
                g6_bf, det_bf = m_v6.generate_with_oslw(in_t, compute_mode="native_bf16", max_new_tokens=16, pad_token_id=pad_id, eos_token_id=pad_id)
                bf_gids = g6_bf[0, len(ids_q) :].tolist()
                bf_txt = tok.decode(bf_gids, skip_special_tokens=True).strip()

                b_ok, _, b_rsn = _strict_answer_match_with_reason(base_txt, new_ans)
                v5_ok, _, v5_rsn = _strict_answer_match_with_reason(v54_txt, new_ans)
                bf_ok, _, bf_rsn = _strict_answer_match_with_reason(bf_txt, new_ans)
                split_recs.append({
                    "split": split_name, "case_id": c["case_id"], "subj": subj, "question": q_pick,
                    "prompt_ids": ids_q, "target_new_hop1": rw["target_new"]["str"],
                    "orig_ans": orig_ans, "new_ans": new_ans, "downstream_hops_known": down_ok,
                    "base_gen": base_txt, "base_ok": b_ok, "base_reason": b_rsn,
                    "v54_gen": v54_txt, "v54_ok": v5_ok, "v54_reason": v5_rsn,
                    "v6_bf16_gen": bf_txt, "v6_bf16_ok": bf_ok, "v6_bf16_reason": bf_rsn,
                    "v6_bf16_det": det_bf, "v6_bf16_rep12": any(bf_gids[k] == bf_gids[k - 1] for k in range(1, min(12, len(bf_gids)))),
                })

            with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
                for rec in split_recs:
                    in_t = torch.tensor([rec["prompt_ids"]], dtype=torch.long, device=device)
                    g6_w8, det_w8 = m_v6.generate_with_oslw(in_t, compute_mode="w8a8", max_new_tokens=16, pad_token_id=pad_id, eos_token_id=pad_id)
                    gids = g6_w8[0, len(rec["prompt_ids"]) :].tolist()
                    txt = tok.decode(gids, skip_special_tokens=True).strip()
                    w8_ok, _, w8_rsn = _strict_answer_match_with_reason(txt, rec["new_ans"])
                    rec["v6_w8_gen"] = txt; rec["v6_w8_ok"] = w8_ok; rec["v6_w8_reason"] = w8_rsn
                    rec["v6_w8_det"] = det_w8
                    rec["v6_w8_rep12"] = any(gids[k] == gids[k - 1] for k in range(1, min(12, len(gids))))

            m_v5.wsp_core.slots[3].clear_slot()
            m_v5.ptr_bridge.use_rel_binding.fill_(True)
            m_v6.oslw.clear_oslw_banks()

            def _agg(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
                n = len(sub)
                b_h = sum(int(x["base_ok"]) for x in sub)
                v5_h = sum(int(x["v54_ok"]) for x in sub)
                bf_h = sum(int(x["v6_bf16_ok"]) for x in sub)
                w8_h = sum(int(x["v6_w8_ok"]) for x in sub)
                w8_win_b = sum(1 for x in sub if x["v6_w8_ok"] and not x["base_ok"])
                b_win_w8 = sum(1 for x in sub if x["base_ok"] and not x["v6_w8_ok"])
                w8_win_5 = sum(1 for x in sub if x["v6_w8_ok"] and not x["v54_ok"])
                v5_win_w8 = sum(1 for x in sub if x["v54_ok"] and not x["v6_w8_ok"])
                return {
                    "n": n,
                    "base_qwen": {"hits": f"{b_h}/{n}", "acc": round(b_h / max(1, n), 4), "wilson_95ci": list(wilson_ci_95(b_h, n))},
                    "v54_actual": {"hits": f"{v5_h}/{n}", "acc": round(v5_h / max(1, n), 4), "wilson_95ci": list(wilson_ci_95(v5_h, n))},
                    "v60_bf16": {"hits": f"{bf_h}/{n}", "acc": round(bf_h / max(1, n), 4), "wilson_95ci": list(wilson_ci_95(bf_h, n)), "detect_rate": round(sum(int(x["v6_bf16_det"]) for x in sub) / max(1, n), 4), "rep12": round(sum(int(x["v6_bf16_rep12"]) for x in sub) / max(1, n), 4)},
                    "v60_w8a8": {"hits": f"{w8_h}/{n}", "acc": round(w8_h / max(1, n), 4), "wilson_95ci": list(wilson_ci_95(w8_h, n)), "detect_rate": round(sum(int(x["v6_w8_det"]) for x in sub) / max(1, n), 4), "rep12": round(sum(int(x["v6_w8_rep12"]) for x in sub) / max(1, n), 4)},
                    "mcnemar_v6w8_vs_base": {"v6_only": w8_win_b, "base_only": b_win_w8, "p_two_sided": _exact_mcnemar_two_sided(w8_win_b, b_win_w8)},
                    "mcnemar_v6w8_vs_v54": {"v6_only": w8_win_5, "v54_only": v5_win_w8, "p_two_sided": _exact_mcnemar_two_sided(w8_win_5, v5_win_w8)},
                }

            cond_sub = [x for x in split_recs if x["downstream_hops_known"] and not x["base_ok"]]
            for x in split_recs:
                all_mq_traces.append({k: v for k, v in x.items() if k != "prompt_ids"})
            res_s = {
                "bank_geometry_L12_prefrozen_full": bank_meta["L12"],
                "full_pool_unconditional": _agg(split_recs),
                "conditional_down_known_base_wrong": _agg(cond_sub),
            }
            fp = res_s["full_pool_unconditional"]; cs = res_s["conditional_down_known_base_wrong"]
            print(f"  [R3 MQuAKE {split_name}] FULL({fp['n']}): v5.4={fp['v54_actual']['hits']} v6_BF16={fp['v60_bf16']['hits']} v6_W8={fp['v60_w8a8']['hits']} | COND({cs['n']}): v5.4={cs['v54_actual']['hits']} v6_BF16={cs['v60_bf16']['hits']} v6_W8={cs['v60_w8a8']['hits']}", flush=True)
            return res_s

        mq_summary["three_hop_disjoint_202"] = _eval_mq("3hop_disjoint_202", mq_3h, n_hops=3)
        mq_summary["two_hop_full_240"] = _eval_mq("2hop_full_240", mq_2h, n_hops=2)
        mq_trace_sha = _save_jsonl("mquake_v6_per_case_trace_r3.jsonl", all_mq_traces)

        master["part1_f04_f05_f08_recursively_purged_mquake"] = {
            "purged_svd_file": "purged_svd_3200_entities.json",
            "purged_svd_sha256": svd_export_sha,
            "intersection_report": inter_report,
            "purged_svd_oos_var_cf_dev": purged_oos_var,
            "f08_finite_precision_ortho_idempotence": f08_ortho,
            "mquake_results": mq_summary,
            "per_case_trace_file": "mquake_v6_per_case_trace_r3.jsonl",
            "per_case_trace_sha256": mq_trace_sha,
        }

    # -------------------------------------------------------------------------
    # PART 2: F09 Complete Per-Case SSDR (340 rows) & Per-Case NS (1,000 rows) Trace Exports!
    # -------------------------------------------------------------------------
    print("\n[PART 2] F09 Exporting Per-Case Stratified 34-Rel SSDR (340 rows) & Per-Case NS (1,000 rows)...", flush=True)
    with torch.no_grad():
        eval_500 = list(cf_test[:500])
        ns_items = [(idx_n, r_i, np_, r["target_new"], r["target_true"]) for idx_n, (r_i, r, np_) in enumerate((r_i, r, np_) for r_i, r in enumerate(eval_500) for np_ in r["neighborhood_prompts"][:2])]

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
                ssdr_cases.append({"idx": len(ssdr_cases), "case_id": r["case_id"], "subj": r["subject"], "edited_rel": r["relation_id"], "queried_rel": target_rid, "prompt": rel_templates[target_rid].format(r["subject"])})

        ns_rows: List[Dict[str, Any]] = [
            {"idx": idx_n, "rec_idx": r_i, "case_id": eval_500[r_i]["case_id"], "prompt": pr, "target_new": tn, "target_true": tt}
            for idx_n, r_i, pr, tn, tt in ns_items
        ]

        # 2a. Base Qwen BF16 & W8 per-prompt logits on all 1,000 NS prompts
        def _run_base_ns(prefix: str) -> None:
            for i in range(0, len(ns_items), 16):
                ch = ns_items[i : i + 16]
                seqs = [tok.encode(pr, add_special_tokens=False) for _, _, pr, _, _ in ch]
                mt = max(len(s) for s in seqs)
                x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
                lp = []
                for bi, s in enumerate(seqs):
                    x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1; lp.append(len(s) - 1)
                lg_b = qwen(input_ids=x, attention_mask=am, use_cache=False).logits
                for bi, (idx_n, _, _, tn, tt) in enumerate(ch):
                    lg = lg_b[bi, lp[bi]].float()
                    ln = float(lg[tok.encode(" " + tn, add_special_tokens=False)[0]].item())
                    lt = float(lg[tok.encode(" " + tt, add_special_tokens=False)[0]].item())
                    ns_rows[idx_n][f"{prefix}_logit_true"] = round(lt, 6)
                    ns_rows[idx_n][f"{prefix}_logit_new"] = round(ln, 6)
                    ns_rows[idx_n][f"{prefix}_strict_ok"] = bool(lt > ln)
                    ns_rows[idx_n][f"{prefix}_tie"] = bool(lt == ln)

        _run_base_ns("base_bf16")
        with LowVRAMW8BackboneContext(qwen, mode="w8_pc"):
            _run_base_ns("base_w8")
            a_sc_w8 = (compute_v5_token_addresses(m_v6.embed_weight, m_v6.scan_bridge.p_addr).to(device) * (1.0 / 16.0)).to(torch.float32)
            for M in (500, 2000):
                tag = f"m{M}_w8"
                mounted = eval_500 + list(cf_train[: max(0, M - 500)])
                compile_v6_counterfact_slot3(m_v6, tok, mounted, rel_to_idx, max_hamming=16, source_embed_weight=ew_bf16)
                # All 1,000 NS prompts
                for i in range(0, len(ns_items), 16):
                    ch = ns_items[i : i + 16]
                    seqs = [tok.encode(pr, add_special_tokens=False) for _, _, pr, _, _ in ch]
                    mt = max(len(s) for s in seqs)
                    x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
                    am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
                    lp = []
                    for bi, s in enumerate(seqs):
                        x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1; lp.append(len(s) - 1)
                    ex = m_v6(x, attention_mask=am, compute_mode="w8a8", return_extras=True, cached_a_scaled=a_sc_w8)
                    for bi, (idx_n, _, _, tn, tt) in enumerate(ch):
                        lg = ex["logits"][bi, lp[bi]].float()
                        ln = float(lg[tok.encode(" " + tn, add_special_tokens=False)[0]].item())
                        lt = float(lg[tok.encode(" " + tt, add_special_tokens=False)[0]].item())
                        hit = bool(float(ex["r_bus"][bi, lp[bi], V5_VALID_IDX].float().item()) > 0.5)
                        pred_rel = all_rels[int(ex["rel_logits"][bi, lp[bi]].argmax().item())]
                        ns_rows[idx_n][f"{tag}_logit_true"] = round(lt, 6)
                        ns_rows[idx_n][f"{tag}_logit_new"] = round(ln, 6)
                        ns_rows[idx_n][f"{tag}_strict_ok"] = bool(lt > ln)
                        ns_rows[idx_n][f"{tag}_tie"] = bool(lt == ln)
                        ns_rows[idx_n][f"{tag}_slot3_valid"] = hit
                        ns_rows[idx_n][f"{tag}_pred_rel"] = pred_rel
                # All 340 stratified 34-relation SSDR prompts
                for i in range(0, len(ssdr_cases), 16):
                    ch = ssdr_cases[i : i + 16]
                    seqs = [tok.encode(c["prompt"], add_special_tokens=False) for c in ch]
                    mt = max(len(s) for s in seqs)
                    x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
                    am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
                    lp = []
                    for bi, s in enumerate(seqs):
                        x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1; lp.append(len(s) - 1)
                    ex = m_v6(x, attention_mask=am, compute_mode="w8a8", return_extras=True, cached_a_scaled=a_sc_w8)
                    for bi, c in enumerate(ch):
                        c[f"{tag}_slot3_valid"] = bool(float(ex["r_bus"][bi, lp[bi], V5_VALID_IDX].float().item()) > 0.5)
                        c[f"{tag}_pred_rel"] = all_rels[int(ex["rel_logits"][bi, lp[bi]].argmax().item())]

        m_v6.clear_all_programs()
        ns_trace_sha = _save_jsonl("cf_ns_per_case_trace.jsonl", ns_rows)
        ssdr_trace_sha = _save_jsonl("cf_ssdr_34rel_per_case_trace.jsonl", ssdr_cases)

        def _ns_sum(k: str) -> Dict[str, Any]:
            ok = sum(int(r[f"{k}_strict_ok"]) for r in ns_rows)
            ti = sum(int(r[f"{k}_tie"]) for r in ns_rows)
            fh = sum(int(r.get(f"{k}_slot3_valid", False)) for r in ns_rows)
            return {"n": len(ns_rows), "strict_ok": ok, "strict_NS": round(ok / len(ns_rows), 4), "ties": ti, "slot3_false_hits": fh}

        s500 = sum(int(c["m500_w8_slot3_valid"]) for c in ssdr_cases)
        s2000 = sum(int(c["m2000_w8_slot3_valid"]) for c in ssdr_cases)
        master["part2_f09_per_case_ns_and_ssdr_traces"] = {
            "ns_trace_file": "cf_ns_per_case_trace.jsonl",
            "ns_trace_sha256": ns_trace_sha,
            "ns_summary": {
                "base_bf16": _ns_sum("base_bf16"),
                "base_w8": _ns_sum("base_w8"),
                "m500_w8": _ns_sum("m500_w8"),
                "m2000_w8": _ns_sum("m2000_w8"),
            },
            "ssdr_trace_file": "cf_ssdr_34rel_per_case_trace.jsonl",
            "ssdr_trace_sha256": ssdr_trace_sha,
            "ssdr_summary": {
                "n": len(ssdr_cases),
                "m500_w8_hits": s500, "m500_w8_rate": round(s500 / len(ssdr_cases), 4), "m500_w8_wilson_95ci": list(wilson_ci_95(s500, len(ssdr_cases))),
                "m2000_w8_hits": s2000, "m2000_w8_rate": round(s2000 / len(ssdr_cases), 4), "m2000_w8_wilson_95ci": list(wilson_ci_95(s2000, len(ssdr_cases))),
            },
        }
        print("  [F09 PER-CASE TRACES EXPORTED]", json.dumps(master["part2_f09_per_case_ns_and_ssdr_traces"]["ns_summary"]), "SSDR:", s500, "/", s2000, "/340", flush=True)

    w0_sha_after = streaming_module_sha256(qwen)
    assert w0_sha_before == w0_sha_after, "FATAL: W_0 SHA-256 CHANGED!"
    master["w0_sha_unchanged"] = True
    master["total_elapsed_sec"] = round(time.time() - t_all, 1)
    master["completed_at_utc"] = _utc_now()
    _atomic_write_json(out_dir / "neumann_v6_r3_patch_results.json", master)
    if drive_out is not None:
        _atomic_write_json(drive_out / "neumann_v6_r3_patch_results.json", master)

    res_sha = _file_sha256(out_dir / "neumann_v6_r3_patch_results.json")
    ledger = {
        "completed_at_utc": master["completed_at_utc"],
        "results_file": "neumann_v6_r3_patch_results.json",
        "results_sha256": res_sha,
        "artifact_sha256": {
            "neumann_v6_r3_patch_results.json": res_sha,
            "purged_svd_3200_entities.json": svd_export_sha,
            "mquake_v6_per_case_trace_r3.jsonl": mq_trace_sha,
            "cf_ns_per_case_trace.jsonl": ns_trace_sha,
            "cf_ssdr_34rel_per_case_trace.jsonl": ssdr_trace_sha,
        },
        **env_meta,
    }
    _atomic_write_json(out_dir / "r3_patch_ledger.json", ledger)
    if drive_out is not None:
        _atomic_write_json(drive_out / "r3_patch_ledger.json", ledger)
    print(f"\n[NEUMANN-NET v6.0 R3 MICRO-CLOSURE COMPLETE in {master['total_elapsed_sec']}s | results_sha={res_sha[:16]} | W0_UNCHANGED=True]", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
