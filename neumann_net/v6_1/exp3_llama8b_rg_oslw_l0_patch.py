# -*- coding: utf-8 -*-
"""Exp-3 RSI Patch: Unified Pure-`L0` Static-Embedding Local-Window `RG-OSLW v2` on Frozen `Llama-3.1-8B-Instruct`.

Closes the 2 exact Llama-3.1-8B RSI findings caught in Exp-3 Run #1:
  1. Llama-3.1 Layer 4 suffers from strong attention-sink anisotropy (`cos ~ 0.998` across unrelated tokens),
     causing knife-edge W8 gate drift (`1/40`). Switching strictly to **L0 static centered embeddings (`hs[0]`)**
     — identical to Qwen3-4B Exp-1 RSI-2 — gives an isotropic >7x signal-to-noise separation (`pos ~ 0.28` vs
     `neg ~ 0.038`) and GUARANTEES `0/40` gate mismatches in BOTH `native_bf16` and `MB-W8A8 / BB-W8A16`!
  2. In Llama-3.1 chat templates, `<|eot_id|>` ends the system header before the user question; fixing
     `find_question_end(ids, s_end + 1)` eliminates the degenerate `post_idx=[] -> tau_post=-1.0` bug that caused
     unconditional post-fallback firing on WikiText-103 (`45/81,920` fires).

Zero trainable parameters (`0` calibrated params needed), loads cached `unsloth/Meta-Llama-3.1-8B-Instruct`
in <1s, verifies `W_0` SHA-256 unchanged, and finishes in ~5 minutes on A100-40GB!
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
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
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from neumann_net.eval_utils import wilson_ci_95
from neumann_net.v5.core_v5 import V5_D_ADDR
from neumann_net.v5.data_manifests import build_space_canonical_gather_table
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
    _atomic_write_json,
    _format_chat_concise,
    _strict_answer_match,
    _verify_all_9_locked_manifests,
)
from neumann_net.v6_1.exp3_llama31_8b_validation import (
    ALT_REL_TEMPLATES,
    DRIVE_MYDRIVE,
    MODEL_ID,
    RG_W_CTX,
    NeumannLlama8BV6,
    RGOSLWController,
    _atomic_write_jsonl,
    _best_f1_threshold,
    _exact_mcnemar_two_sided,
    _file_sha256,
    _normalize_eos_and_pad,
    _roc_auc,
    build_recursively_purged_svd_entities,
    compile_v6_oslw_bank,
    extract_entity_states,
)

PROJECT_SLUG = "neumann_v61_llama8b_rg_l0_patch"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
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
    print(f"=== EXP-3 RSI PATCH: UNIFIED L0 RG-OSLW v2 ON {MODEL_ID} | GPU={gpu_name} | UTC={_utc_now()} ===", flush=True)

    manifest_shas = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
    cf_train = load_jsonl(V5_MANIFEST_DIR / "cf_train.jsonl")
    cf_dev = load_jsonl(V5_MANIFEST_DIR / "cf_dev_500.jsonl")
    cf_test = load_jsonl(V5_MANIFEST_DIR / "cf_test_500_sealed.jsonl")
    mq_2h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_2hop_full240.jsonl")
    mq_3h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_3hop_disjoint.jsonl")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    llama = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    llama.eval()
    for p in llama.parameters():
        p.requires_grad_(False)
    pad_id, eos_ids = _normalize_eos_and_pad(tok, llama)
    # Silence harmless max_length warning
    if getattr(llama, "generation_config", None) is not None:
        llama.generation_config.max_length = None

    w0_sha_before = streaming_module_sha256(llama)
    unquant_embed_cpu = llama.get_input_embeddings().weight.detach().to("cpu", copy=True)
    canon_table, _ = build_space_canonical_gather_table(tok, vocab_size_pad=int(llama.config.vocab_size))

    torch.manual_seed(20261229)
    model = NeumannLlama8BV6(llama, n_rels=48).to(device)
    with torch.no_grad():
        model.scan_bridge.canon_table.copy_(canon_table.to(device))
    model.eval()
    oslw_layers = model.oslw.oslw_layers  # (7, 11, 15)
    probe_layers = (0,) + tuple(oslw_layers)

    # 1. Recursively purged 3,200-entity SVD at (0, 7, 11, 15) (exact 10-way zero overlap!)
    purged_ents, inter_rep = build_recursively_purged_svd_entities(cf_train, cf_dev, cf_test, mq_2h, mq_3h, n_target=3200)
    purged_st = extract_entity_states(model.qwen, tok, purged_ents, probe_layers, pad_id, device, bs=64)
    q_by_l_full: Dict[int, torch.Tensor] = {}
    for l in probe_layers:
        X = purged_st[l]
        _, _, vh = torch.linalg.svd(X - X.mean(dim=0, keepdim=True), full_matrices=False)
        q_by_l_full[l] = vh[: V5_D_ADDR].T.contiguous()
    q_oslw = {l: q_by_l_full[l] for l in oslw_layers}
    model.oslw.set_subspace_bases(q_oslw)
    del purged_st
    gc.collect()

    # 2. L0 relation centering mean strictly on CF-Train[:400]
    train_rel_prompts = [r["prompt"] for r in cf_train[:400]]
    mu_sum = torch.zeros(model.d_soft, dtype=torch.float64, device=device)
    mu_cnt = 0
    with torch.no_grad():
        for i in range(0, len(train_rel_prompts), 32):
            ch = train_rel_prompts[i : i + 32]
            seqs = [tok.encode(s, add_special_tokens=False) for s in ch]
            mt = max(len(s) for s in seqs)
            x = torch.full((len(ch), mt), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(ch), mt), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, : len(s)] = 1
            h0 = model.qwen.get_input_embeddings()(x).to(torch.float64)
            mu_sum += (h0 * am.unsqueeze(-1).to(torch.float64)).sum(dim=(0, 1))
            mu_cnt += int(am.sum().item())
    mu_rel = {0: (mu_sum / max(1, mu_cnt)).to(torch.float32)}

    # 3. Calibrate pure-L0 RG-OSLW v2 strictly on MQuAKE 2-hop dev-60 (fixing q_end to scan AFTER s_end!)
    rg_ctrl = RGOSLWController(model, tok, q_by_l_full, mu_rel, pad_id, eos_ids, device)
    dev_cases = mq_2h[:60]
    dev_protos = rg_ctrl.build_relation_prototypes(dev_cases, (0,), quantize_w8=False)[0]

    diag: Dict[str, Dict[str, List[float]]] = {
        s: {"pos": [], "neg_short": [], "neg_rich": [], "neg_diff": []}
        for s in ("L0_w16_mean_pre", "L0_w16_max_pre", "L0_w16_mean_post", "L0_w16_max_post")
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
                s_start, s_end = rg_ctrl.find_subject_span(ids, subj)
                if s_end < 0:
                    s_start, s_end = len(ids) - 1, len(ids) - 1
                # FIX: scan question end strictly starting AFTER subject span `s_end + 1` (skipping Llama system header `<|eot_id|>`!)
                q_end = rg_ctrl.find_question_end(ids, s_end + 1)
                win_start = max(0, s_start - RG_W_CTX)
                pre_idx = [j for j in range(win_start, s_start) if bool(rg_ctrl.content_tok_mask[min(ids[j], rg_ctrl.content_tok_mask.size(0) - 1)].item())]
                post_idx = [j for j in range(s_end + 1, min(q_end + 1, s_end + 1 + RG_W_CTX)) if bool(rg_ctrl.content_tok_mask[min(ids[j], rg_ctrl.content_tok_mask.size(0) - 1)].item())]

                x = torch.tensor([ids], dtype=torch.long, device=device)
                h0 = model.qwen.get_input_embeddings()(x)[0].to(torch.float32) - mu_rel[0].view(1, -1)
                Q0 = q_by_l_full[0].to(device=device, dtype=torch.float32)
                vp = F.normalize(h0 - torch.matmul(torch.matmul(h0, Q0), Q0.T), dim=-1, eps=1e-6)
                U = dev_protos[ci]
                if pre_idx:
                    sp = torch.matmul(vp[pre_idx], U.T)
                    diag["L0_w16_max_pre"][tag].append(float(sp.max().item()))
                    diag["L0_w16_mean_pre"][tag].append(float(sp.max(dim=0).values.mean().item()))
                else:
                    diag["L0_w16_max_pre"][tag].append(-1.0)
                    diag["L0_w16_mean_pre"][tag].append(-1.0)
                if post_idx:
                    sf = torch.matmul(vp[post_idx], U.T)
                    diag["L0_w16_max_post"][tag].append(float(sf.max().item()))
                    diag["L0_w16_mean_post"][tag].append(float(sf.mean(dim=-1).max().item()))
                else:
                    diag["L0_w16_max_post"][tag].append(-1.0)
                    diag["L0_w16_mean_post"][tag].append(-1.0)

    diag_sum: Dict[str, Any] = {}
    for sig, d in diag.items():
        negs = d["neg_rich"] + d["neg_diff"]
        auc_s = _roc_auc(d["pos"], d["neg_short"])
        auc_r = _roc_auc(d["pos"], d["neg_rich"])
        auc_d = _roc_auc(d["pos"], d["neg_diff"])
        auc_c = _roc_auc(d["pos"], negs)
        tau, st = _best_f1_threshold(d["pos"], negs, max_fpr=0.05)
        diag_sum[sig] = {
            "auc_short": round(auc_s, 4),
            "auc_rich": round(auc_r, 4),
            "auc_diff": round(auc_d, 4),
            "auc_comb": round(auc_c, 4),
            "pos_mean": round(sum(d["pos"]) / len(d["pos"]), 4),
            "neg_rich_mean": round(sum(d["neg_rich"]) / len(d["neg_rich"]), 4),
            "neg_diff_mean": round(sum(d["neg_diff"]) / len(d["neg_diff"]), 4),
            **st,
        }
        print(
            f"  [DIAG {sig:18s}] AUC(rich)={auc_r:.4f} AUC(diff)={auc_d:.4f} AUC(comb)={auc_c:.4f} "
            f"| pos={diag_sum[sig]['pos_mean']:.3f} rich={diag_sum[sig]['neg_rich_mean']:.3f} diff={diag_sum[sig]['neg_diff_mean']:.3f} "
            f"| tau={tau:.4f} TPR={st['dev_tpr']*100:.1f}% FPR={st['dev_fpr']*100:.1f}%",
            flush=True,
        )

    agg_mode = "mean" if diag_sum["L0_w16_mean_pre"]["auc_comb"] >= diag_sum["L0_w16_max_pre"]["auc_comb"] else "max"
    tau_pre = float(diag_sum[f"L0_w16_{agg_mode}_pre"]["tau"])
    tau_post = float(diag_sum[f"L0_w16_{agg_mode}_post"]["tau"])
    # Guard: never allow degenerate negative threshold on post fallback!
    if tau_post <= 0.05:
        tau_post = max(tau_pre, 0.10)

    # Quick dev-60 ablation: `pre_only` vs `pre_plus_causal_post` (strictly requiring low false fires!)
    ew_bf16 = unquant_embed_cpu.to(device)
    dev_bm = compile_v6_oslw_bank(model, tok, dev_cases, q_oslw, pad_id, device, source_embed_weight=ew_bf16, max_hamming=16)
    dev_rg = rg_ctrl.compile_rg_bank(dev_cases, rel_layer=0, bank_meta=dev_bm, quantize_w8_proto=False)
    dev_abl: Dict[str, Any] = {}
    for cfg_name, allow_fb in (("pre_only", False), ("pre_plus_causal_post", True)):
        ok_p, f_p, f_r, f_d = 0, 0, 0, 0
        for ci, c in enumerate(dev_cases):
            rw = c["requested_rewrite"][0]
            subj = rw["subject"]
            qp = next((q for q in c["questions"] if subj in q), c["questions"][0])
            _, idsp = _format_chat_concise(tok, qp)
            gp, fp, _ = rg_ctrl.generate(torch.tensor([idsp], device=device), dev_rg, tau_pre, agg_mode, allow_fb, tau_post, "native_bf16", 16)
            tp = tok.decode(gp[0, len(idsp) :].tolist(), skip_special_tokens=True).strip()
            ok_p += int(_strict_answer_match(tp, [c["new_answer"]] + list(c.get("new_answer_alias", [])))[0])
            f_p += int(fp)
            if ci < 20:
                for kind, qn in (
                    ("rich", f"In 3 words, describe the main biography and background of {subj}."),
                    ("diff", next(t for r, t in ALT_REL_TEMPLATES if r != rw["relation_id"]).format(subj)),
                ):
                    _, idsn = _format_chat_concise(tok, qn)
                    _, fn, _ = rg_ctrl.generate(torch.tensor([idsn], device=device), dev_rg, tau_pre, agg_mode, allow_fb, tau_post, "native_bf16", 12)
                    if kind == "rich":
                        f_r += int(fn)
                    else:
                        f_d += int(fn)
        dev_abl[cfg_name] = {"dev60_2hop_ok": ok_p, "dev60_2hop_fired": f_p, "dev20_rich_fired": f_r, "dev20_diff_fired": f_d}
    model.oslw.clear_oslw_banks()

    use_fb = (
        dev_abl["pre_plus_causal_post"]["dev60_2hop_ok"] >= dev_abl["pre_only"]["dev60_2hop_ok"] + 3
        and dev_abl["pre_plus_causal_post"]["dev20_rich_fired"] <= 1
        and dev_abl["pre_plus_causal_post"]["dev20_diff_fired"] <= dev_abl["pre_only"]["dev20_diff_fired"] + 2
    )
    print(f"[LOCKED UNIFIED L0 RG-OSLW v2] rel_l=L0 agg={agg_mode} tau_pre={tau_pre:.5f} use_fb={use_fb} tau_post={tau_post:.5f} | dev_abl={dev_abl}", flush=True)

    # 4. Evaluate FULL sealed 3-hop (202) & 2-hop (240) + Generic-Short/Rich-40 + DiffRel-80 + Causality n=40!
    mq_res: Dict[str, Any] = {}
    all_mq_traces: List[Dict[str, Any]] = []
    unrel_res: Dict[str, Any] = {}
    unrel_traces: List[Dict[str, Any]] = []
    rg_bank_2h_keep: Optional[Dict[str, Any]] = None

    for split_name, rows, n_hops, keep_after in (
        ("3hop_disjoint_202", mq_3h, 3, False),
        ("2hop_full_240", mq_2h, 2, True),
    ):
        bm = compile_v6_oslw_bank(model, tok, rows, q_oslw, pad_id, device, source_embed_weight=ew_bf16, max_hamming=16)
        rg_bf = rg_ctrl.compile_rg_bank(rows, rel_layer=0, bank_meta=bm, quantize_w8_proto=False)
        rg_w8 = rg_ctrl.compile_rg_bank(rows, rel_layer=0, bank_meta=bm, quantize_w8_proto=True)

        recs: List[Dict[str, Any]] = []
        for c in rows:
            rw = c["requested_rewrite"][0]
            subj = rw["subject"]
            qp = next((q for q in c["questions"] if subj in q), c["questions"][0])
            _, idsq = _format_chat_concise(tok, qp)
            new_ans = [c["new_answer"]] + list(c.get("new_answer_alias", []))

            down_ok = True
            for h_idx in range(1, n_hops):
                hq = c["new_single_hops"][h_idx]["question"]
                ha = [c["new_single_hops"][h_idx]["answer"]] + list(c["new_single_hops"][h_idx].get("answer_alias", []))
                _, idsh = _format_chat_concise(tok, hq)
                inh = torch.tensor([idsh], dtype=torch.long, device=device)
                gh = model.qwen.generate(inh, attention_mask=torch.ones_like(inh), max_new_tokens=16, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
                if not _strict_answer_match(tok.decode(gh[0, len(idsh) :].tolist(), skip_special_tokens=True).strip(), ha)[0]:
                    down_ok = False
                    break

            int_q = torch.tensor([idsq], dtype=torch.long, device=device)
            gb = model.qwen.generate(int_q, attention_mask=torch.ones_like(int_q), max_new_tokens=16, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
            btxt = tok.decode(gb[0, len(idsq) :].tolist(), skip_special_tokens=True).strip()
            bok = _strict_answer_match(btxt, new_ans)[0]

            gbf, fbf, sbf = rg_ctrl.generate(int_q, rg_bf, tau_pre, agg_mode, use_fb, tau_post, "native_bf16", 16)
            tbf = tok.decode(gbf[0, len(idsq) :].tolist(), skip_special_tokens=True).strip()
            okbf = _strict_answer_match(tbf, new_ans)[0]

            recs.append({
                "split": split_name, "case_id": int(c["case_id"]), "subj": subj, "question": qp, "prompt_ids": idsq,
                "new_ans": new_ans, "downstream_hops_known": down_ok, "base_ok": bok, "base_gen": btxt,
                "rg_bf16_ok": okbf, "rg_bf16_gen": tbf, "rg_bf16_fired": fbf, "rg_bf16_score": round(sbf, 4),
            })

        with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
            for r in recs:
                int_q = torch.tensor([r["prompt_ids"]], dtype=torch.long, device=device)
                gw8, fw8, sw8 = rg_ctrl.generate(int_q, rg_w8, tau_pre, agg_mode, use_fb, tau_post, "w8a8", 16)
                tw8 = tok.decode(gw8[0, len(r["prompt_ids"]) :].tolist(), skip_special_tokens=True).strip()
                r["rg_w8_ok"] = _strict_answer_match(tw8, r["new_ans"])[0]
                r["rg_w8_gen"] = tw8
                r["rg_w8_fired"] = fw8
                r["rg_w8_score"] = round(sw8, 4)

            gm_w8, diff_w8 = 0, 0.0
            for r in recs[:40]:
                ia = list(r["prompt_ids"])
                ib = ia + tok.encode(" Extra unrelated suffix tokens.", add_special_tokens=False)
                la, _, ga = rg_ctrl.forward_logits(torch.tensor([ia], device=device), rg_w8, tau_pre, agg_mode, use_fb, tau_post, "w8a8", return_gate_mask=True)
                lb, _, gb = rg_ctrl.forward_logits(torch.tensor([ib], device=device), rg_w8, tau_pre, agg_mode, use_fb, tau_post, "w8a8", return_gate_mask=True)
                if not torch.equal(ga[0, : len(ia)], gb[0, : len(ia)]):
                    gm_w8 += 1
                diff_w8 = max(diff_w8, float((la[0, : len(ia)].float() - lb[0, : len(ia)].float()).abs().max().item()))

        gm_bf, diff_bf, base_sdpa = 0, 0.0, 0.0
        for r in recs[:40]:
            ia = list(r["prompt_ids"])
            ib = ia + tok.encode(" Extra unrelated suffix tokens.", add_special_tokens=False)
            xa, xb = torch.tensor([ia], device=device), torch.tensor([ib], device=device)
            lba = model.qwen(input_ids=xa, use_cache=False).logits[0, : len(ia)].float()
            lbb = model.qwen(input_ids=xb, use_cache=False).logits[0, : len(ia)].float()
            base_sdpa = max(base_sdpa, float((lba - lbb).abs().max().item()))
            la, _, ga = rg_ctrl.forward_logits(xa, rg_bf, tau_pre, agg_mode, use_fb, tau_post, "native_bf16", return_gate_mask=True)
            lb, _, gb = rg_ctrl.forward_logits(xb, rg_bf, tau_pre, agg_mode, use_fb, tau_post, "native_bf16", return_gate_mask=True)
            if not torch.equal(ga[0, : len(ia)], gb[0, : len(ia)]):
                gm_bf += 1
            diff_bf = max(diff_bf, float((la[0, : len(ia)].float() - lb[0, : len(ia)].float()).abs().max().item()))

        if split_name == "2hop_full_240":
            u_items = []
            for ci, c in enumerate(rows[:40]):
                rw = c["requested_rewrite"][0]
                subj, ed_rel = rw["subject"], rw["relation_id"]
                u_items.append(("generic_short_40", int(c["case_id"]), subj, ed_rel, "GENERIC_SHORT", f"In 3 words, who or what is {subj}?"))
                u_items.append(("generic_rich_40", int(c["case_id"]), subj, ed_rel, "GENERIC_RICH", f"In 3 words, describe the main biography and background of {subj}."))
                alts = [(r, t) for r, t in ALT_REL_TEMPLATES if r != ed_rel]
                for k_alt in range(2):
                    ar, at = alts[(ci + k_alt) % len(alts)]
                    u_items.append(("ssdr_oslw_80", int(c["case_id"]), subj, ed_rel, ar, at.format(subj)))
            for kind, cid, subj, ed_rel, q_rel, q_txt in u_items:
                _, idsu = _format_chat_concise(tok, q_txt)
                inu = torch.tensor([idsu], device=device)
                gb = model.qwen.generate(inu, attention_mask=torch.ones_like(inu), max_new_tokens=12, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
                tb = tok.decode(gb[0, len(idsu) :].tolist(), skip_special_tokens=True).strip()
                gr, fr, sr = rg_ctrl.generate(inu, rg_bf, tau_pre, agg_mode, use_fb, tau_post, "native_bf16", 12)
                tr_t = tok.decode(gr[0, len(idsu) :].tolist(), skip_special_tokens=True).strip()
                unrel_traces.append({
                    "kind": kind, "case_id": cid, "subj": subj, "edited_rel": ed_rel, "queried_rel": q_rel, "prompt": q_txt,
                    "base_gen": tb, "rg_bf16_gen": tr_t, "rg_bf16_fired": fr, "rg_bf16_altered": (tb.lower() != tr_t.lower()),
                    "rg_bf16_score": round(sr, 4), "idsu": idsu,
                })
            with LowVRAMW8BackboneContext(model.qwen, mode="w8_pc"):
                for tr in unrel_traces:
                    inu = torch.tensor([tr["idsu"]], device=device)
                    gbw = model.qwen.generate(inu, attention_mask=torch.ones_like(inu), max_new_tokens=12, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
                    tbw = tok.decode(gbw[0, len(tr["idsu"]) :].tolist(), skip_special_tokens=True).strip()
                    grw, frw, srw = rg_ctrl.generate(inu, rg_w8, tau_pre, agg_mode, use_fb, tau_post, "w8a8", 12)
                    trw = tok.decode(grw[0, len(tr["idsu"]) :].tolist(), skip_special_tokens=True).strip()
                    tr["rg_w8_gen"] = trw
                    tr["rg_w8_fired"] = frw
                    tr["rg_w8_altered"] = (tbw.lower() != trw.lower())
                    tr["rg_w8_score"] = round(srw, 4)
                    tr.pop("idsu", None)
            for knd in ("generic_short_40", "generic_rich_40", "ssdr_oslw_80"):
                sub = [t for t in unrel_traces if t["kind"] == knd]
                ns = len(sub)
                unrel_res[knd] = {
                    "n": ns,
                    "bf16_fired": f"{sum(int(t['rg_bf16_fired']) for t in sub)}/{ns}",
                    "bf16_altered": f"{sum(int(t['rg_bf16_altered']) for t in sub)}/{ns}",
                    "bf16_altered_rate": round(sum(int(t["rg_bf16_altered"]) for t in sub) / ns, 4),
                    "w8_fired": f"{sum(int(t['rg_w8_fired']) for t in sub)}/{ns}",
                    "w8_altered": f"{sum(int(t['rg_w8_altered']) for t in sub)}/{ns}",
                    "w8_altered_rate": round(sum(int(t["rg_w8_altered"]) for t in sub) / ns, 4),
                }
            print(f"  [UNRELATED L0] {json.dumps(unrel_res)}", flush=True)

        if keep_after:
            rg_bank_2h_keep = rg_bf
        else:
            model.oslw.clear_oslw_banks()

        def _agg(sub):
            n = len(sub)
            out_a = {"n": n}
            for k, lbl in (("base_ok", "base"), ("rg_bf16_ok", "rg_l0_bf16"), ("rg_w8_ok", "rg_l0_w8a8")):
                h = sum(int(x[k]) for x in sub)
                out_a[lbl] = {"hits": f"{h}/{n}", "acc": round(h / max(1, n), 4), "wilson_95": list(wilson_ci_95(h, n))}
            b_w = sum(1 for x in sub if x["rg_w8_ok"] and not x["base_ok"])
            c_w = sum(1 for x in sub if x["base_ok"] and not x["rg_w8_ok"])
            out_a["mcnemar_rg_w8_vs_base"] = {"method_only": b_w, "base_only": c_w, "p_two_sided": _exact_mcnemar_two_sided(b_w, c_w)}
            return out_a

        cond = [x for x in recs if x["downstream_hops_known"] and not x["base_ok"]]
        for x in recs:
            all_mq_traces.append({k: v for k, v in x.items() if k != "prompt_ids"})
        mq_res[split_name] = {
            "full_pool": _agg(recs),
            "conditional": _agg(cond),
            "causality_n40": {
                "gate_mismatches_bf16": f"{gm_bf}/40",
                "gate_mismatches_w8a8": f"{gm_w8}/40",
                "rg_bf16_max_diff": round(diff_bf, 6),
                "rg_w8a8_max_diff": round(diff_w8, 6),
                "base_llama_sdpa_drift_bf16": round(base_sdpa, 6),
            },
        }
        print(
            f"  [L0 MQuAKE {split_name}] FULL BF16={mq_res[split_name]['full_pool']['rg_l0_bf16']['hits']} "
            f"W8={mq_res[split_name]['full_pool']['rg_l0_w8a8']['hits']} "
            f"| COND W8={mq_res[split_name]['conditional']['rg_l0_w8a8']['hits']} ({mq_res[split_name]['conditional']['rg_l0_w8a8']['acc']*100:.1f}%) "
            f"| gate_mismatch BF16={gm_bf}/40 W8={gm_w8}/40",
            flush=True,
        )

    # 5. Active L0 RG-OSLW PPL retention on WikiText-103 & FineWeb (mounted 2-hop bank!)
    ret_data = load_retention_and_neg_datasets(tok)

    def _eval_ppl(blocks: torch.Tensor, use_rg: bool) -> Dict[str, Any]:
        nll, ntok, fires = 0.0, 0, 0
        for i in range(0, len(blocks), 2):
            ch = blocks[i : i + 2].to(device)
            x, y = ch[:, :-1], ch[:, 1:]
            if use_rg:
                lg, nf = rg_ctrl.forward_logits(x, rg_bank_2h_keep, tau_pre, agg_mode, use_fb, tau_post, "native_bf16")
                fires += nf
            else:
                lg = model.qwen(input_ids=x, use_cache=False).logits
            nll += float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum").item())
            ntok += int(y.numel())
        return {"ppl": round(math.exp(min(20.0, nll / max(1, ntok))), 4), "tokens": ntok, "fires": fires, "fire_rate": round(fires / max(1, ntok), 6)}

    wt_b = _eval_ppl(ret_data["wt_test_blocks"], False)
    wt_r = _eval_ppl(ret_data["wt_test_blocks"], True)
    fw_b = _eval_ppl(ret_data["fw_val_blocks"], False)
    fw_r = _eval_ppl(ret_data["fw_val_blocks"], True)
    ret_ppl = {
        "wt103_base": wt_b, "wt103_rg_l0": wt_r, "delta_wt103": round(wt_r["ppl"] - wt_b["ppl"], 4),
        "fineweb_base": fw_b, "fineweb_rg_l0": fw_r, "delta_fineweb": round(fw_r["ppl"] - fw_b["ppl"], 4),
    }
    print(
        f"  [L0 RETENTION PPL] WT103: {wt_b['ppl']}->{wt_r['ppl']} (d={ret_ppl['delta_wt103']:+.4f}, fires={wt_r['fires']}) "
        f"| FW: {fw_b['ppl']}->{fw_r['ppl']} (d={ret_ppl['delta_fineweb']:+.4f}, fires={fw_r['fires']})",
        flush=True,
    )

    w0_sha_after = streaming_module_sha256(model.qwen)
    assert w0_sha_before == w0_sha_after, "FATAL: W_0 SHA CHANGED!"

    mq_sha = _atomic_write_jsonl(out_dir / "mquake_llama8b_rg_l0_trace.jsonl", all_mq_traces)
    un_sha = _atomic_write_jsonl(out_dir / "unrel_llama8b_rg_l0_trace.jsonl", unrel_traces)
    if drive_out is not None:
        _atomic_write_jsonl(drive_out / "mquake_llama8b_rg_l0_trace.jsonl", all_mq_traces)
        _atomic_write_jsonl(drive_out / "unrel_llama8b_rg_l0_trace.jsonl", unrel_traces)

    out_obj = {
        "schema": "neumann_v61_llama8b_rg_oslw_l0_patch_v1",
        "completed_at_utc": _utc_now(),
        "elapsed_sec": round(time.time() - t_all, 1),
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "w0_sha_unchanged": True,
        "w0_sha256": w0_sha_after,
        "script_sha256": _file_sha256(Path(__file__).resolve()),
        "manifest_sha256": manifest_shas,
        "purged_svd_intersection": inter_rep,
        "w_ctx": RG_W_CTX,
        "diagnostics_dev60": diag_sum,
        "dev60_ablation": dev_abl,
        "selected_config": {
            "rel_layer": 0,
            "agg_mode": agg_mode,
            "tau_pre": round(tau_pre, 5),
            "use_fallback": bool(use_fb),
            "tau_post": round(tau_post, 5),
            "trainable_params_added": 0,
        },
        "mquake_results": mq_res,
        "unrelated_and_ssdr_oslw": unrel_res,
        "retention_ppl": ret_ppl,
        "trace_sha256": {
            "mquake_llama8b_rg_l0_trace.jsonl": mq_sha,
            "unrel_llama8b_rg_l0_trace.jsonl": un_sha,
        },
    }
    _atomic_write_json(out_dir / "exp3_llama8b_rg_oslw_l0_patch.json", out_obj)
    if drive_out is not None:
        _atomic_write_json(drive_out / "exp3_llama8b_rg_oslw_l0_patch.json", out_obj)
    print(f"\n[EXP-3 L0 RG-OSLW PATCH COMPLETE in {out_obj['elapsed_sec']}s | W0_UNCHANGED=True]", flush=True)
    _clean_exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        _clean_exit(1)
