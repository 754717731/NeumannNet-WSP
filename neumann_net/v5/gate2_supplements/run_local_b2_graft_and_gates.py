# -*- coding: utf-8 -*-
"""Gate-2 Local Supplement: Exact Same-GPU B2 Graft Base (60 blks + 200/200/100 QA), F9d Single-Row Delete, F12 n=200 Gates & Non-Vacuous 2-Slot Crosstalk."""
from __future__ import annotations

import json, os, sys, tempfile, time
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from neumann_net.v5.core_v5 import (
    SlottedWSPCoreV5, QuantSafeProgramSlotV5,
    V5_D_REG, V5_D_ADDR, V5_D_HID, V5_N_HOP_ENTRIES,
    V5_ARITH_BASE, V5_CE_ARITH, V5_FSM_EV_START, V5_FSM_ST_START, V5_FSM_OUT_START, V5_CE_FSM,
    V5_MAR_START, V5_VALID_IDX, V5_CE_KV,
    compile_v5_mod_arith5_official, compile_v5_kv_or_graph,
)
from neumann_net.v5.qwen_dualrail_v5 import SharedResidualGraftWrapper
from neumann_net.v5.pillarA_harness import make_pillarA_datasets, build_A4_reference_stdtrans, build_B2_compiled_neumann
from neumann_net.v5.run_v5_qwen4b_suite import eval_ppl_and_ce, eval_qa_retention_suite, streaming_module_sha256
from neumann_net.v2.isa_compiler import compile_v2_ripple_adder


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== GATE-2 LOCAL SUPPLEMENT ON {gpu_name} ===", flush=True)

    # 1. F12 Non-Vacuous n=200 Shift-Program Causality & Batch-Indep + True Simultaneous Two-Slot Crosstalk (CPU/GPU core!)
    core = SlottedWSPCoreV5(d_reg=V5_D_REG, n_slots=5, d_hid=V5_D_HID, n_hop_entries=V5_N_HOP_ENTRIES, d_addr=V5_D_ADDR).to(device)
    compile_v5_mod_arith5_official(core.slots[4], max_seq_steps=300, stride=1)
    compile_v2_ripple_adder(core.slots[2], max_digits=32, stride=1, base=V5_ARITH_BASE, ce_idx=V5_CE_ARITH)
    core.slots[2].max_loop_steps_idx.fill_(40)

    rng = torch.Generator(device="cpu").manual_seed(20261229)
    n_pairs = 200
    f12_gates = {}
    for mode in ("fp32", "native_bf16", "w8a8"):
        max_c_diff = 0.0
        max_b_diff = 0.0
        # Test 200 distinct random MOD_ARITH_5 shift sequences (prefix L=15 vs extended L=27) in batches of 20
        for b0 in range(0, n_pairs, 20):
            B = 20
            r_short = torch.zeros(B, 16, V5_D_REG, device=device)
            r_long = torch.zeros(B, 28, V5_D_REG, device=device)
            for bi in range(B):
                # Alternating digit (0..4) and op (5..7)
                syms = []
                for pos in range(27):
                    s = int(torch.randint(0, 5, (1,), generator=rng).item()) if pos % 2 == 0 else int(torch.randint(5, 8, (1,), generator=rng).item())
                    syms.append(s)
                for pos, s in enumerate(syms):
                    t = pos + 1
                    r_long[bi, t, V5_FSM_EV_START + s] = 1.0
                    r_long[bi, t, V5_CE_FSM] = 1.0
                    if t < 16:
                        r_short[bi, t, V5_FSM_EV_START + s] = 1.0
                        r_short[bi, t, V5_CE_FSM] = 1.0
            o_short = core(r_short, compute_mode=mode)
            o_long = core(r_long, compute_mode=mode)
            cd = float((o_short.float() - o_long[:, :16].float()).abs().max().item())
            max_c_diff = max(max_c_diff, cd)
            # Batch-indep: mutate rows 1..B-1 arbitrarily and verify row 0 is bit-identical!
            r_mut = r_short.clone()
            r_mut[1:] = torch.randn_like(r_mut[1:]).clamp(-1.0, 1.0)
            o_mut = core(r_mut, compute_mode=mode)
            bd = float((o_short[0].float() - o_mut[0].float()).abs().max().item())
            max_b_diff = max(max_b_diff, bd)
        f12_gates[mode] = {"n_pairs": n_pairs, "suffix_len_causality_max_diff": max_c_diff, "batch_indep_max_diff": max_b_diff}

    # True non-vacuous simultaneous 2-slot crosstalk: BOTH Slot 2 (Arith) AND Slot 4 (MOD_ARITH_5) fire on the SAME tensor!
    r_both = torch.zeros(4, 10, V5_D_REG, device=device)
    for bi in range(4):
        for t in range(1, 10):
            # Fire Slot 2 (Arith a=7, b=8 -> sum=5, carry=1!)
            a_d, b_d = 7, 8
            for bit in range(4):
                r_both[bi, t, V5_ARITH_BASE + bit] = float((a_d >> bit) & 1)
                r_both[bi, t, V5_ARITH_BASE + 4 + bit] = float((b_d >> bit) & 1)
            r_both[bi, t, V5_CE_ARITH] = 1.0
            # Simultaneously fire Slot 4 (MOD_ARITH_5: 1+2*3+4*2)
            sym = [1, 5, 2, 7, 3, 5, 4, 7, 2][t - 1]
            r_both[bi, t, V5_FSM_EV_START + sym] = 1.0
            r_both[bi, t, V5_CE_FSM] = 1.0
    out_both = core(r_both, compute_mode="w8a8")
    # Confirm BOTH slots genuinely executed (non-zero outputs!)
    s2_fired = float(out_both[..., V5_ARITH_BASE + 10 : V5_ARITH_BASE + 14].abs().sum().item()) > 0
    s4_fired = float(out_both[..., V5_FSM_OUT_START : V5_FSM_OUT_START + 5].abs().sum().item()) > 0
    # Ablate Slot 2 -> check Slot 4 band diff; restore Slot 2, ablate Slot 4 -> check Slot 2 band diff!
    core.slots[2].active_flag.fill_(False)
    out_no_s2 = core(r_both, compute_mode="w8a8")
    xtalk_s2_to_s4 = float((out_both[..., V5_FSM_ST_START : V5_CE_FSM + 1].float() - out_no_s2[..., V5_FSM_ST_START : V5_CE_FSM + 1].float()).abs().max().item())
    core.slots[2].active_flag.fill_(True)
    core.slots[4].active_flag.fill_(False)
    out_no_s4 = core(r_both, compute_mode="w8a8")
    xtalk_s4_to_s2 = float((out_both[..., V5_ARITH_BASE : V5_CE_ARITH + 1].float() - out_no_s4[..., V5_ARITH_BASE : V5_CE_ARITH + 1].float()).abs().max().item())
    core.slots[4].active_flag.fill_(True)
    f12_xtalk = {
        "both_slots_genuinely_active": bool(s2_fired and s4_fired),
        "ablate_slot2_diff_on_slot4_band_w8a8": xtalk_s2_to_s4,
        "ablate_slot4_diff_on_slot2_band_w8a8": xtalk_s4_to_s2,
    }
    print("[F12 n=200 GATES & 2-SLOT CROSSTALK]", json.dumps({"gates": f12_gates, "crosstalk": f12_xtalk}), flush=True)

    # 2. F9d True Single-Row Deletion Test (500 active bipolar rows -> delete ONLY row 0 -> row 0 VALID=0, rows 1..499 100% intact!)
    slot3 = core.slots[3]
    torch.manual_seed(20261229)
    k500 = torch.randint(0, 2, (500, V5_D_ADDR), dtype=torch.float32, device=device) * 2.0 - 1.0
    v500 = torch.randint(0, 2, (500, V5_D_ADDR), dtype=torch.float32, device=device) * 2.0 - 1.0
    compile_v5_kv_or_graph(slot3, k500, v500, is_graph=False, max_hamming=9, ce_idx=V5_CE_KV)
    q500 = torch.zeros(1, 500, V5_D_REG, device=device)
    q500[0, :, V5_MAR_START : V5_MAR_START + V5_D_ADDR] = k500
    q500[0, :, V5_CE_KV] = 1.0
    pre_del, _ = slot3(q500, compute_mode="w8a8")
    pre_hits = int((pre_del[0, :, V5_VALID_IDX] > 0.5).sum().item())
    # Delete ONLY row 0 (leave rows 1..499 mounted!)
    slot3.hop_active_mask[0] = False
    post_del, _ = slot3(q500, compute_mode="w8a8")
    row0_valid_after = float(post_del[0, 0, V5_VALID_IDX].item())
    other_499_exact_diff = float((pre_del[0, 1:, V5_MAR_START : V5_MAR_START + V5_D_ADDR].float() - post_del[0, 1:, V5_MAR_START : V5_MAR_START + V5_D_ADDR].float()).abs().max().item())
    other_499_hits = int((post_del[0, 1:, V5_VALID_IDX] > 0.5).sum().item())
    f9d_single_row = {
        "n_mounted_rows": 500,
        "pre_delete_hits": f"{pre_hits}/500",
        "deleted_row0_valid_after": row0_valid_after,
        "remaining_499_hits_after": f"{other_499_hits}/499",
        "remaining_499_max_diff": other_499_exact_diff,
        "compute_mode": "w8a8",
    }
    print("[F9d TRUE SINGLE-ROW DELETE]", json.dumps(f9d_single_row), flush=True)
    del core; torch.cuda.empty_cache()

    # 3. B2 Exact Matched Same-GPU Base vs A1 vs B0 Shared-Residual Graft on IDENTICAL 60 WT103 blocks & n=200/200/100 QA!
    model_path = os.environ.get("NEUMANN_V5_MODEL_ID", "Qwen/Qwen3-4B")
    print(f"[Loading frozen Qwen3-4B from {model_path} ...]", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)
    qwen = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype=torch.bfloat16, device_map=None).to(device)
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)
    w0_sha = streaming_module_sha256(qwen)
    print(f"[Qwen3-4B loaded | SHA-256={w0_sha[:16]}...]", flush=True)

    # Load IDENTICAL WT103 test blocks (first 160 -> slice [:60]!) & ARC (200) / BoolQ (200) / MMLU (100 = virology+security_studies)
    cache_p = Path(os.environ.get("NEUMANN_B2_CACHE", str(Path(tempfile.gettempdir()) / "b2_ret_cache.json")))
    cache_d = json.loads(cache_p.read_text(encoding="utf-8"))
    wt_all = torch.tensor(cache_d["wt_all"], dtype=torch.long)
    wt_60 = wt_all[:60]
    ret_data = {"arc_items": cache_d["arc_items"], "boolq_items": cache_d["boolq_items"], "mmlu_items": cache_d["mmlu_items"]}

    # Measure Base Qwen3-4B on BOTH 60 blocks and 160 blocks + exact 200/200/100 QA!
    base_wt_60 = eval_ppl_and_ce(qwen, wt_60, device, is_neumann=False)
    base_wt_160 = eval_ppl_and_ce(qwen, wt_all, device, is_neumann=False)
    base_qa_sub = eval_qa_retention_suite(qwen, tok, ret_data, device, is_neumann=False, n_arc=200, n_boolq=200, n_mmlu=100)
    print(f"[BASE SAME-GPU] WT103_60={base_wt_60['ppl']} | WT103_160={base_wt_160['ppl']} | QA={base_qa_sub}", flush=True)

    # Measure A1 (StdTrans) & B0 (NeumannNet) on IDENTICAL 60 blocks & 200/200/100 QA!
    pa_ds = make_pillarA_datasets(seed=20261229)
    a1_core = build_A4_reference_stdtrans("T5_Associative_KV_256", pa_ds["T5_Associative_KV_256"]["extra"]).to(device)
    b0_core = build_B2_compiled_neumann("T5_Associative_KV_256", pa_ds["T5_Associative_KV_256"]["extra"]).to(device)
    graft_a1 = SharedResidualGraftWrapper(qwen, a1_core, graft_layer=24, seed=20261229).to(device)
    graft_b0 = SharedResidualGraftWrapper(qwen, b0_core, graft_layer=24, seed=20261229).to(device)

    wt_a1_60 = eval_ppl_and_ce(graft_a1, wt_60, device, is_neumann=False)
    qa_a1_sub = eval_qa_retention_suite(graft_a1, tok, ret_data, device, is_neumann=False, n_arc=200, n_boolq=200, n_mmlu=100)
    wt_b0_60 = eval_ppl_and_ce(graft_b0, wt_60, device, is_neumann=False)
    qa_b0_sub = eval_qa_retention_suite(graft_b0, tok, ret_data, device, is_neumann=False, n_arc=200, n_boolq=200, n_mmlu=100)

    b2_res = {
        "gpu": gpu_name,
        "w0_sha256": w0_sha,
        "wt103_60_tokens": int(base_wt_60["tokens"]),
        "wt103_160_tokens": int(base_wt_160["tokens"]),
        "base_qwen3_4b": {"wt103_60": base_wt_60["ppl"], "wt103_160": base_wt_160["ppl"], "qa_200_200_100": base_qa_sub},
        "A1_StdTrans_shared_residual": {
            "wt103_60": wt_a1_60["ppl"],
            "delta_wt103_60_exact": round(wt_a1_60["ppl"] - base_wt_60["ppl"], 4),
            "qa_200_200_100": qa_a1_sub,
            "delta_arc_200": round(qa_a1_sub["arc_challenge"]["acc"] - base_qa_sub["arc_challenge"]["acc"], 4),
            "delta_boolq_200": round(qa_a1_sub["boolq"]["acc"] - base_qa_sub["boolq"]["acc"], 4),
            "delta_mmlu_100": round(qa_a1_sub["mmlu_10subj"]["acc"] - base_qa_sub["mmlu_10subj"]["acc"], 4),
        },
        "B0_Neumann_shared_residual": {
            "wt103_60": wt_b0_60["ppl"],
            "delta_wt103_60_exact": round(wt_b0_60["ppl"] - base_wt_60["ppl"], 4),
            "qa_200_200_100": qa_b0_sub,
            "delta_arc_200": round(qa_b0_sub["arc_challenge"]["acc"] - base_qa_sub["arc_challenge"]["acc"], 4),
            "delta_boolq_200": round(qa_b0_sub["boolq"]["acc"] - base_qa_sub["boolq"]["acc"], 4),
            "delta_mmlu_100": round(qa_b0_sub["mmlu_10subj"]["acc"] - base_qa_sub["mmlu_10subj"]["acc"], 4),
        },
    }
    print("[B2 EXACT MATCHED GRAFT]", json.dumps(b2_res, indent=2), flush=True)

    # 4. B3 Exact Same-Hardware L4 Latency Ratios (extracted directly from sealed_test_results.json)
    st = json.loads((ROOT / "results" / "colab_v5_qwen4b" / "neumann_v5_sealed_test_results.json").read_text(encoding="utf-8"))
    s1_bf = st["per_seed_results"]["seed_1"]["by_precision"]["native_bf16"]["chomsky"]["mean_ms_L256"]
    s2_bf = st["per_seed_results"]["seed_2"]["by_precision"]["native_bf16"]["chomsky"]["mean_ms_L256"]
    s1_w8 = st["per_seed_results"]["seed_1"]["by_precision"]["w8a8"]["chomsky"]["mean_ms_L256"]
    s2_w8 = st["per_seed_results"]["seed_2"]["by_precision"]["w8a8"]["chomsky"]["mean_ms_L256"]
    l4_bf_mean = round((s1_bf + s2_bf) / 2.0, 2)
    l4_w8_mean = round((s1_w8 + s2_w8) / 2.0, 2)
    think_ms = st["baselines"]["qwen3_4b_thinking_recommended_sampling"]["chomsky_subsample"]["mean_latency_ms"]
    b3_res = {
        "l4_neumann_bf16_ms_L256": {"seed1": s1_bf, "seed2": s2_bf, "mean": l4_bf_mean},
        "l4_neumann_w8a8_ms_L256": {"seed1": s1_w8, "seed2": s2_w8, "mean": l4_w8_mean},
        "l4_qwen3_think16k_ms": think_ms,
        "same_l4_ratio_bf16": round(think_ms / l4_bf_mean, 1),
        "same_l4_ratio_w8a8": round(think_ms / l4_w8_mean, 1),
    }

    out_all = {
        "schema": "neumann_v5_gate2_supplement_v1",
        "elapsed_sec": round(time.time() - t0, 1),
        "F12_n200_gates": f12_gates,
        "F12_simultaneous_two_slot_crosstalk": f12_xtalk,
        "F9d_true_single_row_delete": f9d_single_row,
        "B2_exact_same_gpu_matched_graft": b2_res,
        "B3_same_gpu_L4_latency_ratios": b3_res,
    }
    out_p = ROOT / "results" / "colab_v5_qwen4b" / "neumann_v5_gate2_supplement.json"
    out_p.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\n[SAVED GATE-2 SUPPLEMENT OK in {out_all['elapsed_sec']}s -> {out_p}]", flush=True)


if __name__ == "__main__":
    main()
