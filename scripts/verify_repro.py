# -*- coding: utf-8 -*-
"""One-Command CPU Reproduction & Forensic Integrity Verifier for NeumannNet v6.0 & v5.4 (NeumannNet-WSP).

Verifies in ~15 seconds on CPU (zero GPU / zero HF downloads required):
  [v5.4 Immutable Baseline Checks]
   1. SHA-256 integrity of all 7 frozen v5.4 benchmark manifests
   2. Pure-tensor AST audits on `core_v5.py`, `stdtrans_wsp_core.py`, `qwen_dualrail_v5.py`
   3. Exhaustive M2 Integer-Hamming gate unit test (257/257 distances across all 5 precision modes)
   4. Core-level v5.4 F9d single-row deletion (500 active bipolar rows -> delete row 0 -> 499/499 exact 0.0 diff)
   5. Core-level v5.4 F12 shift causality & simultaneous two-slot active crosstalk (0.0 diff in w8a8)
   6. Exact McNemar p-values, Wilson CIs, and Pillar A / B headline metrics from raw v5.4 JSONs
   7. Regeneration of v5.4 publication figures `fig13` and `fig14`

  [v6.0 Three-Upgrade Algebraic Closure Checks (GPT-6.3-Astra Gate-2 PASS, 14/14 Closed)]
   8. Fail-closed verification of ALL 9 locked manifests (4 v6 + 5 v5) + F07 negative controls (omitted key & duplicate seed)
   9. Pure-tensor AST audits on `core_v6.py` and `qwen_dualrail_v6.py`
  10. v6.0 Algebraic exactness on CPU: O(log2 T) Dyadic MOD_ARITH_5 (L=1023), Kogge-Stone 512d worst-case carry (999...9+1),
      and F01 active-index scan surgical deletion (FIRST / MID / LAST row deletion -> 0.0 survivor diff in W8A8)
  11. Packed 256-bit Canonical Hadamard key bank exact pairwise minH verification (`M=500 -> 92`, `M=2,000 -> 52`, 0 collisions)
  12. F04 Tokenized negation-aware matcher unit tests + full 442-case / 1,768-decision MQuAKE R3 trace recount
  13. F05 Recursively purged 3,200-entity SVD 10-way zero-overlap verification against all 9 sealed manifests
  14. F09 Per-case CounterFact 1,000-NS & 340-SSDR trace recount (`833/830/828/827`, `4/340` at both scales)
  15. Regeneration of v6.0 publication figure `fig15` directly from committed raw JSONs
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from neumann_net.eval_utils import full_file_ast_audit
from neumann_net.v2.isa_compiler import compile_v2_ripple_adder
from neumann_net.v5.core_v5 import (
    SlottedWSPCoreV5,
    V5_ARITH_BASE,
    V5_CE_ARITH,
    V5_CE_FSM,
    V5_CE_KV,
    V5_D_ADDR,
    V5_D_HID,
    V5_D_REG,
    V5_FSM_EV_START,
    V5_FSM_OUT_START,
    V5_FSM_ST_START,
    V5_MAR_START,
    V5_N_HOP_ENTRIES,
    V5_VALID_IDX,
    compile_v5_kv_or_graph,
    compile_v5_mod_arith5_official,
)
from neumann_net.v5.gate2_supplements.test_m2_hamming import run_m2_unit_test
from neumann_net.v6.core_v6 import (
    SlottedWSPCoreV6,
    compile_v6_associative_bank,
    compile_v6_dyadic_chomsky,
    compile_v6_kogge_stone_bcd_adder,
)
from neumann_net.v6.qwen_dualrail_v6 import CanonHadamardScanBridgeV6
from neumann_net.v6.run_v6_qwen4b_suite import (
    _parse_unique_seeds,
    _strict_answer_match,
    _verify_all_9_locked_manifests,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hex_keys_to_bipolar(hex_list: list[str]) -> torch.Tensor:
    rows = []
    for hx in hex_list:
        b = bytes.fromhex(hx)
        bits = []
        for byte in b:
            for sh in range(7, -1, -1):
                bits.append(1.0 if ((byte >> sh) & 1) else -1.0)
        rows.append(bits)
    return torch.tensor(rows, dtype=torch.float32)


def _norm_ent(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def main() -> None:
    t0 = time.time()
    mpl_dir = Path(os.environ.get("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_verify_repro")))
    mpl_dir.mkdir(parents=True, exist_ok=True)
    sub_env = {**os.environ, "MPLCONFIGDIR": str(mpl_dir), "PYTHONDONTWRITEBYTECODE": "1"}

    print("=== [1/15] v5.4: Verifying SHA-256 of 7 Frozen Benchmark Manifests ===")
    man_dir = ROOT / "neumann_net" / "v5" / "manifests"
    man_sha = json.loads((man_dir / "MANIFEST_SHA256.json").read_text(encoding="utf-8"))
    entries = {}
    entries.update(man_sha.get("counterfact", {}).get("splits", {}))
    entries.update(man_sha.get("chomsky_arith", {}))
    checked = 0
    for name, info in entries.items():
        if not isinstance(info, dict) or "sha256" not in info:
            continue
        fp = man_dir / f"{name}.jsonl"
        raw = fp.read_bytes()
        actual_raw = hashlib.sha256(raw).hexdigest()
        actual_lf = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        assert actual_raw == info["sha256"] or actual_lf == info["sha256"], (
            f"Manifest SHA mismatch for {fp.name}: {actual_raw} / {actual_lf} != {info['sha256']}"
        )
        checked += 1
    assert checked == 7, f"Expected 7 manifest hashes, verified {checked}"
    print(f"  PASS: {checked}/7 frozen v5.4 manifests match exact SHA-256.")

    print("=== [2/15] v5.4: Pure-Tensor AST Audits ===")
    for fn in ("core_v5.py", "stdtrans_wsp_core.py", "qwen_dualrail_v5.py"):
        res = full_file_ast_audit(ROOT / "neumann_net" / "v5" / fn)
        assert res["passed"], f"AST audit failed on {fn}: {res}"
        print(f"  PASS: {fn} ({res['methods_checked']} methods checked, 0 violations)")

    print("=== [3/15] v5.4: Exhaustive M2 Integer-Hamming Gate Unit Test (k = 0..256, 5 modes) ===")
    m2 = run_m2_unit_test(save_path=None)
    for mode, info in m2["modes"].items():
        print(f"  PASS: {mode:11s} -> exact_binary={info['exact_binary_01']}, exact_k<=9={info['exact_k_le_9_match']}, dtype={info['out_dtype']}")

    print("=== [4/15] v5.4: Core-Level F9d True Single-Row Deletion (500 bipolar rows, W8A8) ===")
    core5 = SlottedWSPCoreV5(d_reg=V5_D_REG, n_slots=5, d_hid=V5_D_HID, n_hop_entries=V5_N_HOP_ENTRIES, d_addr=V5_D_ADDR)
    torch.manual_seed(20261229)
    k500 = torch.randint(0, 2, (500, V5_D_ADDR), dtype=torch.float32) * 2.0 - 1.0
    v500 = torch.randint(0, 2, (500, V5_D_ADDR), dtype=torch.float32) * 2.0 - 1.0
    compile_v5_kv_or_graph(core5.slots[3], k500, v500, is_graph=False, max_hamming=9, ce_idx=V5_CE_KV)
    q500 = torch.zeros(1, 500, V5_D_REG)
    q500[0, :, V5_MAR_START : V5_MAR_START + V5_D_ADDR] = k500
    q500[0, :, V5_CE_KV] = 1.0
    pre_del, _ = core5.slots[3](q500, compute_mode="w8a8")
    core5.slots[3].hop_active_mask[0] = False
    post_del, _ = core5.slots[3](q500, compute_mode="w8a8")
    r0_val = float(post_del[0, 0, V5_VALID_IDX].item())
    rem_hits = int((post_del[0, 1:, V5_VALID_IDX] > 0.5).sum().item())
    rem_diff = float((pre_del[0, 1:, V5_MAR_START : V5_MAR_START + V5_D_ADDR] - post_del[0, 1:, V5_MAR_START : V5_MAR_START + V5_D_ADDR]).abs().max().item())
    assert r0_val == 0.0 and rem_hits == 499 and rem_diff == 0.0
    print(f"  PASS: Row 0 VALID={r0_val}, remaining {rem_hits}/499 hits intact, max diff={rem_diff:.6f}")

    print("=== [5/15] v5.4: Core-Level F12 Shift Causality & Simultaneous 2-Slot Crosstalk (W8A8) ===")
    core5.slots[3].clear_slot()
    compile_v5_mod_arith5_official(core5.slots[4], max_seq_steps=30, stride=1)
    compile_v2_ripple_adder(core5.slots[2], max_digits=16, stride=1, base=V5_ARITH_BASE, ce_idx=V5_CE_ARITH)
    core5.slots[2].max_loop_steps_idx.fill_(24)
    r_both = torch.zeros(2, 10, V5_D_REG)
    for bi in range(2):
        for t in range(1, 10):
            for bit in range(4):
                r_both[bi, t, V5_ARITH_BASE + bit] = float((7 >> bit) & 1)
                r_both[bi, t, V5_ARITH_BASE + 4 + bit] = float((8 >> bit) & 1)
            r_both[bi, t, V5_CE_ARITH] = 1.0
            sym = [1, 5, 2, 7, 3, 5, 4, 7, 2][t - 1]
            r_both[bi, t, V5_FSM_EV_START + sym] = 1.0
            r_both[bi, t, V5_CE_FSM] = 1.0
    out_both = core5(r_both, compute_mode="w8a8")
    assert float(out_both[..., V5_ARITH_BASE + 10 : V5_ARITH_BASE + 14].abs().sum().item()) > 0
    assert float(out_both[..., V5_FSM_OUT_START : V5_FSM_OUT_START + 5].abs().sum().item()) > 0
    core5.slots[2].active_flag.fill_(False)
    diff_s2_to_s4 = float((out_both[..., V5_FSM_ST_START : V5_CE_FSM + 1] - core5(r_both, compute_mode="w8a8")[..., V5_FSM_ST_START : V5_CE_FSM + 1]).abs().max().item())
    core5.slots[2].active_flag.fill_(True)
    core5.slots[4].active_flag.fill_(False)
    diff_s4_to_s2 = float((out_both[..., V5_ARITH_BASE : V5_CE_ARITH + 1] - core5(r_both, compute_mode="w8a8")[..., V5_ARITH_BASE : V5_CE_ARITH + 1]).abs().max().item())
    assert diff_s2_to_s4 == 0.0 and diff_s4_to_s2 == 0.0
    print(f"  PASS: Simultaneous Slot 2 + Slot 4 active crosstalk: S2->S4={diff_s2_to_s4:.6f}, S4->S2={diff_s4_to_s2:.6f}")

    print("=== [6/15] v5.4: Recomputing Exact P-Values & Headline Metrics from Raw JSONs ===")
    cp = subprocess.run([sys.executable, str(ROOT / "neumann_net" / "v5" / "gate2_supplements" / "compute_v5_exact_pvals.py")], capture_output=True, text=True, check=True, env=sub_env)
    for ln in cp.stdout.strip().splitlines():
        print(" ", ln)

    print("=== [7/15] v5.4: Regenerating Publication Figures (Fig 13 & Fig 14) ===")
    cp2 = subprocess.run([sys.executable, str(ROOT / "neumann_net" / "v5" / "generate_v5_figures.py")], capture_output=True, text=True, check=True, env=sub_env)
    print(" ", cp2.stdout.strip())

    # ------------------------------------------------------------------
    # NeumannNet v6.0 Complete Algebraic & Forensic Closure Checks
    # ------------------------------------------------------------------
    print("\n=== [8/15] v6.0: Fail-Closed 9-Manifest Lock & F07 Negative Controls ===")
    v5_mdir = ROOT / "neumann_net" / "v5" / "manifests"
    v6_mdir = ROOT / "neumann_net" / "v6" / "manifests"
    m9 = _verify_all_9_locked_manifests(v5_mdir, v6_mdir)
    assert len(m9) == 9
    try:
        _parse_unique_seeds("0,1,0")
        raise AssertionError("Duplicate seed 0,1,0 was not rejected")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory(prefix="v6_f07_check_") as td:
        t_v5 = Path(td) / "v5"
        t_v6 = Path(td) / "v6"
        shutil.copytree(v5_mdir, t_v5)
        shutil.copytree(v6_mdir, t_v6)
        lock_p = t_v6 / "V5_MANIFEST_SHA256.json"
        d = json.loads(lock_p.read_text(encoding="utf-8"))
        d.pop("cf_test_500_sealed.jsonl")
        lock_p.write_text(json.dumps(d), encoding="utf-8")
        try:
            _verify_all_9_locked_manifests(t_v5, t_v6)
            raise AssertionError("Omitted lock entry was not rejected")
        except ValueError:
            pass
    print("  PASS: All 9 manifests (4 v6 + 5 v5) verified fail-closed; omitted lock entry & duplicate seed 0,1,0 rejected.")

    print("=== [9/15] v6.0: Pure-Tensor AST Audits (`core_v6.py`, `qwen_dualrail_v6.py`) ===")
    for fn in ("core_v6.py", "qwen_dualrail_v6.py"):
        res = full_file_ast_audit(ROOT / "neumann_net" / "v6" / fn)
        assert res["passed"], f"v6 AST audit failed on {fn}: {res}"
        print(f"  PASS: {fn} ({res['methods_checked']} methods checked, 0 violations)")

    print("=== [10/15] v6.0: Dyadic MOD_ARITH_5 (L=1023), Kogge-Stone 512d Carry & F01 Active-Index Deletion (W8A8 & BF16) ===")
    core6 = SlottedWSPCoreV6(d_reg=V5_D_REG, d_hid=V5_D_HID, slot3_entries=4096, d_addr=V5_D_ADDR)
    compile_v6_dyadic_chomsky(core6.slots[4], "MOD_ARITH_5")
    # Build an L=1023 official precedence expression (512 digits + 511 ops)
    sym_map = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "+": 5, "-": 6, "*": 7}
    ch_ex = json.loads((v6_mdir / "chomsky_v6_ext_L512_L1024_sealed.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    expr_s = ch_ex["input_str"]
    expected_ans = int(ch_ex["target"])
    r_ch = torch.zeros(1, len(expr_s), V5_D_REG)
    for ti, ch in enumerate(expr_s):
        r_ch[0, ti, V5_FSM_EV_START + sym_map[ch]] = 1.0
        r_ch[0, ti, V5_CE_FSM] = 1.0
    for mode in ("native_bf16", "w8a8"):
        o_ch, _ = core6.slots[4](r_ch, compute_mode=mode)
        pred = int(o_ch[0, -1, V5_FSM_OUT_START : V5_FSM_OUT_START + 5].argmax().item())
        assert pred == expected_ans, f"Dyadic MOD_ARITH_5 L={len(expr_s)} failed in {mode}: {pred} != {expected_ans}"

    # Kogge-Stone 512-digit worst-case carry chain: 999...9 + 1 = 000...0 (512 zeros + carry-out 1 at MSB)
    compile_v6_kogge_stone_bcd_adder(core6.slots[2], stride=1, base=V5_ARITH_BASE, ce_idx=V5_CE_ARITH)
    r_ar = torch.zeros(1, 513, V5_D_REG)
    for pos in range(512):
        da = 9
        db = 1 if pos == 0 else 0
        for bit in range(4):
            r_ar[0, pos, V5_ARITH_BASE + bit] = float((da >> bit) & 1)
            r_ar[0, pos, V5_ARITH_BASE + 4 + bit] = float((db >> bit) & 1)
        r_ar[0, pos, V5_CE_ARITH] = 1.0
    r_ar[0, 512, V5_CE_ARITH] = 1.0
    for mode in ("native_bf16", "w8a8"):
        o_ar, _ = core6.slots[2](r_ar, compute_mode=mode)
        # Every position 0..511 must output digit 0; position 512 (carry-out) must output digit 1!
        for pos in range(513):
            bits = (o_ar[0, pos, V5_ARITH_BASE + 10 : V5_ARITH_BASE + 14] > 0.5).to(torch.int64)
            dig = int(bits[0] + 2 * bits[1] + 4 * bits[2] + 8 * bits[3])
            exp_d = 1 if pos == 512 else 0
            assert dig == exp_d, f"Kogge-Stone 512d carry failed at pos={pos} in {mode}: {dig} != {exp_d}"

    # F01 Active-Index Scan Surgical Deletion (FIRST / MID / LAST through CanonHadamardScanBridgeV6)
    torch.manual_seed(20261230)
    V_SYN, D_SYN = 64, 256
    ew_syn = torch.randn(V_SYN, D_SYN)
    em_syn = ew_syn.mean(dim=0)
    bridge = CanonHadamardScanBridgeV6(d_soft=D_SYN, vocab_size=V_SYN, d_addr=V5_D_ADDR, n_rels=4, max_w=2)
    bridge.use_rel_binding.fill_(False)
    bridge.canon_table.copy_(torch.arange(V_SYN, dtype=torch.long))
    # Build 12 distinct single-token records
    toks12 = torch.arange(12, dtype=torch.long).view(12, 1)
    m_all, _ = bridge.compute_causal_hadamard_ngrams(toks12, ew_syn, em_syn, torch.float32)
    keys12 = m_all[:, 0, 0, :]  # (12, 256)
    vals12 = torch.randint(0, 2, (12, V5_D_ADDR), dtype=torch.float32) * 2.0 - 1.0
    compile_v6_associative_bank(core6.slots[3], keys12, vals12, max_hamming=16, ce_idx=V5_CE_KV)
    r_in12 = torch.zeros(12, 1, V5_D_REG)
    r_in12[:, 0, V5_CE_KV] = 1.0
    r_pre = bridge.write_scan_mar(toks12, ew_syn, em_syn, r_in12, core6.slots[3], rel_logits=None, compute_mode="w8a8")
    out_pre, _ = core6.slots[3](r_pre, compute_mode="w8a8")
    for del_idx in (0, 5, 11):
        core6.slots[3].hop_active_mask[del_idx] = False
        r_post = bridge.write_scan_mar(toks12, ew_syn, em_syn, r_in12, core6.slots[3], rel_logits=None, compute_mode="w8a8")
        out_post, _ = core6.slots[3](r_post, compute_mode="w8a8")
        assert float(out_post[del_idx, 0, V5_VALID_IDX].item()) == 0.0
        surv = [i for i in range(12) if i != del_idx]
        max_d = float((out_pre[surv] - out_post[surv]).abs().max().item())
        assert max_d == 0.0, f"F01 survivor diff nonzero for del_idx={del_idx}: {max_d}"
        core6.slots[3].hop_active_mask[del_idx] = True
    print(f"  PASS: Dyadic MOD_ARITH_5 (L={len(expr_s)}) & Kogge-Stone 512d carry 100% exact (BF16/W8A8); F01 FIRST/MID/LAST scan deletion max_diff=0.000000.")

    print("=== [11/15] v6.0: Exact Pairwise minH Verification on Packed 256-bit Key Banks ===")
    kb = json.loads((ROOT / "results/colab_v6_qwen4b/closure/cf_key_banks_packed.json").read_text(encoding="utf-8"))
    for scale_k, exp_rows, exp_minh in (("M_500", 683, 92), ("M_2000", 2740, 52)):
        obj = kb[scale_k]
        K = _hex_keys_to_bipolar(obj["keys_256bit_hex"])
        assert K.shape == (exp_rows, 256)
        H = torch.round((256.0 - K @ K.T) / 2.0).to(torch.int64)
        rec_ids = torch.tensor(obj["row_rec_ids"], dtype=torch.int64)
        diff_mask = rec_ids.unsqueeze(1) != rec_ids.unsqueeze(0)
        min_h = int(H[diff_mask].min().item())
        n_viol = int((H[diff_mask] <= 32).sum().item()) // 2
        assert min_h == exp_minh and n_viol == 0, f"{scale_k}: minH={min_h} (exp {exp_minh}), viol={n_viol}"
        print(f"  PASS: {scale_k:6s} -> {exp_rows:4d} rows, exact cross-record minH = {min_h}, pairs <= 32: {n_viol}")

    print("=== [12/15] v6.0: F04 Tokenized Negation Matcher & 442-Case / 1,768-Decision MQuAKE R3 Trace Recount ===")
    for txt, tgt, exp_ok in (
        ("Londonderry", "London", False),
        ("Parisian", "Paris", False),
        ("No, it is London.", "London", False),
        ("It is not London", "London", False),
        ("Neither Paris nor London", "London", False),
        ("The capital is London, UK.", "London", True),
        ("In the U.S., yes.", "U.S.", True),
        ("Saint-Denis, France", "Saint-Denis", True),
    ):
        ok, _, _ = _strict_answer_match(txt, [tgt])
        assert ok == exp_ok, f"Matcher fixture failed: ({txt!r}, {tgt!r}) -> {ok} != {exp_ok}"
    mq_traces = [json.loads(ln) for ln in (ROOT / "results/colab_v6_qwen4b/r3_patch/mquake_v6_per_case_trace_r3.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(mq_traces) == 442
    # Load aliases from sealed manifests so recomputation uses the exact manifest candidate lists
    alias_map = {}
    for sp_name, mf_name in (("2hop_full_240", "mquake_v6_catB_2hop_full240.jsonl"), ("3hop_disjoint_202", "mquake_v6_catB_3hop_disjoint.jsonl")):
        for row in (json.loads(ln) for ln in (v6_mdir / mf_name).read_text(encoding="utf-8").splitlines() if ln.strip()):
            cands = [row["new_answer"]] + list(row.get("new_answer_alias", []))
            alias_map[(sp_name, int(row["case_id"]))] = cands
    counts = {sp: {arm: [0, 0] for arm in ("base", "v54", "v6_bf16", "v6_w8")} for sp in ("2hop_full_240", "3hop_disjoint_202")}
    verified_dec = 0
    for tr in mq_traces:
        sp = tr["split"]
        cands = alias_map[(sp, int(tr["case_id"]))]
        cond = bool(tr["downstream_hops_known"]) and (not bool(tr["base_ok"]))
        for arm in ("base", "v54", "v6_bf16", "v6_w8"):
            ok, _, reason = _strict_answer_match(tr[f"{arm}_gen"], cands)
            assert ok == bool(tr[f"{arm}_ok"]) and reason == tr[f"{arm}_reason"], f"Mismatch {sp} #{tr['case_id']} {arm}"
            verified_dec += 1
            if ok:
                counts[sp][arm][0] += 1
                if cond:
                    counts[sp][arm][1] += 1
    assert verified_dec == 1768
    assert [counts["2hop_full_240"][a][0] for a in ("base", "v54", "v6_bf16", "v6_w8")] == [4, 5, 123, 124]
    assert [counts["2hop_full_240"][a][1] for a in ("base", "v54", "v6_bf16", "v6_w8")] == [0, 1, 113, 114]
    assert [counts["3hop_disjoint_202"][a][0] for a in ("base", "v54", "v6_bf16", "v6_w8")] == [2, 2, 38, 40]
    assert [counts["3hop_disjoint_202"][a][1] for a in ("base", "v54", "v6_bf16", "v6_w8")] == [0, 0, 34, 35]
    print("  PASS: 1,768/1,768 MQuAKE R3 decisions & reasons reproduced exactly (2-hop 124/240 full, 114/163 cond; 3-hop 40/202 full, 35/64 cond).")

    print("=== [13/15] v6.0: F05 Recursively Purged 3,200-Entity SVD 10-Way Zero-Overlap Check ===")
    svd_obj = json.loads((ROOT / "results/colab_v6_qwen4b/r3_patch/purged_svd_3200_entities.json").read_text(encoding="utf-8"))
    ents = {_norm_ent(e) for e in svd_obj["entities_3200"]}
    assert len(svd_obj["entities_3200"]) == 3200
    forb = set()
    for fn in ("cf_dev_500.jsonl", "cf_test_500_sealed.jsonl"):
        for r in (json.loads(ln) for ln in (v5_mdir / fn).read_text(encoding="utf-8").splitlines() if ln.strip()):
            for k in ("subject", "target_true", "target_new"):
                if r.get(k):
                    forb.add(_norm_ent(r[k]))
    for fn in ("mquake_v6_catB_2hop_full240.jsonl", "mquake_v6_catB_3hop_disjoint.jsonl"):
        for r in (json.loads(ln) for ln in (v6_mdir / fn).read_text(encoding="utf-8").splitlines() if ln.strip()):
            for k in ("answer", "new_answer"):
                if r.get(k):
                    forb.add(_norm_ent(r[k]))
            for k in ("answer_alias", "new_answer_alias"):
                for a in r.get(k, []) or []:
                    forb.add(_norm_ent(a))
            for rw in r.get("requested_rewrite", []) or []:
                for k in ("subject",):
                    if rw.get(k):
                        forb.add(_norm_ent(rw[k]))
                for subk in ("target_true", "target_new"):
                    v = rw.get(subk)
                    if isinstance(v, dict) and v.get("str"):
                        forb.add(_norm_ent(v["str"]))
                    elif isinstance(v, str):
                        forb.add(_norm_ent(v))
            for hkey in ("single_hops", "new_single_hops"):
                for h in r.get(hkey, []) or []:
                    if isinstance(h, dict):
                        for k in ("answer", "subject"):
                            if h.get(k):
                                forb.add(_norm_ent(h[k]))
                        for a in h.get("answer_alias", []) or []:
                            forb.add(_norm_ent(a))
    overlap = ents & forb
    assert len(overlap) == 0, f"SVD overlap detected: {list(overlap)[:5]}"
    print(f"  PASS: 3,200 purged SVD entities have 0 overlap against all {len(forb):,} forbidden eval/nested-hop entities.")

    print("=== [14/15] v6.0: F09 Per-Case 1,000-NS & 340-SSDR Trace Recount ===")
    ns_rows = [json.loads(ln) for ln in (ROOT / "results/colab_v6_qwen4b/r3_patch/cf_ns_per_case_trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ns_rows) == 1000
    ns_ok = {k: sum(1 for r in ns_rows if r[f"{k}_strict_ok"]) for k in ("base_bf16", "base_w8", "m500_w8", "m2000_w8")}
    ns_trig = {k: sum(1 for r in ns_rows if r[f"{k}_slot3_valid"]) for k in ("m500_w8", "m2000_w8")}
    assert ns_ok == {"base_bf16": 833, "base_w8": 830, "m500_w8": 828, "m2000_w8": 827}
    assert ns_trig == {"m500_w8": 2, "m2000_w8": 11}
    ssdr_rows = [json.loads(ln) for ln in (ROOT / "results/colab_v6_qwen4b/r3_patch/cf_ssdr_34rel_per_case_trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ssdr_rows) == 340
    s500 = sum(1 for r in ssdr_rows if r["m500_w8_slot3_valid"])
    s2000 = sum(1 for r in ssdr_rows if r["m2000_w8_slot3_valid"])
    assert s500 == 4 and s2000 == 4
    print(f"  PASS: 1,000 NS rows ({ns_ok}, Slot-3 triggers={ns_trig}) & 340 SSDR rows ({s500}/340 at M=500, {s2000}/340 at M=2,000) reproduced.")

    print("=== [15/15] v6.0: Regenerating Publication Figure (Fig 15) from Raw JSONs ===")
    cp3 = subprocess.run([sys.executable, str(ROOT / "neumann_net" / "v6" / "plot_v6_figures.py")], capture_output=True, text=True, check=True, env=sub_env)
    print(" ", cp3.stdout.strip())
    print(f"\nALL 15 VERIFICATION CHECKS (v5.4 + v6.0) PASSED in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
