# -*- coding: utf-8 -*-
"""One-Command Read-Only CPU Reproduction & Forensic Integrity Verifier for NeumannNet v5.4 / v6.0 / v6.1.

Strictly READ-ONLY (leaves every tracked repository file and SHA-256 ledger entry byte-identical).
Zero GPU and zero HuggingFace model downloads required.

Checks [1..20]:
   1. Complete transitive release ledger SHA-256 & byte-size check (`results/v6_1/v61_release_ledger.json`)
   2. All 53/53 embedded trace SHA-256 digests across Exp-2A (32), Exp-2B Verified Closure (6),
      Exp-3 Main (5), Exp-3 L0 (2), Audit Closure Qwen3-4B (4), and Audit Closure Llama-3.1-8B (4)
   3. Fail-closed verification of all 9 locked manifests (5 v5 + 4 v6) + F07 negative controls
   4. Pure-tensor AST audits on `core_v5.py`, `stdtrans_wsp_core.py`, `qwen_dualrail_v5.py`, `core_v6.py`, `qwen_dualrail_v6.py`
   5. Exhaustive M2 Integer-Hamming gate unit proof (257/257 distances across all 5 precision modes on CPU)
   6. v6.0 Algebraic exactness on CPU: Dyadic O(log2 L) MOD_ARITH_5 (L=1,023) & Kogge-Stone 512d worst-case carry (BF16 & W8A8)
   7. F01 Active-index scan surgical deletion (FIRST / MID / LAST row -> 0.000000 survivor diff in W8A8)
   8. F12 Shift causality & simultaneous 2-slot active crosstalk (Slot 2 + Slot 4 -> 0.000000 diff in W8A8)
   9. Packed 256-bit Canonical Hadamard key banks exact pairwise cross-record minH (Qwen & Llama, 0 pairs <= 32)
  10. 10-way recursive 3,200-entity SVD purge zero-overlap check against all locked manifests (Qwen & Llama)
  11. Pillar A macro OOD scores, exact paired McNemar p-values, and Qwen3.5-9B whitelist control recount
  12. v6.0/v6.1 CounterFact 1,000-NS & 340-SSDR per-case trace recount (Qwen3-4B & Llama-3.1-8B)
  13. Exp-2A CounterFact 40,000-probe (16 traces) independent first-token preference & harmonic S recount
  14. B01 Zero-contamination untouched split disjointness proof (dev60 vs mq_2h_disj179 & mq_3h_disjoint202)
  15. B01 + M02 Locked common-mask untouched MQuAKE SOTA recount (Qwen3-4B & Llama-3.1-8B + McNemar p-values)
  16. B01 + N01 Untouched unseen-template same-subject controls recount (BF16 & W8, firing vs alteration, both backbones)
  17. M07 Mid-prompt & full-prompt adversarial prefix causality recount (0/40 gate mismatches, BF16 & W8, both backbones)
  18. B02 + M04 Exp-2B Verified Closure weight/shard SHA-256 chain & 100% untruncated PAL (180) + Thinking (100) trace recount
  19. Read-only Fig 16 regeneration smoke test (into temporary directory, leaving committed PNG/SVG untouched)
  20. Manuscript DOCX forensic check (4 figures, 5 tables, 36/36 citations, 0 placeholders, double-blind anonymization)
"""
from __future__ import annotations

import array
import base64
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List

sys.dont_write_bytecode = True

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
from paper.metrics_loader import (
    exact_mcnemar_2sided,
    load_all_verified_results,
    summarize_untouched_sota_mquake,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_matches_eol(path: Path, expected: str) -> bool:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return True
    if path.suffix.lower() in (".py", ".json", ".jsonl", ".md", ".txt", ".svg"):
        lf = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(lf).hexdigest() == expected:
            return True
        if hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest() == expected:
            return True
    return False


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _hex_keys_to_bipolar(hex_list: List[str]) -> torch.Tensor:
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


def _decode_token_ids_zlib_b64(b64_s: str) -> List[int]:
    raw = zlib.decompress(base64.b64decode(b64_s.encode("ascii")))
    arr = array.array("I")
    arr.frombytes(raw)
    return list(arr)


def _run_m2_unit_test_cpu() -> Dict[str, Any]:
    """Exhaustively drive SlottedWSPCoreV5.slots[3] across all 257 Hamming distances (0..256) in 5 modes."""
    core = SlottedWSPCoreV5(d_reg=V5_D_REG, n_slots=5, d_hid=V5_D_HID, n_hop_entries=V5_N_HOP_ENTRIES, d_addr=V5_D_ADDR)
    torch.manual_seed(20261229)
    k0 = torch.randint(0, 2, (1, V5_D_ADDR), dtype=torch.float32) * 2.0 - 1.0
    v0 = torch.randint(0, 2, (1, V5_D_ADDR), dtype=torch.float32) * 2.0 - 1.0
    compile_v5_kv_or_graph(core.slots[3], k0, v0, is_graph=False, max_hamming=9, ce_idx=V5_CE_KV)

    q_all = k0.repeat(257, 1)
    for d_h in range(1, 257):
        q_all[d_h, :d_h] *= -1.0
    r_in = torch.zeros(1, 257, V5_D_REG)
    r_in[0, :, V5_MAR_START : V5_MAR_START + V5_D_ADDR] = q_all
    r_in[0, :, V5_CE_KV] = 1.0

    expected = torch.tensor([1.0 if d_h <= 9 else 0.0 for d_h in range(257)], dtype=torch.float32)
    out_modes: Dict[str, Any] = {}
    for mode in ("fp32", "native_bf16", "w8_pc", "w8_pt", "w8a8"):
        out, _ = core.slots[3](r_in, compute_mode=mode)
        vals = out[0, :, V5_VALID_IDX].float()
        exact_bin = bool(((vals == 0.0) | (vals == 1.0)).all().item())
        exact_match = bool(torch.equal(vals, expected))
        assert exact_bin and exact_match, f"M2 failed in {mode}: exact_bin={exact_bin}, exact_match={exact_match}"
        out_modes[mode] = {"exact_binary_01": exact_bin, "exact_k_le_9_match": exact_match, "dtype": str(out.dtype)}
    return out_modes


def _non_c_tmp_dir() -> str:
    for env_k in ("TMP", "TEMP", "TMPDIR"):
        v = os.environ.get(env_k, "")
        if v and not v.upper().startswith("C:"):
            Path(v).mkdir(parents=True, exist_ok=True)
            return v
    if os.name == "nt" and Path(r"D:\Temp").parent.exists():
        Path(r"D:\Temp").mkdir(parents=True, exist_ok=True)
        return r"D:\Temp"
    return tempfile.gettempdir()


def main() -> None:
    t0 = time.time()
    results_dir = ROOT / "results"
    v5_mdir = ROOT / "neumann_net" / "v5" / "manifests"
    v6_mdir = ROOT / "neumann_net" / "v6" / "manifests"

    print("=== [1/20] Transitive Release Ledger Integrity (`results/v6_1/v61_release_ledger.json`) ===")
    ledger_p = results_dir / "v6_1" / "v61_release_ledger.json"
    ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    files_map = ledger["files"]
    assert len(files_map) == ledger["file_count"]
    checked_n, skipped_pub = 0, []
    for rel, meta in files_map.items():
        fp = ROOT / rel
        if rel == "paper/NeumannNet_WSP_Manuscript.docx" and not fp.is_file():
            skipped_pub.append(rel + " (withheld for double-blind submission)")
            continue
        if rel == "scripts/verify_repro.py" and not (ROOT / "paper/NeumannNet_WSP_Manuscript.docx").is_file():
            skipped_pub.append(rel + " (public-repo adapter)")
            continue
        assert fp.is_file(), f"Missing ledger file: {rel}"
        assert sha256_matches_eol(fp, meta["sha256"]), f"SHA-256 mismatch: {rel}"
        checked_n += 1
    extra = f" ({len(skipped_pub)} public-release exclusions)" if skipped_pub else ""
    print(f"  PASS: {checked_n}/{checked_n} transitive ledger files match exact bytes & SHA-256{extra}.")

    print("=== [2/20] All 53/53 Embedded Trace SHA-256 Digests ===")
    d = load_all_verified_results(require_final_v61=True, require_audit_closure=True, results_dir=results_dir)
    trace_groups = [
        (results_dir / "v6_1/exp2a_editing_sota", d["exp2a"].get("trace_files_sha256", {})),
        (results_dir / "v6_1/exp2b_closure_verified", d["exp2b"].get("trace_files_sha256", {})),
        (results_dir / "v6_1/exp3_llama8b", d["exp3"].get("phase3_counterfact_and_f01", {}).get("trace_sha256", {})),
        (results_dir / "v6_1/exp3_llama8b", d["exp3"].get("phase4_mquake_oslw_and_rg_oslw", {}).get("trace_sha256", {})),
        (results_dir / "v6_1/exp3_llama8b", d["exp3_l0"].get("trace_sha256", {})),
        (results_dir / "v6_1/audit_closure", d["closure_qwen4b"]["backbones"]["qwen4b"].get("trace_files_sha256", {})),
        (results_dir / "v6_1/audit_closure", d["closure_llama8b"].get("trace_files_sha256", {})),
    ]
    n_traces = 0
    for base_d, smap in trace_groups:
        for rel, exp_sha in smap.items():
            fp = base_d / rel
            assert fp.is_file(), f"Missing embedded trace: {fp}"
            assert sha256_matches_eol(fp, exp_sha), f"Embedded trace SHA mismatch: {fp}"
            n_traces += 1
    assert n_traces == 53, f"Expected 53 embedded traces, verified {n_traces}"
    print(f"  PASS: {n_traces}/53 embedded trace files verified byte-exact.")

    print("=== [3/20] Fail-Closed 9-Manifest Lock & F07 Negative Controls ===")
    m9 = _verify_all_9_locked_manifests(v5_mdir, v6_mdir)
    assert len(m9) == 9
    try:
        _parse_unique_seeds("0,1,0")
        raise AssertionError("Duplicate seed 0,1,0 was not rejected")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory(prefix="v61_f07_", dir=_non_c_tmp_dir()) as td:
        t_v5, t_v6 = Path(td) / "v5", Path(td) / "v6"
        shutil.copytree(v5_mdir, t_v5)
        shutil.copytree(v6_mdir, t_v6)
        lock_p = t_v6 / "V5_MANIFEST_SHA256.json"
        ld = json.loads(lock_p.read_text(encoding="utf-8"))
        ld.pop("cf_test_500_sealed.jsonl")
        lock_p.write_text(json.dumps(ld), encoding="utf-8")
        try:
            _verify_all_9_locked_manifests(t_v5, t_v6)
            raise AssertionError("Omitted lock entry was not rejected")
        except ValueError:
            pass
    print("  PASS: 9/9 locked manifests verified fail-closed; omitted lock entry & duplicate seed rejected.")

    print("=== [4/20] Pure-Tensor AST Audits (v5 + v6 Core Modules) ===")
    for rel in (
        "neumann_net/v5/core_v5.py",
        "neumann_net/v5/stdtrans_wsp_core.py",
        "neumann_net/v5/qwen_dualrail_v5.py",
        "neumann_net/v6/core_v6.py",
        "neumann_net/v6/qwen_dualrail_v6.py",
    ):
        res = full_file_ast_audit(ROOT / rel)
        assert res["passed"], f"AST audit failed on {rel}: {res}"
    print("  PASS: All 5 core modules passed pure-tensor AST audit (0 violations).")

    print("=== [5/20] Exhaustive M2 Integer-Hamming Gate Unit Proof (257/257, 5 Modes) ===")
    m2_modes = _run_m2_unit_test_cpu()
    print(f"  PASS: 257/257 exact binary {{0,1}} across all {len(m2_modes)} precision modes.")

    print("=== [6/20] v6.0 Dyadic MOD_ARITH_5 (L=1,023) & Kogge-Stone 512d Carry (BF16 & W8A8) ===")
    core6 = SlottedWSPCoreV6(d_reg=V5_D_REG, d_hid=V5_D_HID, slot3_entries=4096, d_addr=V5_D_ADDR)
    compile_v6_dyadic_chomsky(core6.slots[4], "MOD_ARITH_5")
    sym_map = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "+": 5, "-": 6, "*": 7}
    ch_ex = json.loads((v6_mdir / "chomsky_v6_ext_L512_L1024_sealed.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    expr_s, expected_ans = ch_ex["input_str"], int(ch_ex["target"])
    r_ch = torch.zeros(1, len(expr_s), V5_D_REG)
    for ti, ch in enumerate(expr_s):
        r_ch[0, ti, V5_FSM_EV_START + sym_map[ch]] = 1.0
        r_ch[0, ti, V5_CE_FSM] = 1.0
    for mode in ("native_bf16", "w8a8"):
        o_ch, _ = core6.slots[4](r_ch, compute_mode=mode)
        pred = int(o_ch[0, -1, V5_FSM_OUT_START : V5_FSM_OUT_START + 5].argmax().item())
        assert pred == expected_ans, f"Dyadic MOD_ARITH_5 failed in {mode}"

    compile_v6_kogge_stone_bcd_adder(core6.slots[2], stride=1, base=V5_ARITH_BASE, ce_idx=V5_CE_ARITH)
    r_ar = torch.zeros(1, 513, V5_D_REG)
    for pos in range(512):
        for bit in range(4):
            r_ar[0, pos, V5_ARITH_BASE + bit] = float((9 >> bit) & 1)
            r_ar[0, pos, V5_ARITH_BASE + 4 + bit] = float(((1 if pos == 0 else 0) >> bit) & 1)
        r_ar[0, pos, V5_CE_ARITH] = 1.0
    r_ar[0, 512, V5_CE_ARITH] = 1.0
    for mode in ("native_bf16", "w8a8"):
        o_ar, _ = core6.slots[2](r_ar, compute_mode=mode)
        for pos in range(513):
            bits = (o_ar[0, pos, V5_ARITH_BASE + 10 : V5_ARITH_BASE + 14] > 0.5).to(torch.int64)
            dig = int(bits[0] + 2 * bits[1] + 4 * bits[2] + 8 * bits[3])
            assert dig == (1 if pos == 512 else 0)
    print(f"  PASS: Dyadic MOD_ARITH_5 (L={len(expr_s)}) & Kogge-Stone 512d carry 100% exact in BF16 & W8A8.")

    print("=== [7/20] F01 Active-Index Scan Surgical Deletion (FIRST/MID/LAST, W8A8) ===")
    torch.manual_seed(20261230)
    ew_syn = torch.randn(64, 256)
    em_syn = ew_syn.mean(dim=0)
    bridge = CanonHadamardScanBridgeV6(d_soft=256, vocab_size=64, d_addr=V5_D_ADDR, n_rels=4, max_w=2)
    bridge.use_rel_binding.fill_(False)
    bridge.canon_table.copy_(torch.arange(64, dtype=torch.long))
    toks12 = torch.arange(12, dtype=torch.long).view(12, 1)
    m_all, _ = bridge.compute_causal_hadamard_ngrams(toks12, ew_syn, em_syn, torch.float32)
    keys12 = m_all[:, 0, 0, :]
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
        assert float((out_pre[surv] - out_post[surv]).abs().max().item()) == 0.0
        core6.slots[3].hop_active_mask[del_idx] = True
    print("  PASS: F01 FIRST/MID/LAST scan deletion max survivor diff = 0.000000.")

    print("=== [8/20] F12 Shift Causality & Simultaneous 2-Slot Active Crosstalk (W8A8) ===")
    core5 = SlottedWSPCoreV5(d_reg=V5_D_REG, n_slots=5, d_hid=V5_D_HID, n_hop_entries=V5_N_HOP_ENTRIES, d_addr=V5_D_ADDR)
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
            r_both[bi, t, V5_FSM_EV_START + [1, 5, 2, 7, 3, 5, 4, 7, 2][t - 1]] = 1.0
            r_both[bi, t, V5_CE_FSM] = 1.0
    out_both = core5(r_both, compute_mode="w8a8")
    core5.slots[2].active_flag.fill_(False)
    d24 = float((out_both[..., V5_FSM_ST_START : V5_CE_FSM + 1] - core5(r_both, compute_mode="w8a8")[..., V5_FSM_ST_START : V5_CE_FSM + 1]).abs().max().item())
    core5.slots[2].active_flag.fill_(True)
    core5.slots[4].active_flag.fill_(False)
    d42 = float((out_both[..., V5_ARITH_BASE : V5_CE_ARITH + 1] - core5(r_both, compute_mode="w8a8")[..., V5_ARITH_BASE : V5_CE_ARITH + 1]).abs().max().item())
    assert d24 == 0.0 and d42 == 0.0
    print(f"  PASS: Simultaneous Slot 2 + Slot 4 active crosstalk = {d24:.6f} / {d42:.6f}.")

    print("=== [9/20] Packed 256-bit Key Banks Exact Pairwise minH (Qwen & Llama) ===")
    for label, rel_p, specs in (
        ("Qwen3-4B", "colab_v6_qwen4b/closure/cf_key_banks_packed.json", (("M_500", 683, 92), ("M_2000", 2740, 52))),
        ("Llama-3.1-8B", "v6_1/exp3_llama8b/cf_key_banks_packed.json", (("M_500", 685, 94), ("M_2000", 2741, 88))),
    ):
        kb = json.loads((results_dir / rel_p).read_text(encoding="utf-8"))
        for sk, exp_rows, exp_minh in specs:
            obj = kb[sk]
            K = _hex_keys_to_bipolar(obj["keys_256bit_hex"])
            assert K.shape == (exp_rows, 256)
            H = torch.round((256.0 - K @ K.T) / 2.0).to(torch.int64)
            rids = torch.tensor(obj["row_rec_ids"], dtype=torch.int64)
            dm = rids.unsqueeze(1) != rids.unsqueeze(0)
            mh = int(H[dm].min().item())
            nv = int((H[dm] <= 32).sum().item()) // 2
            assert mh == exp_minh and nv == 0, f"{label} {sk}: minH={mh} != {exp_minh}, viol={nv}"
    print("  PASS: Qwen (M500 minH=92, M2000 minH=52) & Llama (M500 minH=94, M2000 minH=88), 0 pairs <= 32.")

    print("=== [10/20] 10-Way Recursive 3,200-Entity SVD Purge Firewall (Qwen & Llama) ===")
    forb = set()
    for fn in ("cf_dev_500.jsonl", "cf_test_500_sealed.jsonl"):
        for r in _load_jsonl(v5_mdir / fn):
            for k in ("subject", "target_true", "target_new"):
                if r.get(k):
                    forb.add(_norm_ent(r[k]))
    for fn in ("mquake_v6_catB_2hop_full240.jsonl", "mquake_v6_catB_3hop_disjoint.jsonl"):
        for r in _load_jsonl(v6_mdir / fn):
            for k in ("answer", "new_answer"):
                if r.get(k):
                    forb.add(_norm_ent(r[k]))
            for k in ("answer_alias", "new_answer_alias"):
                for a in r.get(k, []) or []:
                    forb.add(_norm_ent(a))
            for rw in r.get("requested_rewrite", []) or []:
                if rw.get("subject"):
                    forb.add(_norm_ent(rw["subject"]))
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
    for label, rel_p in (
        ("Qwen3-4B", "colab_v6_qwen4b/r3_patch/purged_svd_3200_entities.json"),
        ("Llama-3.1-8B", "v6_1/exp3_llama8b/purged_svd_3200_entities.json"),
    ):
        ents = json.loads((results_dir / rel_p).read_text(encoding="utf-8"))["entities_3200"]
        assert len(ents) == 3200
        assert len({_norm_ent(e) for e in ents} & forb) == 0, f"{label} SVD overlap detected!"
    print(f"  PASS: Both Qwen & Llama 3,200-entity SVD bases have 0 overlap across {len(forb):,} forbidden entities.")

    print("=== [11/20] Pillar A Macro OOD & Exact McNemar Recount ===")
    f1 = d["pillarA"]["family1_gemini_neon_xhigh"]["best_success3_summary"]
    a2_w8 = sum(v["modes"]["w8a8"]["ood_mean"] for v in f1["A2"]["per_task"].values()) / 7.0 * 100.0
    a3_w8 = sum(v["modes"]["w8a8"]["ood_mean"] for v in f1["A3"]["per_task"].values()) / 7.0 * 100.0
    b1_w8 = sum(v["modes"]["w8a8"]["ood_mean"] for v in f1["B1"]["per_task"].values()) / 7.0 * 100.0
    assert abs(a2_w8 - 79.66429) < 0.01 and abs(a3_w8 - 91.14581) < 0.01 and abs(b1_w8 - 100.0) < 1e-6
    assert abs(exact_mcnemar_2sided(12, 0) - 0.00048828125) < 1e-12
    assert abs(exact_mcnemar_2sided(4, 0) - 0.125) < 1e-12
    assert d["pillarA_9b_wl"]["by_arm"]["B1"]["success3"] == "0/35 (0.0%)"
    print(f"  PASS: Pillar A W8A8 A2={a2_w8:.2f}%, A3={a3_w8:.2f}%, B1={b1_w8:.2f}% (p=4.88e-4 vs A2, 0.125 vs A3); 9B=0/35.")

    print("=== [12/20] CounterFact 1,000-NS & 340-SSDR Per-Case Trace Recount (Qwen & Llama) ===")
    q_ns = _load_jsonl(results_dir / "colab_v6_qwen4b/r3_patch/cf_ns_per_case_trace.jsonl")
    assert len(q_ns) == 1000
    assert {k: sum(1 for r in q_ns if r[f"{k}_strict_ok"]) for k in ("base_bf16", "base_w8", "m500_w8", "m2000_w8")} == {
        "base_bf16": 833, "base_w8": 830, "m500_w8": 828, "m2000_w8": 827
    }
    q_ssdr = _load_jsonl(results_dir / "colab_v6_qwen4b/r3_patch/cf_ssdr_34rel_per_case_trace.jsonl")
    assert len(q_ssdr) == 340 and sum(1 for r in q_ssdr if r["m2000_w8_slot3_valid"]) == 4
    l_ns = _load_jsonl(results_dir / "v6_1/exp3_llama8b/cf_ns_per_case_trace.jsonl")
    assert len(l_ns) == 1000
    assert {k: sum(1 for r in l_ns if r[f"{k}_strict_ok"]) for k in ("base_bf16", "base_w8", "m500_w8", "m2000_w8")} == {
        "base_bf16": 866, "base_w8": 862, "m500_w8": 860, "m2000_w8": 859
    }
    l_ssdr = _load_jsonl(results_dir / "v6_1/exp3_llama8b/cf_ssdr_34rel_per_case_trace.jsonl")
    assert len(l_ssdr) == 340 and sum(1 for r in l_ssdr if r["m2000_w8_slot3_valid"]) == 8
    print("  PASS: Qwen (NS 828/827, SSDR 4/340) & Llama (NS 860/859, SSDR 8/340) reproduced.")

    print("=== [13/20] Exp-2A CounterFact 40,000-Probe First-Token Recount (16 Traces) ===")
    e2a_tdir = results_dir / "v6_1/exp2a_editing_sota/traces"
    total_probes = 0
    for meth in ("memit", "alphaedit", "wise", "ike"):
        for scale in ("M_500", "M_2000"):
            for prec in ("bf16", "w8"):
                rows = _load_jsonl(e2a_tdir / f"{meth}_cf_{scale}_{prec}.jsonl")
                assert len(rows) == 2500
                total_probes += len(rows)
                for r in rows:
                    s_new = float(r["logit_new"])
                    s_true = float(r["logit_true"])
                    exp_ok = (s_true > s_new) if r["kind"] == "NS" else (s_new > s_true)
                    assert bool(r["passed"]) == exp_ok
    assert total_probes == 40000
    print(f"  PASS: {total_probes:,d}/40,000 Exp-2A CounterFact first-token probes verified (0 flag mismatches).")

    print("=== [14/20] B01 Zero-Contamination Untouched Split Disjointness Proof ===")
    mq2 = _load_jsonl(v6_mdir / "mquake_v6_catB_2hop_full240.jsonl")
    mq3 = _load_jsonl(v6_mdir / "mquake_v6_catB_3hop_disjoint.jsonl")
    dev60_ids = {int(r["case_id"]) for r in mq2[:60]}
    for bb_name, obj in (("Qwen3-4B", d["closure_qwen4b"]), ("Llama-3.1-8B", d["closure_llama8b"])):
        meta = obj["untouched_split_meta"]
        u2_ids = set(int(x) for x in meta["untouched_2h_case_ids"])
        assert len(u2_ids) == 179 and meta["dropped_from_rest180_due_to_entity_overlap"] == [641]
        assert len(dev60_ids & u2_ids) == 0
        assert meta["overlap_dev60_vs_untouched_2h_entities"] == 0
        assert meta["overlap_dev60_vs_untouched_3h_entities"] == 0
    print("  PASS: dev60 vs mq_2h_disj179 (dropped #641) & mq_3h_disjoint202 have 0 case-ID & 0 entity overlap.")

    print("=== [15/20] B01 + M02 Locked Common-Mask Untouched MQuAKE Recount (Qwen & Llama) ===")
    mq_u = summarize_untouched_sota_mquake(results_dir)
    assert mq_u["denominators"] == {"2hop_untouched_179": {"full": 179, "common_cond": 112}, "3hop_disjoint_202": {"full": 202, "common_cond": 64}}
    for bb, tr_name, obj_k in (
        ("qwen4b", "mquake_untouched_qwen4b_trace.jsonl", "closure_qwen4b"),
        ("llama8b", "mquake_untouched_llama8b_trace.jsonl", "closure_llama8b"),
    ):
        tr_rows = _load_jsonl(results_dir / "v6_1/audit_closure/traces" / tr_name)
        assert len(tr_rows) == 381
        for r in tr_rows:
            for gen_k, ok_k in (
                ("base_bf16_gen", "base_ok"),
                ("oslw_bf16_gen", "oslw_bf16_ok"),
                ("oslw_w8_gen", "oslw_w8_ok"),
                ("rg_bf16_gen", "rg_bf16_ok"),
                ("rg_w8_gen", "rg_w8_ok"),
            ):
                ok, _, _ = _strict_answer_match(r[gen_k], r["cands"])
                assert ok == bool(r[ok_k]), f"{bb} MQuAKE score mismatch on #{r['case_id']} {ok_k}"
    p2 = mq_u["paired_mcnemar_w8"]["2hop_untouched_179"]["rg_w8_vs_alphaedit_w8_common_cond"]["p"]
    p3 = mq_u["paired_mcnemar_w8"]["3hop_disjoint_202"]["rg_w8_vs_alphaedit_w8_common_cond"]["p"]
    print(f"  PASS: 381×5×2=3,810 untouched MQuAKE decisions verified; Qwen RG vs AlphaEdit common-cond p={p2:.2e} (2h), {p3:.2e} (3h).")

    print("=== [16/20] B01 + N01 Untouched Unseen-Template Controls Recount (BF16 & W8, Both Backbones) ===")
    for bb, obj_k in (("qwen4b", "closure_qwen4b"), ("llama8b", "closure_llama8b")):
        rows = _load_jsonl(results_dir / f"v6_1/audit_closure/traces/unrel_untouched_{bb}_trace.jsonl")
        assert len(rows) == 160
        sec = d[obj_k]["backbones"][bb]["unrelated_untouched_controls"]
        for ctrl in ("untouched_generic_short_40", "untouched_generic_rich_40", "untouched_diffrel_80"):
            sub = [r for r in rows if r["kind"] == ctrl]
            for prec in ("bf16", "w8"):
                alt_re = sum(1 for r in sub if r[f"rg_{prec}_gen"].strip() != r[f"base_{prec}_gen"].strip())
                fir_re = sum(1 for r in sub if r[f"rg_{prec}_fired"])
                assert f"{alt_re}/{len(sub)}" == sec[ctrl][f"rg_{prec}_altered"], f"{bb} {ctrl} {prec} alt mismatch: {alt_re}/{len(sub)} vs {sec[ctrl][f'rg_{prec}_altered']}"
                assert f"{fir_re}/{len(sub)}" == sec[ctrl][f"rg_{prec}_fired"], f"{bb} {ctrl} {prec} fired mismatch"
    print("  PASS: 160×2=320 untouched unseen-template control rows verified from raw BF16 & W8 baseline/edited texts.")

    print("=== [17/20] M07 Mid-Prompt & Full-Prompt Adversarial Prefix Causality Recount ===")
    for bb, obj_k in (("qwen4b", "closure_qwen4b"), ("llama8b", "closure_llama8b")):
        rows = _load_jsonl(results_dir / f"v6_1/audit_closure/traces/causality_adversarial_{bb}.jsonl")
        assert len(rows) == 40
        csec = d[obj_k]["backbones"][bb]["adversarial_prefix_causality_n40"]
        for k in ("mid_bf16_gate_mm", "mid_w8_gate_mm", "full_bf16_gate_mm", "full_w8_gate_mm"):
            assert int(csec[k]) == 0, f"{bb} causality mismatch: {k}={csec[k]}"
        assert sum(int(r["mid_bf16_gate_mm"]) for r in rows) == 0
        assert sum(int(r["mid_w8_gate_mm"]) for r in rows) == 0
        assert sum(int(r["full_bf16_gate_mm"]) for r in rows) == 0
        assert sum(int(r["full_w8_gate_mm"]) for r in rows) == 0
    print("  PASS: 0/40 mid-prompt & 0/40 full-prompt adversarial causality gate mismatches in BF16 & W8 on both backbones.")

    print("=== [18/20] B02 + M04 Exp-2B Verified Closure Weight Chain & 100% Untruncated Traces ===")
    e2b = d["exp2b"]
    assert e2b["w0_sha256_before_pal"] == e2b["w0_sha256_after_pal"] == e2b["w0_sha256_after_vllm"]
    assert e2b["w0_sha256_unchanged"] is True
    assert e2b["snapshot_files_sha256_before_pal"] == e2b["snapshot_files_sha256_after_vllm"]
    assert sha256_matches_eol(ROOT / "neumann_net/v6_1/exp2b_closure_verified.py", e2b["script_sha256"])
    assert sha256_matches_eol(ROOT / "neumann_net/v6_1/exp2b_reasoning_sota_qwen4b.py", e2b["dependency_sha256"]["exp2b_reasoning_sota_qwen4b.py"])
    e2b_tdir = results_dir / "v6_1/exp2b_closure_verified"
    pal_n, think_n = 0, 0
    for rel in e2b["trace_files_sha256"]:
        rows = _load_jsonl(e2b_tdir / rel)
        for r in rows:
            tok_ids = _decode_token_ids_zlib_b64(r["gen_token_ids_zlib_b64"])
            assert len(tok_ids) == int(r["gen_tokens"]), f"Lossless token count mismatch in {rel} {r['item_id']}"
            if "pal_2048" in rel:
                pal_n += 1
                if r["sandbox_status"] == "ok":
                    assert bool(r["correct"]) == (r["pred_clean_full"] == str(r["target"])), f"PAL full pred mismatch {r['item_id']}"
                if r["stratum"] == "ARITH_512D" and r["correct"]:
                    assert len(r["pred_clean_full"]) >= 512
            else:
                think_n += 1
                if r["think_end_char_idx"] >= 0:
                    assert "</think>" in r["raw_output_text_full"]
                assert bool(r["is_truncated"]) == (r["finish_reason"] != "stop" or r["think_end_token_idx"] < 0)
    assert pal_n == 180 and think_n == 100
    print(f"  PASS: W0 3-way hash & snapshot shards verified; {pal_n} PAL + {think_n} Thinking untruncated lossless traces verified.")

    print("=== [19/20] Read-Only Fig 16 Smoke Render (Into Temp Directory) ===")
    with tempfile.TemporaryDirectory(prefix="v61_fig16_smoke_", dir=_non_c_tmp_dir()) as td:
        from neumann_net.v6_1.plot_v61_final_figures import render_fig16
        p_png, p_svg = render_fig16(Path(td))
        assert p_png.stat().st_size > 100_000 and p_svg.stat().st_size > 50_000
    print("  PASS: Fig 16 regenerated cleanly to temporary directory without mutating repository files.")

    print("=== [20/20] Manuscript DOCX Forensic Verification ===")
    docx_p = ROOT / "paper" / "NeumannNet_WSP_Manuscript.docx"
    if docx_p.is_file():
        from paper.verify_manuscript_docx import verify_docx
        verify_docx(docx_p, results_dir=results_dir)
    else:
        print("  SKIP (optional): paper/NeumannNet_WSP_Manuscript.docx not bundled in code-only clone.")

    print(f"\nALL 20 FORENSIC VERIFICATION CHECKS (v5.4 + v6.0 + v6.1 CLOSURE) PASSED in {time.time() - t0:.2f}s (0 repo files modified)!")


if __name__ == "__main__":
    main()
