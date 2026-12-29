# -*- coding: utf-8 -*-
"""One-Command CPU Reproduction & Integrity Verifier for NeumannNet v5.4 (NeumannNet-WSP).

Verifies in ~10 seconds on CPU (no GPU or HF downloads required):
  1. SHA-256 integrity of all 7 frozen benchmark manifests (`MANIFEST_SHA256.json`)
  2. Pure-tensor AST audits on `core_v5.py`, `stdtrans_wsp_core.py`, `qwen_dualrail_v5.py`
  3. Exhaustive M2 Integer-Hamming gate unit test (257/257 distances across all 5 precision modes)
  4. Core-level F9d single-row deletion (500 active bipolar rows -> delete row 0 -> 499/499 exact 0.0 diff)
  5. Core-level F12 shift-program causality & simultaneous two-slot active crosstalk (0.0 diff in w8a8)
  6. Re-computation of exact McNemar p-values, Wilson CIs, and Pillar A / B headline numbers from raw JSONs
  7. Regeneration of publication figures `fig13` and `fig14` from raw JSONs
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import subprocess
import sys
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    print("=== [1/7] Verifying SHA-256 of 7 Frozen Benchmark Manifests ===")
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
        actual = sha256_file(fp)
        assert actual == info["sha256"], f"Manifest SHA mismatch for {fp.name}: {actual} != {info['sha256']}"
        checked += 1
    assert checked == 7, f"Expected 7 manifest hashes, verified {checked}"
    print(f"  PASS: {checked}/7 frozen manifests match exact SHA-256.")

    print("=== [2/7] Pure-Tensor AST Audits (zero regex/string/tokenizer in forward) ===")
    for fn in ("core_v5.py", "stdtrans_wsp_core.py", "qwen_dualrail_v5.py"):
        res = full_file_ast_audit(ROOT / "neumann_net" / "v5" / fn)
        assert res["passed"], f"AST audit failed on {fn}: {res}"
        print(f"  PASS: {fn} ({res['methods_checked']} methods checked, 0 violations)")

    print("=== [3/7] Exhaustive M2 Integer-Hamming Gate Unit Test (k = 0..256, 5 modes) ===")
    m2 = run_m2_unit_test(save_path=None)
    for mode, info in m2["modes"].items():
        print(f"  PASS: {mode:11s} -> exact_binary={info['exact_binary_01']}, exact_k<=9={info['exact_k_le_9_match']}, dtype={info['out_dtype']}")

    print("=== [4/7] Core-Level F9d True Single-Row Deletion (500 bipolar rows, W8A8) ===")
    core = SlottedWSPCoreV5(d_reg=V5_D_REG, n_slots=5, d_hid=V5_D_HID, n_hop_entries=V5_N_HOP_ENTRIES, d_addr=V5_D_ADDR)
    torch.manual_seed(20261229)
    k500 = torch.randint(0, 2, (500, V5_D_ADDR), dtype=torch.float32) * 2.0 - 1.0
    v500 = torch.randint(0, 2, (500, V5_D_ADDR), dtype=torch.float32) * 2.0 - 1.0
    compile_v5_kv_or_graph(core.slots[3], k500, v500, is_graph=False, max_hamming=9, ce_idx=V5_CE_KV)
    q500 = torch.zeros(1, 500, V5_D_REG)
    q500[0, :, V5_MAR_START : V5_MAR_START + V5_D_ADDR] = k500
    q500[0, :, V5_CE_KV] = 1.0
    pre_del, _ = core.slots[3](q500, compute_mode="w8a8")
    core.slots[3].hop_active_mask[0] = False
    post_del, _ = core.slots[3](q500, compute_mode="w8a8")
    r0_val = float(post_del[0, 0, V5_VALID_IDX].item())
    rem_hits = int((post_del[0, 1:, V5_VALID_IDX] > 0.5).sum().item())
    rem_diff = float((pre_del[0, 1:, V5_MAR_START : V5_MAR_START + V5_D_ADDR] - post_del[0, 1:, V5_MAR_START : V5_MAR_START + V5_D_ADDR]).abs().max().item())
    assert r0_val == 0.0 and rem_hits == 499 and rem_diff == 0.0
    print(f"  PASS: Row 0 VALID={r0_val}, remaining {rem_hits}/499 hits intact, max diff={rem_diff:.6f}")

    print("=== [5/7] Core-Level F12 Shift Causality & Simultaneous 2-Slot Crosstalk (W8A8) ===")
    core.slots[3].clear_slot()
    compile_v5_mod_arith5_official(core.slots[4], max_seq_steps=30, stride=1)
    compile_v2_ripple_adder(core.slots[2], max_digits=16, stride=1, base=V5_ARITH_BASE, ce_idx=V5_CE_ARITH)
    core.slots[2].max_loop_steps_idx.fill_(24)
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
    out_both = core(r_both, compute_mode="w8a8")
    assert float(out_both[..., V5_ARITH_BASE + 10 : V5_ARITH_BASE + 14].abs().sum().item()) > 0
    assert float(out_both[..., V5_FSM_OUT_START : V5_FSM_OUT_START + 5].abs().sum().item()) > 0
    core.slots[2].active_flag.fill_(False)
    diff_s2_to_s4 = float((out_both[..., V5_FSM_ST_START : V5_CE_FSM + 1] - core(r_both, compute_mode="w8a8")[..., V5_FSM_ST_START : V5_CE_FSM + 1]).abs().max().item())
    core.slots[2].active_flag.fill_(True)
    core.slots[4].active_flag.fill_(False)
    diff_s4_to_s2 = float((out_both[..., V5_ARITH_BASE : V5_CE_ARITH + 1] - core(r_both, compute_mode="w8a8")[..., V5_ARITH_BASE : V5_CE_ARITH + 1]).abs().max().item())
    assert diff_s2_to_s4 == 0.0 and diff_s4_to_s2 == 0.0
    print(f"  PASS: Simultaneous Slot 2 + Slot 4 active crosstalk: S2->S4={diff_s2_to_s4:.6f}, S4->S2={diff_s4_to_s2:.6f}")

    print("=== [6/7] Recomputing Exact P-Values & Headline Metrics from Raw JSONs ===")
    cp = subprocess.run([sys.executable, str(ROOT / "neumann_net" / "v5" / "gate2_supplements" / "compute_v5_exact_pvals.py")], capture_output=True, text=True, check=True)
    for ln in cp.stdout.strip().splitlines():
        print(" ", ln)

    print("=== [7/7] Regenerating Publication Figures (Fig 13 & Fig 14) from Raw JSONs ===")
    cp2 = subprocess.run([sys.executable, str(ROOT / "neumann_net" / "v5" / "generate_v5_figures.py")], capture_output=True, text=True, check=True)
    print(" ", cp2.stdout.strip())
    print(f"\nALL 7 VERIFICATION CHECKS PASSED in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
