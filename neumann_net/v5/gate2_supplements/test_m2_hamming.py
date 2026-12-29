# -*- coding: utf-8 -*-
"""Exhaustive M2 Integer-Hamming Gate Unit Test (all 257 distances k=0..256 across 5 precision modes)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from neumann_net.v5.core_v5 import (
    QuantSafeProgramSlotV5,
    V5_CE_KV,
    V5_D_ADDR,
    V5_D_REG,
    V5_MAR_START,
    V5_VALID_IDX,
    compile_v5_kv_or_graph,
)


def run_m2_unit_test(save_path: Path | None = None) -> dict:
    torch.manual_seed(20261229)
    slot = QuantSafeProgramSlotV5(d_reg=V5_D_REG, d_hid=160, n_hop_entries=16, d_addr=V5_D_ADDR)
    key0 = torch.randint(0, 2, (1, V5_D_ADDR), dtype=torch.float32) * 2.0 - 1.0
    val0 = torch.randint(0, 2, (1, V5_D_ADDR), dtype=torch.float32) * 2.0 - 1.0
    compile_v5_kv_or_graph(slot, key0, val0, is_graph=False, max_hamming=9, ce_idx=V5_CE_KV)

    q_batch = key0.repeat(V5_D_ADDR + 1, 1)
    for k in range(1, V5_D_ADDR + 1):
        q_batch[k, :k] = -q_batch[k, :k]
    r_in = torch.zeros(1, V5_D_ADDR + 1, V5_D_REG, dtype=torch.float32)
    r_in[0, :, V5_MAR_START : V5_MAR_START + V5_D_ADDR] = q_batch
    r_in[0, :, V5_CE_KV] = 1.0
    expected = torch.tensor([1.0 if k <= 9 else 0.0 for k in range(V5_D_ADDR + 1)])

    res = {"d_addr": V5_D_ADDR, "max_hamming": 9, "n_distances": V5_D_ADDR + 1, "modes": {}}
    for mode in ("fp32", "native_bf16", "w8_pc", "w8_pt", "w8a8"):
        r_out, _ = slot(r_in, compute_mode=mode)
        valids = r_out[0, :, V5_VALID_IDX].float()
        res["modes"][mode] = {
            "exact_binary_01": bool(((valids == 0.0) | (valids == 1.0)).all().item()),
            "exact_k_le_9_match": bool((valids == expected).all().item()),
            "hits_count": int((valids == 1.0).sum().item()),
            "out_dtype": str(r_out.dtype),
        }
        assert res["modes"][mode]["exact_binary_01"], f"M2 non-binary output in {mode}"
        assert res["modes"][mode]["exact_k_le_9_match"], f"M2 mismatch in {mode}"
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    out_p = ROOT / "results" / "colab_v5_qwen4b" / "m2_hamming_unit_test.json"
    out = run_m2_unit_test(out_p)
    print("M2 EXHAUSTIVE 257/257 UNIT TEST PASSED:", json.dumps(out["modes"], indent=2))
