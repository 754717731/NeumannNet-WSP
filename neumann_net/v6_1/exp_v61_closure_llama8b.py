# -*- coding: utf-8 -*-
"""NeumannNet v6.1 Forensic Audit Closure Suite — Part 1B (`Llama-3.1-8B-Instruct` Dedicated Runner).

Imports `run_backbone_closure` verbatim from `exp_v61_b01_m02_m06_m07_closure.py` (preserving exact
unchanged `script_sha256` of `exp_v61_b01_m02_m06_m07_closure.py` for the already-completed `Qwen3-4B`
Part-1 closure!) and executes the identical zero-contamination B01/M02/M06/M07 closure protocol on
frozen `unsloth/Meta-Llama-3.1-8B-Instruct` (`8.03B`).
"""
from __future__ import annotations

import faulthandler
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

faulthandler.enable()
faulthandler.dump_traceback_later(900, repeat=True)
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

from neumann_net.v5.run_v5_qwen4b_suite import _clean_exit, load_jsonl
from neumann_net.v6.run_v6_qwen4b_suite import (
    V5_MANIFEST_DIR,
    V6_MANIFEST_DIR,
    _verify_all_9_locked_manifests,
)
from neumann_net.v6_1 import exp_v61_b01_m02_m06_m07_closure as p1_mod

PROJECT_SLUG = "neumann_v61_audit_closure_part1_llama8b"


def main() -> None:
    if "--cpu-test" in sys.argv:
        m9 = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
        mq_2h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_2hop_full240.jsonl")
        mq_3h = load_jsonl(V6_MANIFEST_DIR / "mquake_v6_catB_3hop_disjoint.jsonl")
        u2, u3, meta = p1_mod.build_untouched_mquake_splits(mq_2h, mq_3h)
        assert len(m9) == 9 and len(u2) == 179 and len(u3) == 202
        print(f"[LLAMA8B CLOSURE CPU-TEST PASS] manifests=9, u2={len(u2)}, u3={len(u3)}, dep_sha={p1_mod._file_sha256(Path(p1_mod.__file__).resolve())[:16]}")
        return

    import torch

    t_all = time.time()
    out_dir = ROOT / "outputs" / PROJECT_SLUG
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_out = (
        (p1_mod.DRIVE_MYDRIVE / "Colab_Shared" / PROJECT_SLUG)
        if (os.path.ismount("/content/drive") and p1_mod.DRIVE_MYDRIVE.is_dir())
        else None
    )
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

    untouched_2h, untouched_3h, split_meta = p1_mod.build_untouched_mquake_splits(mq_2h, mq_3h)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    res_llama = p1_mod.run_backbone_closure(
        "llama8b", p1_mod.LLAMA_MODEL_ID, untouched_2h, untouched_3h, mq_2h,
        cf_train, cf_dev, cf_test, ch_test, ch_ext, ar_test, ar_ext,
        out_dir, drive_out, device,
    )

    master: Dict[str, Any] = {
        "schema": "neumann_v61_audit_closure_part1_llama8b_v1",
        "completed_at_utc": p1_mod._utc_now(),
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "script_sha256": p1_mod._file_sha256(Path(__file__).resolve()),
        "dependency_sha256": {
            "exp_v61_b01_m02_m06_m07_closure.py": p1_mod._file_sha256(Path(p1_mod.__file__).resolve()),
        },
        "manifest_sha256": manifest_shas,
        "untouched_split_meta": split_meta,
        "backbones": {"llama8b": res_llama},
        "trace_files_sha256": dict(res_llama["trace_files_sha256"]),
    }

    res_sha = p1_mod._mirror_json(out_dir, drive_out, "audit_closure_part1_llama8b.json", master)
    print(f"\n[LLAMA8B AUDIT CLOSURE COMPLETE in {master['total_elapsed_sec']}s | W0_UNCHANGED={res_llama['w0_sha256_unchanged']} | sha={res_sha[:16]}...]", flush=True)
    _clean_exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        _clean_exit(1)
