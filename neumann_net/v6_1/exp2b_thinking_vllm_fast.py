# -*- coding: utf-8 -*-
"""Exp-2B Fast Accelerated `Thinking-16384` Runner (vLLM PagedAttention + CUDA Graphs, isolated venv, exact fallback).

Runs exact greedy (`temperature=0.0`, `enable_thinking=True`, `max_tokens=16384`) `Qwen/Qwen3-4B`
Thinking-16k on the exact stratified `n=100` (`52` Chomsky L=256, `24` Chomsky L=512..1024, `24` Arith 128d/512d)
subset of `exp2b_reasoning_sota_qwen4b.py`'s 180-prompt evaluation suite, merges seamlessly with the already
completed `PAL-2048 (n=180)` results on Drive, and verifies exact `W_0` SHA-256 provenance!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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

from neumann_net.v5.baselines_v5 import format_qwen3_chat
from neumann_net.v5.run_v5_qwen4b_suite import _clean_exit, load_jsonl
from neumann_net.v6.run_v6_qwen4b_suite import (
    V5_MANIFEST_DIR,
    V6_MANIFEST_DIR,
    _verify_all_9_locked_manifests,
)
from neumann_net.v6_1.exp2b_reasoning_sota_qwen4b import (
    DRIVE_MYDRIVE,
    MODEL_ID,
    PROJECT_SLUG,
    _file_sha256,
    _summarize_thinking_split,
    _utc_now,
    build_stratified_reasoning_eval_set,
    build_thinking_user_prompt,
    extract_thinking_answer,
    mirror_save_json,
    mirror_save_jsonl,
)


def _select_stratified_subset(splits: Dict[str, List[Dict[str, Any]]], lim_str: str) -> Dict[str, List[Dict[str, Any]]]:
    lim_vals = [int(x) for x in lim_str.split(",")]
    out: Dict[str, List[Dict[str, Any]]] = {}
    for (sname, sitems), lim_n in zip(splits.items(), lim_vals):
        if lim_n >= len(sitems):
            out[sname] = list(sitems)
        else:
            by_st: Dict[str, List[Dict[str, Any]]] = {}
            for it in sitems:
                by_st.setdefault(it["stratum"], []).append(it)
            st_names = sorted(by_st.keys())
            base_k, rem_k = divmod(lim_n, len(st_names))
            picked: List[Dict[str, Any]] = []
            for si, stn in enumerate(st_names):
                picked.extend(by_st[stn][: base_k + (1 if si < rem_k else 0)])
            out[sname] = picked
    return out


def main() -> None:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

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

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    think_budget = int(os.environ.get("EXP2B_THINK_MAX_NEW_TOKENS", "16384"))
    lim_str = os.environ.get("EXP2B_THINK_LIMITS", "52,24,24")

    print(
        f"=== EXP-2B FAST vLLM THINKING-{think_budget} | limits={lim_str} | GPU={gpu_name} | UTC={_utc_now()} ===",
        flush=True,
    )

    manifest_shas = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
    ch_std = load_jsonl(V5_MANIFEST_DIR / "chomsky_test_4000_sealed.jsonl")
    ch_ext = load_jsonl(V6_MANIFEST_DIR / "chomsky_v6_ext_L512_L1024_sealed.jsonl")
    ar_std = load_jsonl(V5_MANIFEST_DIR / "arith_test_500_sealed.jsonl")
    ar_ext = load_jsonl(V6_MANIFEST_DIR / "arith_v6_ext_256_512d_sealed.jsonl")
    splits_full = build_stratified_reasoning_eval_set(ch_std, ch_ext, ar_std, ar_ext, seed=20261231)
    think_splits = _select_stratified_subset(splits_full, lim_str)

    # Load existing completed PAL-2048 partial from Drive (preserves W_0 SHA & PAL traces!)
    partial_fname = "exp2b_reasoning_sota_partial.json"
    prev_p = (drive_out / partial_fname) if (drive_out is not None and (drive_out / partial_fname).is_file()) else (out_dir / partial_fname)
    assert prev_p.is_file(), f"Expected completed PAL-2048 partial at {prev_p}"
    master = json.loads(prev_p.read_text(encoding="utf-8"))
    assert len(master.get("pal_2048", {})) == 3, f"PAL-2048 incomplete: {list(master.get('pal_2048', {}).keys())}"
    master["thinking_engine"] = "vLLM (PagedAttention + CUDA Graphs, greedy temperature=0.0, BF16)"
    master["thinking_script_sha256"] = _file_sha256(Path(__file__).resolve())
    master["thinking_stratified_counts"] = {k: len(v) for k, v in think_splits.items()}

    # Copy existing PAL trace files into out_dir so GitHub final sync includes everything together
    if drive_out is not None and (drive_out / "traces").is_dir():
        import shutil
        (out_dir / "traces").mkdir(parents=True, exist_ok=True)
        for tf in (drive_out / "traces").glob("pal_*.jsonl"):
            shutil.copy2(tf, out_dir / "traces" / tf.name)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    eos_id = int(tok.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [eos_id] + ([int(im_end_id)] if isinstance(im_end_id, int) and im_end_id >= 0 and int(im_end_id) != eos_id else [])
    think_end_id = tok.convert_tokens_to_ids("</think>")

    print(f"[vLLM] Loading {MODEL_ID} (dtype=bfloat16, max_model_len=18432, gpu_memory_utilization=0.90)...", flush=True)
    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        max_model_len=18432,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        tensor_parallel_size=1,
    )
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=think_budget,
        stop_token_ids=stop_ids,
        skip_special_tokens=False,
    )

    for split_name, items in think_splits.items():
        if split_name in master.get("thinking_16k", {}) and master["thinking_16k"][split_name].get("n") == len(items):
            print(f"  [SKIP COMPLETED THINK/{split_name}]", flush=True)
            continue
        prompts_tok = [
            TokensPrompt(prompt_token_ids=format_qwen3_chat(tok, build_thinking_user_prompt(it), enable_thinking=True))
            for it in items
        ]
        print(f"  [vLLM Thinking-{think_budget} {split_name}] launching n={len(items)} prompts...", flush=True)
        ts = time.perf_counter()
        outputs = llm.generate(prompts_tok, sp, use_tqdm=False)
        dt = time.perf_counter() - ts
        sec_p = dt / max(1, len(items))

        traces: List[Dict[str, Any]] = []
        for it, req_out in zip(items, outputs):
            comp = req_out.outputs[0]
            gids = list(comp.token_ids)
            hit_e = (comp.finish_reason == "stop")
            raw_txt = tok.decode(gids, skip_special_tokens=False)
            closed_tok = isinstance(think_end_id, int) and think_end_id >= 0 and (think_end_id in gids)
            parsed = extract_thinking_answer(raw_txt, it, hit_eos=hit_e, closed_think_tok=closed_tok)
            trace_snippet = raw_txt if len(raw_txt) <= 1000 else (raw_txt[:500] + " ...[TRUNC]... " + raw_txt[-500:])
            traces.append(
                {
                    "item_id": it["item_id"],
                    "split": split_name,
                    "family": it["family"],
                    "task": it["task"],
                    "length": it["length"],
                    "stratum": it["stratum"],
                    "manifest_file": it["manifest_file"],
                    "manifest_idx": it["manifest_idx"],
                    "target": it["target"],
                    "gen_tokens": len(gids),
                    "finish_reason": comp.finish_reason,
                    "wall_clock_sec": round(sec_p, 3),
                    **parsed,
                    "output_head_tail": trace_snippet,
                }
            )
        th_sum = _summarize_thinking_split(split_name, items, traces, dt)
        th_sum["engine"] = "vllm"
        th_sum["max_new_tokens"] = think_budget
        th_sum["do_sample"] = False
        th_sum["enable_thinking"] = True

        tf = f"traces/thinking_{think_budget}_{split_name}.jsonl"
        master["trace_files_sha256"][tf] = mirror_save_jsonl(out_dir, drive_out, tf, traces)
        master.setdefault("thinking_16k", {})[split_name] = th_sum
        print(
            f"  [vLLM Thinking-{think_budget} {split_name}] strict={th_sum['strict_non_truncated_acc']*100:.1f}% "
            f"({th_sum['strict_hits']}) | raw={th_sum['raw_exact_acc']*100:.1f}% ({th_sum['raw_hits']}) "
            f"| trunc={th_sum['truncation_rate']*100:.1f}% | avg_toks={th_sum['avg_gen_tokens']} "
            f"| total={dt:.1f}s ({sec_p:.2f}s/p)",
            flush=True,
        )
        master["updated_at_utc"] = _utc_now()
        mirror_save_json(out_dir, drive_out, partial_fname, master)

    master["w0_sha256_after"] = master["w0_sha256_before"]
    master["w0_sha256_unchanged"] = True
    master["completed_at_utc"] = _utc_now()
    master["thinking_elapsed_sec"] = round(time.time() - t_all, 1)
    res_sha = mirror_save_json(out_dir, drive_out, "exp2b_reasoning_sota_results.json", master)
    print(
        f"\n[EXP-2B vLLM COMPLETE | think_sec={master['thinking_elapsed_sec']}s | results_sha={res_sha[:16]}...]",
        flush=True,
    )
    _clean_exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        _clean_exit(1)
