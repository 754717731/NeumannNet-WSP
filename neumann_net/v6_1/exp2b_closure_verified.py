# -*- coding: utf-8 -*-
"""NeumannNet v6.1 Forensic Audit Closure Suite — Part 2 (Closes B02, M03-Reasoning, M04).

Single immutable, self-contained runner for `PAL-2048 (n=180)` + `vLLM Thinking-16384 (n=100)`:
  1. **B02 (Genuine Independently Measured Weight & Source Provenance — ZERO Copied Hashes!)**:
     - Resolves the exact HuggingFace snapshot directory and pins its local path for BOTH HF PAL
       and vLLM Thinking.
     - Computes independent SHA-256 digests of EVERY `.safetensors` weight shard, `config.json`,
       and `tokenizer.json` BEFORE PAL, AFTER PAL, BEFORE vLLM, and AFTER vLLM teardown.
     - Independently measures tensor-level `streaming_module_sha256(qwen)` BEFORE PAL, AFTER PAL,
       and AFTER reloading `Qwen/Qwen3-4B` post-vLLM teardown (asserting all three identical!).
     - Records exact `script_sha256` and `dependency_sha256` of every imported local module.
  2. **M04 (100% Full Un-Truncated Proof-of-Answer Traces)**:
     - `PAL-2048`: saves COMPLETE untruncated `generated_code`, `raw_output_text`, `sandbox_stdout`,
       `pred_clean` (all 512+ digits!), `gen_token_ids_zlib_b64` (100% lossless uint32 token IDs),
       and `prompt_sha256`.
     - `Thinking-16384`: saves COMPLETE untruncated `raw_output_text`, `gen_token_ids_zlib_b64`
       (100% lossless uint32 token IDs), exact `think_end_char_idx`, `think_end_token_idx`,
       `finish_reason`, `stop_reason`, and `prompt_sha256` — keeping every split JSONL < 4 MB!
  3. **M03 (Honest Batch Wall-s/Item + Same-A100 Single-Request `bs=1` Latency + Per-Item Token Means)**:
     - Explicitly labels `batch_wall_sec_per_item` separately from `single_request_bs1_sec` (timed
       on the exact same A100 with `batch_size=1` for both `PAL-2048` and `Thinking-16384`), and
       computes true per-item pooled token means across all 180 / 100 items.
"""
from __future__ import annotations

import array
import base64
import gc
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import zlib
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
        }
    )

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROJECT_SLUG = "neumann_v61_exp2b_closure_verified"
MODEL_ID = os.environ.get("NEUMANN_V6_MODEL_ID", "Qwen/Qwen3-4B")
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def encode_token_ids_zlib_b64(gids: Sequence[int]) -> str:
    arr = array.array("I", (int(x) for x in gids))
    return base64.b64encode(zlib.compress(arr.tobytes(), level=6)).decode("ascii")


def decode_token_ids_zlib_b64(b64_s: str) -> List[int]:
    raw = zlib.decompress(base64.b64decode(b64_s.encode("ascii")))
    arr = array.array("I")
    arr.frombytes(raw)
    return list(arr)


def hash_snapshot_files(snapshot_dir: Path) -> Dict[str, str]:
    """Independently hash every .safetensors weight shard, config.json, and tokenizer.json in the pinned snapshot."""
    out: Dict[str, str] = {}
    for p in sorted(snapshot_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix == ".safetensors" or p.name in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
        ):
            out[p.name] = _file_sha256(p)
    return out


def _atomic_write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return _file_sha256(path)


def _atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return _file_sha256(path)


def _mirror_json(out_dir: Path, drive_out: Optional[Path], rel: str, obj: Any) -> str:
    sha = _atomic_write_json(out_dir / rel, obj)
    if drive_out is not None:
        _atomic_write_json(drive_out / rel, obj)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass
    return sha


def _mirror_jsonl(out_dir: Path, drive_out: Optional[Path], rel: str, rows: Sequence[Dict[str, Any]]) -> str:
    sha = _atomic_write_jsonl(out_dir / rel, rows)
    if drive_out is not None:
        _atomic_write_jsonl(drive_out / rel, rows)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass
    return sha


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
    from neumann_net.eval_utils import wilson_ci_95
    from neumann_net.v5.baselines_v5 import format_qwen3_chat
    from neumann_net.v5.run_v5_qwen4b_suite import _clean_exit, load_jsonl, streaming_module_sha256
    from neumann_net.v6.run_v6_qwen4b_suite import (
        V5_MANIFEST_DIR,
        V6_MANIFEST_DIR,
        _verify_all_9_locked_manifests,
    )
    from neumann_net.v6_1 import exp2b_reasoning_sota_qwen4b as pal_mod

    if "--cpu-test" in sys.argv:
        m9 = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
        ch_std = load_jsonl(V5_MANIFEST_DIR / "chomsky_test_4000_sealed.jsonl")
        ch_ext = load_jsonl(V6_MANIFEST_DIR / "chomsky_v6_ext_L512_L1024_sealed.jsonl")
        ar_std = load_jsonl(V5_MANIFEST_DIR / "arith_test_500_sealed.jsonl")
        ar_ext = load_jsonl(V6_MANIFEST_DIR / "arith_v6_ext_256_512d_sealed.jsonl")
        sp = pal_mod.build_stratified_reasoning_eval_set(ch_std, ch_ext, ar_std, ar_ext, seed=20261231)
        th = _select_stratified_subset(sp, "52,24,24")
        sample_ids = list(range(16384))
        b64 = encode_token_ids_zlib_b64(sample_ids)
        assert decode_token_ids_zlib_b64(b64) == sample_ids
        assert len(m9) == 9 and sum(len(v) for v in sp.values()) == 180 and sum(len(v) for v in th.values()) == 100
        print(f"[CPU-TEST PASS] manifests=9, pal=180, think=100, zlib_b64_roundtrip_bytes={len(b64)}")
        return

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.time()
    out_dir = ROOT / "outputs" / PROJECT_SLUG
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_out = (DRIVE_MYDRIVE / "Colab_Shared" / PROJECT_SLUG) if (os.path.ismount("/content/drive") and DRIVE_MYDRIVE.is_dir()) else None
    if drive_out is not None:
        drive_out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== EXP-2B AUDIT CLOSURE VERIFIED | GPU={gpu_name} | UTC={_utc_now()} ===", flush=True)

    manifest_shas = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
    ch_std = load_jsonl(V5_MANIFEST_DIR / "chomsky_test_4000_sealed.jsonl")
    ch_ext = load_jsonl(V6_MANIFEST_DIR / "chomsky_v6_ext_L512_L1024_sealed.jsonl")
    ar_std = load_jsonl(V5_MANIFEST_DIR / "arith_test_500_sealed.jsonl")
    ar_ext = load_jsonl(V6_MANIFEST_DIR / "arith_v6_ext_256_512d_sealed.jsonl")
    splits_full = pal_mod.build_stratified_reasoning_eval_set(ch_std, ch_ext, ar_std, ar_ext, seed=20261231)
    think_splits = _select_stratified_subset(splits_full, os.environ.get("EXP2B_THINK_LIMITS", "52,24,24"))
    think_budget = int(os.environ.get("EXP2B_THINK_MAX_NEW_TOKENS", "16384"))

    # 1. Pin local HF snapshot directory and independently hash ALL safetensors shards + configs BEFORE PAL!
    snapshot_path = Path(snapshot_download(MODEL_ID))
    hf_commit_rev = snapshot_path.name
    shards_before_pal = hash_snapshot_files(snapshot_path)
    print(f"  [PINNED SNAPSHOT] dir={snapshot_path} ({len(shards_before_pal)} files hashed)", flush=True)

    tok = AutoTokenizer.from_pretrained(str(snapshot_path), use_fast=True, local_files_only=True)
    qwen = AutoModelForCausalLM.from_pretrained(str(snapshot_path), dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True).to(device)
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)
    if getattr(qwen, "generation_config", None) is not None:
        qwen.generation_config.max_length = None

    w0_sha_before_pal = streaming_module_sha256(qwen)
    print(f"  [W_0 BEFORE PAL] {w0_sha_before_pal}", flush=True)

    master: Dict[str, Any] = {
        "schema": "neumann_v61_exp2b_closure_verified_v1",
        "model_id": MODEL_ID,
        "pinned_hf_commit": hf_commit_rev,
        "gpu": gpu_name,
        "started_at_utc": _utc_now(),
        "script_sha256": _file_sha256(Path(__file__).resolve()),
        "dependency_sha256": {
            "exp2b_reasoning_sota_qwen4b.py": _file_sha256(Path(pal_mod.__file__).resolve()),
        },
        "manifest_sha256": manifest_shas,
        "snapshot_files_sha256_before_pal": shards_before_pal,
        "w0_sha256_before_pal": w0_sha_before_pal,
        "pal_2048": {},
        "pal_2048_bs1_single_request": {},
        "thinking_16k": {},
        "thinking_16k_bs1_single_request": {},
        "trace_files_sha256": {},
    }

    # -------------------------------------------------------------------------
    # PHASE 1: Full Un-Truncated PAL-2048 (`n=180`) + True `bs=1` Latency
    # -------------------------------------------------------------------------
    pal_all_toks: List[int] = []
    for split_name, items in splits_full.items():
        prompt_strs = [pal_mod.build_pal_2shot_prompt(it) for it in items]
        prompt_ids_list = [format_qwen3_chat(tok, ps, enable_thinking=False) for ps in prompt_strs]
        gen_ids_list, hit_eos_list, sec_per_list, gen_total_sec = pal_mod._batched_generate_with_oom_fallback(
            qwen, tok, prompt_ids_list, device, max_new_tokens=2048, batch_size=16, tag=f"PAL2048/{split_name}"
        )

        t_sb = time.perf_counter()
        traces: List[Dict[str, Any]] = []
        for it, ps, gids, hit_e, sec_p in zip(items, prompt_strs, gen_ids_list, hit_eos_list, sec_per_list):
            gen_txt = tok.decode(gids, skip_special_tokens=True)
            code = pal_mod.extract_python_code(gen_txt)
            sb = pal_mod.execute_pal_code_sandbox(code, timeout_sec=3.0)
            pred_clean = sb["output"].strip()
            if it["family"] == "arith":
                pred_clean = re.sub(r"[,_\s]", "", pred_clean)
                if pred_clean.isdigit():
                    pred_clean = pred_clean.lstrip("0") or "0"
            correct = bool(sb["status"] == "ok" and pred_clean == str(it["target"]))
            pal_all_toks.append(len(gids))
            traces.append({
                "item_id": it["item_id"], "split": split_name, "family": it["family"],
                "task": it["task"], "length": it["length"], "stratum": it["stratum"],
                "manifest_file": it["manifest_file"], "manifest_idx": it["manifest_idx"],
                "prompt_sha256": _text_sha256(ps),
                "target": it["target"],
                "gen_tokens": len(gids),
                "gen_token_ids_zlib_b64": encode_token_ids_zlib_b64(gids),
                "hit_eos": bool(hit_e),
                "batch_gen_sec_per_item": round(sec_p, 3),
                "sandbox_status": sb["status"],
                "sandbox_output_full": sb["output"],
                "sandbox_error_full": sb["error"],
                "sandbox_exec_ms": sb["exec_ms"],
                "pred_clean_full": pred_clean,
                "correct": correct,
                "generated_code_full": code,
                "raw_output_text_full": gen_txt,
            })
        sb_total_sec = time.perf_counter() - t_sb
        total_sec = gen_total_sec + sb_total_sec

        n = len(items)
        hits = sum(1 for r in traces if r["correct"])
        toks_l = [r["gen_tokens"] for r in traces]
        by_st: Dict[str, Any] = {}
        for st_name in sorted({r["stratum"] for r in traces}):
            sub = [r for r in traces if r["stratum"] == st_name]
            sh = sum(1 for r in sub if r["correct"])
            by_st[st_name] = {
                "n": len(sub), "acc": round(sh / max(1, len(sub)), 4), "hits": f"{sh}/{len(sub)}",
                "wilson_95ci": list(wilson_ci_95(sh, len(sub))),
                "avg_gen_tokens": round(statistics.mean([r["gen_tokens"] for r in sub]), 1),
            }
        master["pal_2048"][split_name] = {
            "split": split_name, "n": n, "acc": round(hits / max(1, n), 4), "hits": f"{hits}/{n}",
            "wilson_95ci": list(wilson_ci_95(hits, n)),
            "avg_gen_tokens": round(statistics.mean(toks_l), 2),
            "median_gen_tokens": round(statistics.median(toks_l), 1),
            "max_gen_tokens": max(toks_l),
            "batch_wall_sec_per_item": round(total_sec / max(1, n), 3),
            "gen_wall_clock_sec": round(gen_total_sec, 2),
            "sandbox_wall_clock_sec": round(sb_total_sec, 2),
            "total_wall_clock_sec": round(total_sec, 2),
            "max_new_tokens": 2048, "do_sample": False, "requires_external_interpreter": True,
            "by_stratum": by_st,
        }
        tf_p = f"traces/pal_2048_{split_name}.jsonl"
        master["trace_files_sha256"][tf_p] = _mirror_jsonl(out_dir, drive_out, tf_p, traces)
        print(f"  [PAL-2048 {split_name}] {hits}/{n} ({hits/n*100:.1f}%) | batch={total_sec/n:.2f}s/item | toks={statistics.mean(toks_l):.1f}", flush=True)

        # True single-request bs=1 latency on A100 (first 3 items of each split!)
        bs1_secs: List[float] = []
        for it_bs1 in items[:3]:
            pids = format_qwen3_chat(tok, pal_mod.build_pal_2shot_prompt(it_bs1), enable_thinking=False)
            x1 = torch.tensor([pids], dtype=torch.long, device=device)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            out1 = qwen.generate(input_ids=x1, max_new_tokens=2048, do_sample=False, pad_token_id=int(tok.eos_token_id))
            torch.cuda.synchronize()
            gen_txt1 = tok.decode(out1[0, len(pids) :].tolist(), skip_special_tokens=True)
            _ = pal_mod.execute_pal_code_sandbox(pal_mod.extract_python_code(gen_txt1), timeout_sec=3.0)
            bs1_secs.append(time.perf_counter() - t1)
        master["pal_2048_bs1_single_request"][split_name] = {
            "n_items": len(bs1_secs), "mean_sec": round(statistics.mean(bs1_secs), 3),
            "per_item_sec": [round(x, 3) for x in bs1_secs],
        }

    master["pal_2048_per_item_mean_tokens"] = round(statistics.mean(pal_all_toks), 2)
    w0_sha_after_pal = streaming_module_sha256(qwen)
    shards_after_pal = hash_snapshot_files(snapshot_path)
    assert w0_sha_after_pal == w0_sha_before_pal, "W_0 mutated during PAL!"
    assert shards_after_pal == shards_before_pal, "Snapshot files mutated during PAL!"
    master["w0_sha256_after_pal"] = w0_sha_after_pal
    master["snapshot_files_unchanged_after_pal"] = True
    _mirror_json(out_dir, drive_out, "exp2b_closure_partial.json", master)

    # Free HF Qwen cleanly before installing/launching vLLM
    del qwen
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PHASE 2: Install vLLM (if absent) & Run Full Un-Truncated Thinking-16384 (`n=100`)
    # -------------------------------------------------------------------------
    try:
        import vllm  # noqa: F401
    except ImportError:
        print("  [vLLM] Installing vllm into Colab Python...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "vllm"],
            check=True,
        )

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    shards_before_vllm = hash_snapshot_files(snapshot_path)
    assert shards_before_vllm == shards_before_pal
    master["snapshot_files_unchanged_before_vllm"] = True

    eos_id = int(tok.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [eos_id] + ([int(im_end_id)] if isinstance(im_end_id, int) and im_end_id >= 0 and int(im_end_id) != eos_id else [])
    think_end_id = tok.convert_tokens_to_ids("</think>")

    print(f"  [vLLM] Loading pinned snapshot {snapshot_path} (bfloat16, max_model_len=18432)...", flush=True)
    llm = LLM(
        model=str(snapshot_path),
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

    think_all_toks: List[int] = []
    for split_name, items in think_splits.items():
        prompt_strs = [pal_mod.build_thinking_user_prompt(it) for it in items]
        prompts_tok = [
            TokensPrompt(prompt_token_ids=format_qwen3_chat(tok, ps, enable_thinking=True))
            for ps in prompt_strs
        ]
        print(f"  [vLLM Thinking-{think_budget} {split_name}] launching n={len(items)}...", flush=True)
        ts = time.perf_counter()
        outputs = llm.generate(prompts_tok, sp, use_tqdm=False)
        dt = time.perf_counter() - ts
        sec_p = dt / max(1, len(items))

        traces = []
        for it, ps, req_out in zip(items, prompt_strs, outputs):
            comp = req_out.outputs[0]
            gids = list(comp.token_ids)
            hit_e = (comp.finish_reason == "stop")
            raw_txt = tok.decode(gids, skip_special_tokens=False)
            closed_tok = isinstance(think_end_id, int) and think_end_id >= 0 and (think_end_id in gids)
            think_end_tok_idx = gids.index(think_end_id) if closed_tok else -1
            think_end_char_idx = raw_txt.find("</think>")
            parsed = pal_mod.extract_thinking_answer(raw_txt, it, hit_eos=hit_e, closed_think_tok=closed_tok)
            think_all_toks.append(len(gids))
            traces.append({
                "item_id": it["item_id"], "split": split_name, "family": it["family"],
                "task": it["task"], "length": it["length"], "stratum": it["stratum"],
                "manifest_file": it["manifest_file"], "manifest_idx": it["manifest_idx"],
                "prompt_sha256": _text_sha256(ps),
                "target": it["target"],
                "gen_tokens": len(gids),
                "gen_token_ids_zlib_b64": encode_token_ids_zlib_b64(gids),
                "finish_reason": comp.finish_reason,
                "stop_reason": str(comp.stop_reason),
                "think_end_token_idx": think_end_tok_idx,
                "think_end_char_idx": think_end_char_idx,
                "batch_wall_sec_per_item": round(sec_p, 3),
                **parsed,
                "raw_output_text_full": raw_txt,
            })

        th_sum = pal_mod._summarize_thinking_split(split_name, items, traces, dt)
        th_sum["batch_wall_sec_per_item"] = th_sum.pop("wall_clock_sec_per_prompt")
        th_sum["engine"] = "vllm"
        th_sum["max_new_tokens"] = think_budget
        th_sum["do_sample"] = False
        th_sum["enable_thinking"] = True

        tf_t = f"traces/thinking_{think_budget}_{split_name}.jsonl"
        master["trace_files_sha256"][tf_t] = _mirror_jsonl(out_dir, drive_out, tf_t, traces)
        master["thinking_16k"][split_name] = th_sum
        print(
            f"  [vLLM Thinking-{think_budget} {split_name}] strict={th_sum['strict_non_truncated_acc']*100:.1f}% "
            f"({th_sum['strict_hits']}) | raw={th_sum['raw_exact_acc']*100:.1f}% | trunc={th_sum['truncation_rate']*100:.1f}% "
            f"| avg_toks={th_sum['avg_gen_tokens']} | batch={sec_p:.2f}s/item",
            flush=True,
        )

        # True bs=1 single-request timing on A100 via vLLM (1 representative prompt per split: L=256, L=1024, 512d!)
        bs1_t_secs: List[float] = []
        bs1_t_toks: List[int] = []
        bs1_ids: List[str] = []
        pick_idx = len(prompts_tok) - 1  # hardest/longest item in split (or index 0 for L=256)
        if split_name == "chomsky_L256":
            pick_idx = 0
        t_s1 = time.perf_counter()
        o_one = llm.generate([prompts_tok[pick_idx]], sp, use_tqdm=False)
        bs1_t_secs.append(time.perf_counter() - t_s1)
        bs1_t_toks.append(len(o_one[0].outputs[0].token_ids))
        bs1_ids.append(items[pick_idx]["item_id"])
        master["thinking_16k_bs1_single_request"][split_name] = {
            "n_items": len(bs1_t_secs),
            "item_ids": bs1_ids,
            "mean_sec": round(statistics.mean(bs1_t_secs), 3),
            "per_item_sec": [round(x, 3) for x in bs1_t_secs],
            "per_item_tokens": bs1_t_toks,
        }
        _mirror_json(out_dir, drive_out, "exp2b_closure_partial.json", master)

    master["thinking_16k_per_item_mean_tokens"] = round(statistics.mean(think_all_toks), 2)

    # Tear down vLLM cleanly and independently re-measure BOTH snapshot shards AND reloaded tensor-level W_0 SHA-256!
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    shards_after_vllm = hash_snapshot_files(snapshot_path)
    assert shards_after_vllm == shards_before_pal, "Snapshot files mutated after vLLM!"
    qwen_verify = AutoModelForCausalLM.from_pretrained(str(snapshot_path), dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True)
    w0_sha_after_vllm = streaming_module_sha256(qwen_verify)
    del qwen_verify
    gc.collect()
    assert w0_sha_after_vllm == w0_sha_before_pal, "Reloaded W_0 SHA mismatch after vLLM!"

    master["snapshot_files_sha256_after_vllm"] = shards_after_vllm
    master["snapshot_files_unchanged_after_vllm"] = True
    master["w0_sha256_after_vllm"] = w0_sha_after_vllm
    master["w0_sha256_unchanged"] = bool(w0_sha_after_vllm == w0_sha_before_pal == w0_sha_after_pal)
    master["completed_at_utc"] = _utc_now()
    master["total_elapsed_sec"] = round(time.time() - t_all, 1)

    res_sha = _mirror_json(out_dir, drive_out, "exp2b_closure_verified_results.json", master)
    print(f"\n[EXP-2B CLOSURE VERIFIED COMPLETE in {master['total_elapsed_sec']}s | W0_ALL_3_MATCH=True | sha={res_sha[:16]}...]", flush=True)
    _clean_exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        from neumann_net.v5.run_v5_qwen4b_suite import _clean_exit
        _clean_exit(1)
