# -*- coding: utf-8 -*-
"""Exp-2B (v6.1): Fair Batched Reasoning SOTA Baselines (`Thinking-16k` & `PAL-2048`) on Frozen `Qwen/Qwen3-4B`.

Evaluates TWO strong, fair, non-strawman Reasoning SOTA baselines on the EXACT same frozen
`Qwen/Qwen3-4B` checkpoint (`W_0` SHA-256 locked) and EXACT same 180 stratified sealed prompts:
  - `chomsky_L256` (`n=100`): 25 each of `PARITY (L=256)`, `EVEN_PAIRS (L=256)`,
    `CYCLE_NAV_5 (L=256)`, `MOD_ARITH_5 (L=255)` from `chomsky_test_4000_sealed.jsonl`.
  - `chomsky_L512_L1024` (`n=40`): 5 each across all 4 tasks x 2 lengths (`L=512/511`, `L=1024/1023`)
    from `chomsky_v6_ext_L512_L1024_sealed.jsonl`.
  - `arith_128d_512d` (`n=40`): 20 of `128d` from `arith_test_500_sealed.jsonl` + 20 of `512d`
    from `arith_v6_ext_256_512d_sealed.jsonl`.

Baselines:
  1. `Qwen3-4B Thinking-16k`:
     - Left-padded batched `qwen.generate` (target `batch_size=20`, dynamically VRAM-guarded with
       OOM fallback so A100-80GB runs `bs=20`, A100-40GB runs `bs=10`, L4-24GB runs `bs=4`),
       `max_new_tokens=16384`, `enable_thinking=True`, `do_sample=False`, `use_cache=True`.
     - Reports: raw exact match, **strict non-truncated accuracy** (only prompts that closed
       `</think>` AND hit EOS!), truncation rate (`not is_complete`, plus budget-hit & unclosed-think
       breakdown), avg/median/max generated tokens, wall-clock seconds/prompt, Wilson 95% CIs,
       and full per-case JSONL trace.
  2. `PAL` (Gao et al., ICML 2023 — Fair `2,048`-Token Budget on the EXACT same 180 prompts):
     - Clean 2-shot Python code-generation prompt per task family (tiny toy examples, ZERO leakage!),
       `max_new_tokens=2048` (generous non-crippled budget accommodating `L=1024` & `512d`!),
       `enable_thinking=False`, `do_sample=False`, batched generation.
     - Safe isolated subprocess Python sandbox (3s timeout, restricted builtins + AST-safe arithmetic
       `eval` for `MOD_ARITH_5`).
     - Reports: exact accuracy, syntax/runtime/timeout error rates, avg generated tokens, latency/prompt,
       external-interpreter dependency (`requires_external_interpreter=True`), Wilson 95% CIs,
       and full per-case JSONL trace.

Protocol & Invariants:
  - Fail-closed `_verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)` BEFORE any data load.
  - Exact `W_0` SHA-256 (`streaming_module_sha256`) verified before & after.
  - Atomic `.tmp + fsync + os.replace` dual-mirroring to BOTH `outputs/<PROJECT_SLUG>/` AND
    `/content/drive/MyDrive/Colab_Shared/<PROJECT_SLUG>/`, with incremental per-split checkpointing.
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
import torch.nn as nn

from neumann_net.eval_utils import wilson_ci_95
from neumann_net.v5.baselines_v5 import _chomsky_user_prompt, format_qwen3_chat
from neumann_net.v5.run_v5_qwen4b_suite import _clean_exit, load_jsonl, streaming_module_sha256
from neumann_net.v6.run_v6_qwen4b_suite import (
    V5_MANIFEST_DIR,
    V6_MANIFEST_DIR,
    _verify_all_9_locked_manifests,
)

PROJECT_SLUG = "neumann_v61_exp2b_reasoning_sota"
MODEL_ID = os.environ.get("NEUMANN_V6_MODEL_ID", "Qwen/Qwen3-4B")
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")


# ---------------------------------------------------------------------------
# 1. Atomic Dual-Mirror I/O
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def mirror_save_json(out_dir: Path, drive_out: Optional[Path], rel_name: str, obj: Any) -> str:
    p = out_dir / rel_name
    atomic_write_json(p, obj)
    if drive_out is not None:
        atomic_write_json(drive_out / rel_name, obj)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass
    return _file_sha256(p)


def mirror_save_jsonl(out_dir: Path, drive_out: Optional[Path], rel_name: str, rows: Sequence[Dict[str, Any]]) -> str:
    p = out_dir / rel_name
    atomic_write_jsonl(p, rows)
    if drive_out is not None:
        atomic_write_jsonl(drive_out / rel_name, rows)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass
    return _file_sha256(p)


def _ensure_deps() -> None:
    missing = []
    for mod, pkg in (("transformers", "transformers>=4.51"), ("tokenizers", "tokenizers"), ("accelerate", "accelerate")):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir"] + missing)


# ---------------------------------------------------------------------------
# 2. Deterministic Stratified Prompt Builder (Shared Identically by Thinking-16k & PAL)
# ---------------------------------------------------------------------------


def build_stratified_reasoning_eval_set(
    ch_std: Sequence[Dict[str, Any]],
    ch_ext: Sequence[Dict[str, Any]],
    ar_std: Sequence[Dict[str, Any]],
    ar_ext: Sequence[Dict[str, Any]],
    seed: int = 20261231,
) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministically build the exact stratified evaluation splits:
      - `chomsky_L256`: 100 items (25 per task at L=256/255)
      - `chomsky_L512_L1024`: 40 items (5 per task x length across L=512/511 and L=1024/1023)
      - `arith_128d_512d`: 40 items (20 at 128d + 20 at 512d)
    """
    rng = random.Random(seed)
    tasks_order = ("PARITY", "EVEN_PAIRS", "CYCLE_NAV_5", "MOD_ARITH_5")

    ch_256: List[Dict[str, Any]] = []
    for task in tasks_order:
        target_l = 255 if task == "MOD_ARITH_5" else 256
        pool = [(idx, r) for idx, r in enumerate(ch_std) if r["task"] == task and int(r["length"]) == target_l]
        assert len(pool) >= 25, f"Insufficient rows for {task} L={target_l}: {len(pool)}"
        chosen = sorted(rng.sample(pool, 25), key=lambda x: x[0])
        for k, (m_idx, r) in enumerate(chosen):
            ch_256.append(
                {
                    "item_id": f"ch256_{task}_{k:02d}",
                    "split": "chomsky_L256",
                    "family": "chomsky",
                    "task": task,
                    "length": int(r["length"]),
                    "stratum": f"{task}_L{int(r['length'])}",
                    "manifest_file": "chomsky_test_4000_sealed.jsonl",
                    "manifest_idx": m_idx,
                    "input_str": r["input_str"],
                    "target": str(r["target"]),
                }
            )

    ch_ext_sel: List[Dict[str, Any]] = []
    for task in tasks_order:
        lens = (511, 1023) if task == "MOD_ARITH_5" else (512, 1024)
        for L in lens:
            pool = [(idx, r) for idx, r in enumerate(ch_ext) if r["task"] == task and int(r["length"]) == L]
            assert len(pool) >= 5, f"Insufficient ext rows for {task} L={L}: {len(pool)}"
            chosen = sorted(rng.sample(pool, 5), key=lambda x: x[0])
            for k, (m_idx, r) in enumerate(chosen):
                ch_ext_sel.append(
                    {
                        "item_id": f"chext_{task}_L{L}_{k:02d}",
                        "split": "chomsky_L512_L1024",
                        "family": "chomsky",
                        "task": task,
                        "length": L,
                        "stratum": f"{task}_L{L}",
                        "manifest_file": "chomsky_v6_ext_L512_L1024_sealed.jsonl",
                        "manifest_idx": m_idx,
                        "input_str": r["input_str"],
                        "target": str(r["target"]),
                    }
                )

    ar_sel: List[Dict[str, Any]] = []
    for digits, src_rows, fname in (
        (128, ar_std, "arith_test_500_sealed.jsonl"),
        (512, ar_ext, "arith_v6_ext_256_512d_sealed.jsonl"),
    ):
        pool = [(idx, r) for idx, r in enumerate(src_rows) if int(r["digits"]) == digits]
        assert len(pool) >= 20, f"Insufficient arith rows for {digits}d: {len(pool)}"
        chosen = sorted(rng.sample(pool, 20), key=lambda x: x[0])
        for k, (m_idx, r) in enumerate(chosen):
            ar_sel.append(
                {
                    "item_id": f"ar{digits}d_{k:02d}",
                    "split": "arith_128d_512d",
                    "family": "arith",
                    "task": f"ARITH_{digits}D",
                    "length": digits,
                    "stratum": f"ARITH_{digits}D",
                    "manifest_file": fname,
                    "manifest_idx": m_idx,
                    "A": str(r["A"]),
                    "B": str(r["B"]),
                    "target": str(r["target"]),
                }
            )

    return {
        "chomsky_L256": ch_256,
        "chomsky_L512_L1024": ch_ext_sel,
        "arith_128d_512d": ar_sel,
    }


# ---------------------------------------------------------------------------
# 3. Thinking-16k Prompting & Strict Non-Truncated Answer Extractor
# ---------------------------------------------------------------------------


def build_thinking_user_prompt(item: Dict[str, Any]) -> str:
    if item["family"] == "chomsky":
        return _chomsky_user_prompt(item["task"], item["input_str"], three_shot=False)
    return (
        f"Compute the exact decimal integer sum of {item['A']} + {item['B']}.\n"
        f"After thinking, reply with ONLY the final decimal integer (no commas, no explanation)."
    )


def extract_thinking_answer(
    raw_text: str,
    item: Dict[str, Any],
    hit_eos: bool,
    closed_think_tok: bool = False,
) -> Dict[str, Any]:
    """Parse `Thinking-16k` output into strict non-truncated & raw predictions.

    A response is `is_complete = True` ONLY if it BOTH closed `</think>` AND hit EOS before
    exhausting the token budget!
    """
    closed_think = bool(closed_think_tok or ("</think>" in raw_text))
    is_complete = bool(hit_eos and closed_think)
    if "</think>" in raw_text:
        post_think = raw_text.rsplit("</think>", 1)[-1].strip()
    else:
        post_think = ""

    def _parse_val(txt: str) -> str:
        t = txt.strip()
        if not t:
            return ""
        if item["family"] == "chomsky":
            pat = r"[01]" if item["task"] in ("PARITY", "EVEN_PAIRS") else r"[0-4]"
            m = re.findall(pat, t)
            return m[-1] if m else ""
        # Arith: strip commas/underscores inside digit strings and take the last integer
        cleaned = re.sub(r"(?<=\d)[,_](?=\d)", "", t)
        m = re.findall(r"\d+", cleaned)
        return m[-1].lstrip("0") or "0" if m else ""

    strict_pred = _parse_val(post_think) if is_complete else ""
    raw_source = post_think if post_think else raw_text[-240:]
    raw_pred = _parse_val(raw_source)
    target = str(item["target"])

    return {
        "closed_think": closed_think,
        "hit_eos": bool(hit_eos),
        "is_complete": is_complete,
        "is_truncated": not is_complete,
        "post_think_text": post_think[:300],
        "strict_pred": strict_pred,
        "raw_pred": raw_pred,
        "strict_correct": bool(is_complete and strict_pred == target),
        "raw_correct": bool(raw_pred == target),
    }


def choose_safe_think_batch_size(
    qwen: nn.Module,
    requested_bs: int = 20,
    max_new_tokens: int = 16384,
    max_prompt_len: int = 1200,
) -> int:
    """Compute exact KV-cache memory from `qwen.config` and cap `batch_size` safely to fit GPU VRAM."""
    if not torch.cuda.is_available():
        return max(1, min(requested_bs, 4))
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    cfg = qwen.config
    n_layers = int(getattr(cfg, "num_hidden_layers", 36))
    n_kv = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 8)))
    head_dim = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // int(cfg.num_attention_heads)))
    seq_max = max_prompt_len + max_new_tokens
    kv_bytes_per_seq = 2 * n_layers * n_kv * head_dim * 2 * seq_max  # bf16 = 2 bytes
    # Reserve ~17 GB for 4B bf16 model weights + CUDA workspace + Dynamic/Static KV headroom (prevents allocator thrashing!)
    avail_bytes = max(1, total_bytes - int(17.0 * (1024**3)))
    max_safe = max(1, int(avail_bytes // max(1, kv_bytes_per_seq)))
    return max(1, min(int(requested_bs), max_safe))


# ---------------------------------------------------------------------------
# 4. Fair 2-Shot PAL Prompt Builder, Code Extractor & Isolated Safe Sandbox
# ---------------------------------------------------------------------------


def build_pal_2shot_prompt(item: Dict[str, Any]) -> str:
    """Clean 2-shot Python code-generation prompt (Gao et al., ICML 2023) with ZERO test leakage."""
    if item["family"] == "chomsky":
        task = item["task"]
        if task == "PARITY":
            return (
                "Write a concise Python program that assigns the final string answer to `answer`.\n"
                "Task: Compute the parity (number of '1's modulo 2) of a binary string.\n\n"
                "Example 1:\nInput: 10110\n```python\ns = \"10110\"\nanswer = str(s.count(\"1\") % 2)\n```\n\n"
                "Example 2:\nInput: 001100\n```python\ns = \"001100\"\nanswer = str(s.count(\"1\") % 2)\n```\n\n"
                f"Now solve this input. Return ONLY one ```python block assigning `answer`.\nInput: {item['input_str']}"
            )
        if task == "EVEN_PAIRS":
            return (
                "Write a concise Python program that assigns the final string answer to `answer`.\n"
                "Task: Count transitions ('01' and '10') in a binary string modulo 2.\n\n"
                "Example 1:\nInput: 001110\n```python\n"
                "s = \"001110\"\n"
                "transitions = sum(1 for i in range(len(s) - 1) if s[i] != s[i + 1])\n"
                "answer = str(transitions % 2)\n```\n\n"
                "Example 2:\nInput: 0101001\n```python\n"
                "s = \"0101001\"\n"
                "transitions = sum(1 for i in range(len(s) - 1) if s[i] != s[i + 1])\n"
                "answer = str(transitions % 2)\n```\n\n"
                f"Now solve this input. Return ONLY one ```python block assigning `answer`.\nInput: {item['input_str']}"
            )
        if task == "CYCLE_NAV_5":
            return (
                "Write a concise Python program that assigns the final string answer to `answer`.\n"
                "Task: Start at position 0 on a 5-state ring (0..4). Actions: '0'=stay, '1'=+1 mod 5, '2'=-1 mod 5.\n\n"
                "Example 1:\nInput: 1112\n```python\n"
                "s = \"1112\"\n"
                "pos = 0\n"
                "for ch in s:\n"
                "    if ch == \"1\":\n"
                "        pos = (pos + 1) % 5\n"
                "    elif ch == \"2\":\n"
                "        pos = (pos - 1) % 5\n"
                "answer = str(pos)\n```\n\n"
                "Example 2:\nInput: 12022\n```python\n"
                "s = \"12022\"\n"
                "pos = 0\n"
                "for ch in s:\n"
                "    if ch == \"1\":\n"
                "        pos = (pos + 1) % 5\n"
                "    elif ch == \"2\":\n"
                "        pos = (pos - 1) % 5\n"
                "answer = str(pos)\n```\n\n"
                f"Now solve this input. Return ONLY one ```python block assigning `answer`.\nInput: {item['input_str']}"
            )
        # MOD_ARITH_5 official with * precedence
        return (
            "Write a concise Python program that assigns the final string answer to `answer`.\n"
            "Task: Evaluate an arithmetic expression modulo 5 using standard operator precedence (* before + and -).\n\n"
            "Example 1:\nInput: 1+2*3\n```python\n"
            "expr = \"1+2*3\"\n"
            "answer = str(eval(expr) % 5)\n```\n\n"
            "Example 2:\nInput: 4-2*2+1\n```python\n"
            "expr = \"4-2*2+1\"\n"
            "answer = str(eval(expr) % 5)\n```\n\n"
            f"Now solve this input. Return ONLY one ```python block assigning `answer`.\nInput: {item['input_str']}"
        )

    # Arith 128d / 512d
    return (
        "Write a concise Python program that assigns the exact decimal sum as a string to `answer`.\n\n"
        "Example 1:\nCompute: 385 + 947\n```python\n"
        "a = int(\"385\")\n"
        "b = int(\"947\")\n"
        "answer = str(a + b)\n```\n\n"
        "Example 2:\nCompute: 9999 + 1024\n```python\n"
        "a = int(\"9999\")\n"
        "b = int(\"1024\")\n"
        "answer = str(a + b)\n```\n\n"
        f"Now solve this input. Return ONLY one ```python block assigning `answer`.\n"
        f"Compute: {item['A']} + {item['B']}"
    )


def extract_python_code(gen_text: str) -> str:
    """Extract Python snippet cleanly from fenced markdown blocks (or fallback to raw code)."""
    txt = gen_text.strip()
    if not txt:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\r?\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    # Handle unclosed fenced block (e.g., if truncated near budget)
    m_open = re.search(r"```(?:python|py)?\s*\r?\n(.*)", txt, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).strip()
    # Fallback: raw Python code if it looks like executable assignment/print
    if "answer" in txt or "print(" in txt:
        return txt
    return ""


_PAL_SANDBOX_RUNNER = r"""
import ast, io, json, sys, contextlib

def _safe_arith_eval(expr):
    if not isinstance(expr, str):
        raise ValueError("eval expects str")
    tree = ast.parse(expr, mode="eval")
    def _eval_node(node):
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _eval_node(node.operand)
            return +v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp):
            l = _eval_node(node.left)
            r = _eval_node(node.right)
            if isinstance(node.op, ast.Add): return l + r
            if isinstance(node.op, ast.Sub): return l - r
            if isinstance(node.op, ast.Mult): return l * r
            if isinstance(node.op, ast.FloorDiv): return l // r
            if isinstance(node.op, ast.Mod): return l % r
            if isinstance(node.op, ast.Pow) and abs(r) <= 16: return l ** r
        raise ValueError("disallowed expression node")
    return _eval_node(tree)

code = json.loads(sys.stdin.read())
try:
    compiled = compile(code, "<pal>", "exec")
except SyntaxError as e:
    print(json.dumps({"status": "syntax_error", "output": "", "error": f"{type(e).__name__}: {e}"}))
    sys.exit(0)

safe_builtins = {
    "int": int, "str": str, "float": float, "bool": bool, "len": len, "sum": sum,
    "range": range, "abs": abs, "min": min, "max": max, "list": list, "dict": dict,
    "set": set, "tuple": tuple, "enumerate": enumerate, "zip": zip, "sorted": sorted,
    "reversed": reversed, "map": map, "filter": filter, "ord": ord, "chr": chr,
    "divmod": divmod, "pow": pow, "any": any, "all": all, "isinstance": isinstance,
    "print": print, "eval": _safe_arith_eval,
}
ns = {"__builtins__": safe_builtins}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(compiled, ns, ns)
except Exception as e:
    print(json.dumps({"status": "runtime_error", "output": "", "error": f"{type(e).__name__}: {e}"}))
    sys.exit(0)

ans_val = ns.get("answer", None)
if ans_val is not None and str(ans_val).strip() != "":
    out = str(ans_val).strip()
else:
    lines = [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]
    out = lines[-1] if lines else ""

if out == "":
    print(json.dumps({"status": "empty_output", "output": "", "error": "no answer variable or stdout"}))
else:
    print(json.dumps({"status": "ok", "output": out, "error": ""}))
"""


def execute_pal_code_sandbox(code: str, timeout_sec: float = 3.0) -> Dict[str, Any]:
    """Execute extracted PAL Python snippet in an isolated restricted subprocess with strict timeout."""
    if not code or not code.strip():
        return {"status": "no_code", "output": "", "error": "no_python_code_extracted", "exec_ms": 0.0}
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if sys.platform == "win32":
        env.setdefault("TMP", "D:\\Temp")
        env.setdefault("TEMP", "D:\\Temp")
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(
            [sys.executable, "-I", "-c", _PAL_SANDBOX_RUNNER],
            input=json.dumps(code),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
        )
        exec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if cp.returncode == 0 and cp.stdout.strip():
            res = json.loads(cp.stdout.strip().splitlines()[-1])
            res["exec_ms"] = exec_ms
            return res
        return {
            "status": "runtime_error",
            "output": "",
            "error": (cp.stderr or cp.stdout or f"rc={cp.returncode}").strip()[:240],
            "exec_ms": exec_ms,
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "output": "",
            "error": f"timeout>{timeout_sec}s",
            "exec_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "status": "runtime_error",
            "output": "",
            "error": f"{type(exc).__name__}: {exc}"[:240],
            "exec_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


# ---------------------------------------------------------------------------
# 5. Batched Evaluators (Thinking-16k & PAL-2048) with OOM Auto-Recovery
# ---------------------------------------------------------------------------


@torch.no_grad()
def _batched_generate_with_oom_fallback(
    qwen: nn.Module,
    tok: Any,
    prompt_ids_list: Sequence[List[int]],
    device: torch.device,
    max_new_tokens: int,
    batch_size: int,
    tag: str,
) -> Tuple[List[List[int]], List[bool], List[float], float]:
    """Left-padded batched greedy `qwen.generate` with exact EOS detection & OOM batch-halving fallback."""
    qwen.eval()
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_id = int(tok.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [eos_id]
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_ids:
        stop_ids.append(im_end_id)
    stop_set = set(stop_ids)

    all_gen_ids: List[List[int]] = []
    all_hit_eos: List[bool] = []
    all_sec_per: List[float] = []

    cur_bs = max(1, int(batch_size))
    idx = 0
    n_tot = len(prompt_ids_list)
    t_all = time.perf_counter()

    while idx < n_tot:
        chunk = prompt_ids_list[idx : idx + cur_bs]
        mt = max(len(s) for s in chunk)
        x = torch.full((len(chunk), mt), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(chunk), mt), dtype=torch.long, device=device)
        for bi, s in enumerate(chunk):
            x[bi, mt - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            am[bi, mt - len(s) :] = 1
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            gen_kwargs: Dict[str, Any] = dict(
                input_ids=x,
                attention_mask=am,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=stop_ids,
            )
            if max_new_tokens >= 4096 and os.environ.get("EXP2B_STATIC_CACHE", "1") == "1":
                try:
                    g = qwen.generate(**gen_kwargs, cache_implementation="static")
                except (TypeError, ValueError, RuntimeError) as _ce:
                    if "out of memory" in str(_ce).lower():
                        raise torch.cuda.OutOfMemoryError(str(_ce))
                    print(f"    [{tag}] static cache unavailable ({type(_ce).__name__}); using default cache", flush=True)
                    g = qwen.generate(**gen_kwargs)
            else:
                g = qwen.generate(**gen_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - ts
        except torch.cuda.OutOfMemoryError:
            del x, am
            gc.collect()
            torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"    [{tag}] OOM -> reducing batch_size to {cur_bs} and retrying idx={idx}", flush=True)
            continue

        sec_per = dt / len(chunk)
        lens_batch: List[int] = []
        eos_batch = 0
        for bi in range(len(chunk)):
            raw_g = g[bi, mt:].tolist()
            eos_pos = next((k for k, tid in enumerate(raw_g) if tid in stop_set), None)
            if eos_pos is not None:
                act = raw_g[:eos_pos]
                hit_e = True
            else:
                # Strip trailing pad_ids if any
                pad_pos = next((k for k, tid in enumerate(raw_g) if tid == pad_id), len(raw_g))
                act = raw_g[:pad_pos]
                hit_e = False
            all_gen_ids.append(act)
            all_hit_eos.append(hit_e)
            all_sec_per.append(sec_per)
            lens_batch.append(len(act))
            eos_batch += int(hit_e)

        idx += len(chunk)
        del x, am, g
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"    [{tag}] {idx:3d}/{n_tot:3d} (bs={len(chunk)}) | batch={dt:.1f}s ({sec_per:.2f}s/p) "
            f"| eos={eos_batch}/{len(chunk)} | tok_min/med/max={min(lens_batch)}/{int(statistics.median(lens_batch))}/{max(lens_batch)}",
            flush=True,
        )

    return all_gen_ids, all_hit_eos, all_sec_per, time.perf_counter() - t_all


def _summarize_thinking_split(split_name: str, items: Sequence[Dict[str, Any]], traces: Sequence[Dict[str, Any]], total_sec: float) -> Dict[str, Any]:
    n = len(items)
    raw_hits = sum(int(t["raw_correct"]) for t in traces)
    strict_hits = sum(int(t["strict_correct"]) for t in traces)
    trunc_cnt = sum(int(t["is_truncated"]) for t in traces)
    hit_budget_cnt = sum(int(not t["hit_eos"]) for t in traces)
    unclosed_think_cnt = sum(int(not t["closed_think"]) for t in traces)
    glens = [int(t["gen_tokens"]) for t in traces]

    by_stratum: Dict[str, Dict[str, Any]] = {}
    for st_name in sorted({it["stratum"] for it in items}):
        sub = [t for t in traces if t["stratum"] == st_name]
        sn = len(sub)
        sh = sum(int(t["strict_correct"]) for t in sub)
        rh = sum(int(t["raw_correct"]) for t in sub)
        tr = sum(int(t["is_truncated"]) for t in sub)
        by_stratum[st_name] = {
            "n": sn,
            "strict_non_truncated_acc": round(sh / max(1, sn), 4),
            "strict_hits": f"{sh}/{sn}",
            "strict_wilson_95ci": list(wilson_ci_95(sh, sn)),
            "raw_exact_acc": round(rh / max(1, sn), 4),
            "raw_hits": f"{rh}/{sn}",
            "truncation_rate": round(tr / max(1, sn), 4),
            "avg_gen_tokens": round(sum(t["gen_tokens"] for t in sub) / max(1, sn), 1),
        }

    return {
        "split": split_name,
        "n": n,
        "strict_non_truncated_acc": round(strict_hits / max(1, n), 4),
        "strict_hits": f"{strict_hits}/{n}",
        "strict_wilson_95ci": list(wilson_ci_95(strict_hits, n)),
        "raw_exact_acc": round(raw_hits / max(1, n), 4),
        "raw_hits": f"{raw_hits}/{n}",
        "raw_wilson_95ci": list(wilson_ci_95(raw_hits, n)),
        "truncation_rate": round(trunc_cnt / max(1, n), 4),
        "hit_16k_budget_rate": round(hit_budget_cnt / max(1, n), 4),
        "unclosed_think_rate": round(unclosed_think_cnt / max(1, n), 4),
        "avg_gen_tokens": round(sum(glens) / max(1, n), 1),
        "median_gen_tokens": round(statistics.median(glens), 1) if glens else 0.0,
        "max_gen_tokens": max(glens) if glens else 0,
        "wall_clock_sec_per_prompt": round(total_sec / max(1, n), 3),
        "total_wall_clock_sec": round(total_sec, 2),
        "by_stratum": by_stratum,
    }


def eval_thinking_16k_split(
    qwen: nn.Module,
    tok: Any,
    split_name: str,
    items: Sequence[Dict[str, Any]],
    device: torch.device,
    max_new_tokens: int = 16384,
    requested_batch_size: int = 20,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    prompt_ids_list = [format_qwen3_chat(tok, build_thinking_user_prompt(it), enable_thinking=True) for it in items]
    max_p = max(len(s) for s in prompt_ids_list)
    safe_bs = choose_safe_think_batch_size(qwen, requested_bs=requested_batch_size, max_new_tokens=max_new_tokens, max_prompt_len=max_p)
    print(f"  [Thinking-16k {split_name}] n={len(items)} max_prompt={max_p} safe_bs={safe_bs} (req={requested_batch_size})", flush=True)

    think_end_id = tok.convert_tokens_to_ids("</think>")
    gen_ids_list, hit_eos_list, sec_per_list, total_sec = _batched_generate_with_oom_fallback(
        qwen, tok, prompt_ids_list, device, max_new_tokens=max_new_tokens, batch_size=safe_bs, tag=f"Think16k/{split_name}"
    )

    traces: List[Dict[str, Any]] = []
    for it, gids, hit_e, sec_p in zip(items, gen_ids_list, hit_eos_list, sec_per_list):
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
                "wall_clock_sec": round(sec_p, 3),
                **parsed,
                "output_head_tail": trace_snippet,
            }
        )

    summary = _summarize_thinking_split(split_name, items, traces, total_sec)
    summary["effective_batch_size"] = safe_bs
    summary["max_new_tokens"] = max_new_tokens
    summary["do_sample"] = False
    summary["enable_thinking"] = True
    return summary, traces


def eval_pal_2048_split(
    qwen: nn.Module,
    tok: Any,
    split_name: str,
    items: Sequence[Dict[str, Any]],
    device: torch.device,
    max_new_tokens: int = 2048,
    batch_size: int = 16,
    sandbox_timeout_sec: float = 3.0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    prompt_ids_list = [format_qwen3_chat(tok, build_pal_2shot_prompt(it), enable_thinking=False) for it in items]
    gen_ids_list, hit_eos_list, sec_per_list, gen_total_sec = _batched_generate_with_oom_fallback(
        qwen, tok, prompt_ids_list, device, max_new_tokens=max_new_tokens, batch_size=batch_size, tag=f"PAL2048/{split_name}"
    )

    t_sb = time.perf_counter()
    traces: List[Dict[str, Any]] = []
    for it, gids, hit_e, sec_p in zip(items, gen_ids_list, hit_eos_list, sec_per_list):
        gen_txt = tok.decode(gids, skip_special_tokens=True)
        code = extract_python_code(gen_txt)
        sb = execute_pal_code_sandbox(code, timeout_sec=sandbox_timeout_sec)
        pred_clean = sb["output"].strip()
        if item_is_arith := (it["family"] == "arith"):
            pred_clean = re.sub(r"[,_\s]", "", pred_clean)
            if pred_clean.isdigit():
                pred_clean = pred_clean.lstrip("0") or "0"
        correct = bool(sb["status"] == "ok" and pred_clean == str(it["target"]))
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
                "hit_eos": bool(hit_e),
                "gen_sec": round(sec_p, 3),
                "sandbox_status": sb["status"],
                "sandbox_output": sb["output"][:120],
                "sandbox_error": sb["error"][:200],
                "sandbox_exec_ms": sb["exec_ms"],
                "pred_clean": pred_clean[:120],
                "correct": correct,
                "code_len_chars": len(code),
                "code_head_tail": code if len(code) <= 600 else (code[:300] + "\n# ...[TRUNC]...\n" + code[-300:]),
            }
        )
    sb_total_sec = time.perf_counter() - t_sb
    total_sec = gen_total_sec + sb_total_sec

    n = len(items)
    hits = sum(int(t["correct"]) for t in traces)
    syn_err = sum(int(t["sandbox_status"] == "syntax_error") for t in traces)
    rt_err = sum(int(t["sandbox_status"] == "runtime_error") for t in traces)
    to_err = sum(int(t["sandbox_status"] == "timeout") for t in traces)
    nc_err = sum(int(t["sandbox_status"] in ("no_code", "empty_output")) for t in traces)
    glens = [int(t["gen_tokens"]) for t in traces]

    by_stratum: Dict[str, Dict[str, Any]] = {}
    for st_name in sorted({it["stratum"] for it in items}):
        sub = [t for t in traces if t["stratum"] == st_name]
        sn = len(sub)
        sh = sum(int(t["correct"]) for t in sub)
        se = sum(int(t["sandbox_status"] != "ok") for t in sub)
        by_stratum[st_name] = {
            "n": sn,
            "acc": round(sh / max(1, sn), 4),
            "hits": f"{sh}/{sn}",
            "wilson_95ci": list(wilson_ci_95(sh, sn)),
            "exec_error_rate": round(se / max(1, sn), 4),
            "avg_gen_tokens": round(sum(t["gen_tokens"] for t in sub) / max(1, sn), 1),
        }

    summary = {
        "split": split_name,
        "n": n,
        "acc": round(hits / max(1, n), 4),
        "hits": f"{hits}/{n}",
        "wilson_95ci": list(wilson_ci_95(hits, n)),
        "syntax_error_rate": round(syn_err / max(1, n), 4),
        "runtime_error_rate": round(rt_err / max(1, n), 4),
        "timeout_rate": round(to_err / max(1, n), 4),
        "no_code_or_empty_rate": round(nc_err / max(1, n), 4),
        "total_exec_error_rate": round((syn_err + rt_err + to_err + nc_err) / max(1, n), 4),
        "avg_gen_tokens": round(sum(glens) / max(1, n), 1),
        "median_gen_tokens": round(statistics.median(glens), 1) if glens else 0.0,
        "max_gen_tokens": max(glens) if glens else 0,
        "wall_clock_sec_per_prompt": round(total_sec / max(1, n), 3),
        "gen_wall_clock_sec": round(gen_total_sec, 2),
        "sandbox_wall_clock_sec": round(sb_total_sec, 2),
        "total_wall_clock_sec": round(total_sec, 2),
        "max_new_tokens": max_new_tokens,
        "requires_external_interpreter": True,
        "by_stratum": by_stratum,
    }
    return summary, traces


# ---------------------------------------------------------------------------
# 6. Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    _ensure_deps()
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
    think_req_bs = int(os.environ.get("EXP2B_THINK_BATCH_SIZE", "20"))
    pal_bs = int(os.environ.get("EXP2B_PAL_BATCH_SIZE", "16"))
    think_budget = int(os.environ.get("EXP2B_THINK_MAX_NEW_TOKENS", "16384"))
    pal_budget = int(os.environ.get("EXP2B_PAL_MAX_NEW_TOKENS", "2048"))
    resume_enabled = os.environ.get("EXP2B_RESUME", "1") == "1"

    print(
        f"=== EXP-2B (v6.1) REASONING SOTA BASELINES (Thinking-{think_budget} & PAL-{pal_budget}) "
        f"| GPU={gpu_name} | UTC={_utc_now()} ===",
        flush=True,
    )

    # 0. Fail-closed 9-manifest SHA-256 verification BEFORE loading ANY manifest!
    manifest_shas = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
    ch_std = load_jsonl(V5_MANIFEST_DIR / "chomsky_test_4000_sealed.jsonl")
    ch_ext = load_jsonl(V6_MANIFEST_DIR / "chomsky_v6_ext_L512_L1024_sealed.jsonl")
    ar_std = load_jsonl(V5_MANIFEST_DIR / "arith_test_500_sealed.jsonl")
    ar_ext = load_jsonl(V6_MANIFEST_DIR / "arith_v6_ext_256_512d_sealed.jsonl")

    splits = build_stratified_reasoning_eval_set(ch_std, ch_ext, ar_std, ar_ext, seed=20261231)
    print(
        f"[STRATIFIED SPLITS BUILT] "
        + ", ".join(f"{k}={len(v)}" for k, v in splits.items())
        + f" (total={sum(len(v) for v in splits.values())} shared prompts)",
        flush=True,
    )

    # 1. Load Frozen Qwen3-4B & record exact W_0 SHA-256
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    qwen = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)
    if getattr(qwen, "generation_config", None) is not None:
        qwen.generation_config.do_sample = False
        qwen.generation_config.temperature = None
        qwen.generation_config.top_p = None
        qwen.generation_config.top_k = None
    w0_sha_orig = streaming_module_sha256(qwen)
    print(f"[LOADED {MODEL_ID}] W_0_SHA={w0_sha_orig[:16]}...", flush=True)

    partial_fname = "exp2b_reasoning_sota_partial.json"
    master: Dict[str, Any] = {
        "schema": "neumann_v61_exp2b_reasoning_sota_v1",
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "started_at_utc": _utc_now(),
        "script_sha256": _file_sha256(Path(__file__).resolve()),
        "manifest_sha256": manifest_shas,
        "w0_sha256_before": w0_sha_orig,
        "stratified_counts": {k: len(v) for k, v in splits.items()},
        "pal_2048": {},
        "thinking_16k": {},
        "trace_files_sha256": {},
    }

    prev_p = out_dir / partial_fname
    if not prev_p.is_file() and drive_out is not None and (drive_out / partial_fname).is_file():
        prev_p = drive_out / partial_fname
    if resume_enabled and prev_p.is_file():
        prev = json.loads(prev_p.read_text(encoding="utf-8"))
        if prev.get("w0_sha256_before") == w0_sha_orig and prev.get("manifest_sha256") == manifest_shas:
            master["pal_2048"] = prev.get("pal_2048", {})
            master["thinking_16k"] = prev.get("thinking_16k", {})
            master["trace_files_sha256"] = prev.get("trace_files_sha256", {})
            print(
                f"[RESUMED PARTIAL] pal={sorted(master['pal_2048'].keys())} "
                f"| think={sorted(master['thinking_16k'].keys())}",
                flush=True,
            )

    def _save_partial() -> None:
        master["updated_at_utc"] = _utc_now()
        mirror_save_json(out_dir, drive_out, partial_fname, master)

    # 2. Baseline A: Fair PAL-2048 (Fast, runs first so results bank quickly!)
    print(f"\n[BASELINE A] Fair PAL (Gao et al., ICML 2023, max_new_tokens={pal_budget}, 3s sandbox)...", flush=True)
    for split_name, items in splits.items():
        if split_name in master["pal_2048"]:
            print(f"  [SKIP COMPLETED PAL/{split_name}]", flush=True)
            continue
        pal_sum, pal_tr = eval_pal_2048_split(
            qwen, tok, split_name, items, device, max_new_tokens=pal_budget, batch_size=pal_bs, sandbox_timeout_sec=3.0
        )
        tf = f"traces/pal_{pal_budget}_{split_name}.jsonl"
        master["trace_files_sha256"][tf] = mirror_save_jsonl(out_dir, drive_out, tf, pal_tr)
        master["pal_2048"][split_name] = pal_sum
        print(
            f"  [PAL {split_name}] acc={pal_sum['acc']*100:.1f}% ({pal_sum['hits']}) "
            f"| err={pal_sum['total_exec_error_rate']*100:.1f}% (syn={pal_sum['syntax_error_rate']*100:.1f}% "
            f"rt={pal_sum['runtime_error_rate']*100:.1f}% to={pal_sum['timeout_rate']*100:.1f}%) "
            f"| avg_toks={pal_sum['avg_gen_tokens']} | {pal_sum['wall_clock_sec_per_prompt']:.2f}s/p",
            flush=True,
        )
        _save_partial()

    # 3. Baseline B: Batched Qwen3-4B Thinking-16k (Stratified subset matching exact PAL-2048 items!)
    # Optional `EXP2B_THINK_LIMITS="52,24,24"` runs exact n=100 evenly stratified across every stratum
    # while keeping full n=180 PAL-2048 intact and exact paired overlap on all 100 Thinking prompts!
    think_lim_raw = os.environ.get("EXP2B_THINK_LIMITS", "").strip()
    think_splits: Dict[str, List[Dict[str, Any]]] = {}
    if think_lim_raw:
        lim_vals = [int(x) for x in think_lim_raw.split(",")]
        for (sname, sitems), lim_n in zip(splits.items(), lim_vals):
            if lim_n >= len(sitems):
                think_splits[sname] = list(sitems)
            else:
                by_st: Dict[str, List[Dict[str, Any]]] = {}
                for it in sitems:
                    by_st.setdefault(it["stratum"], []).append(it)
                st_names = sorted(by_st.keys())
                base_k, rem_k = divmod(lim_n, len(st_names))
                picked: List[Dict[str, Any]] = []
                for si, stn in enumerate(st_names):
                    picked.extend(by_st[stn][: base_k + (1 if si < rem_k else 0)])
                think_splits[sname] = picked
    else:
        think_splits = {k: list(v) for k, v in splits.items()}
    master["thinking_stratified_counts"] = {k: len(v) for k, v in think_splits.items()}

    print(
        f"\n[BASELINE B] Batched Qwen3-4B Thinking-{think_budget} (enable_thinking=True, do_sample=False, "
        + ", ".join(f"{k}={len(v)}" for k, v in think_splits.items())
        + f", total={sum(len(v) for v in think_splits.values())})...",
        flush=True,
    )
    for split_name, items in think_splits.items():
        if split_name in master["thinking_16k"]:
            print(f"  [SKIP COMPLETED THINK/{split_name}]", flush=True)
            continue
        th_sum, th_tr = eval_thinking_16k_split(
            qwen,
            tok,
            split_name,
            items,
            device,
            max_new_tokens=think_budget,
            requested_batch_size=think_req_bs,
        )
        tf = f"traces/thinking_{think_budget}_{split_name}.jsonl"
        master["trace_files_sha256"][tf] = mirror_save_jsonl(out_dir, drive_out, tf, th_tr)
        master["thinking_16k"][split_name] = th_sum
        print(
            f"  [Thinking-{think_budget} {split_name}] strict_acc={th_sum['strict_non_truncated_acc']*100:.1f}% "
            f"({th_sum['strict_hits']}) | raw_acc={th_sum['raw_exact_acc']*100:.1f}% ({th_sum['raw_hits']}) "
            f"| trunc={th_sum['truncation_rate']*100:.1f}% | avg_toks={th_sum['avg_gen_tokens']} "
            f"| {th_sum['wall_clock_sec_per_prompt']:.2f}s/p",
            flush=True,
        )
        _save_partial()

    # 4. Final W_0 SHA-256 verification & master export
    w0_sha_after = streaming_module_sha256(qwen)
    assert w0_sha_after == w0_sha_orig, f"FATAL W_0 SHA-256 MISMATCH: {w0_sha_after} != {w0_sha_orig}"
    master["w0_sha256_after"] = w0_sha_after
    master["w0_sha256_unchanged"] = True
    master["completed_at_utc"] = _utc_now()
    master["total_elapsed_sec"] = round(time.time() - t_all, 1)

    res_sha = mirror_save_json(out_dir, drive_out, "exp2b_reasoning_sota_results.json", master)
    print(
        f"\n[EXP-2B COMPLETE | total={master['total_elapsed_sec']}s | W_0_SHA_UNCHANGED=True | "
        f"results_sha={res_sha[:16]}...]",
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
