# -*- coding: utf-8 -*-
"""Run Blind Agent Family 2 (`qwen3.5:9b` local offline, zero API cost) on Pillar A Frozen Spec Cards.

Runs 5 independent trials x 3 arms (A2, A3, B1) x 7 tasks (T1..T7) using the EXACT SHA-256 frozen
`pillarA_spec_cards_frozen.json`, evaluates Round-1 (Pass@1) AND up to 2 ID-only feedback rounds
(Success@3-rounds per M28), saves all raw responses + evaluation JSON, and unloads Ollama VRAM cleanly!
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

import tempfile
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from neumann_net.v5.pillarA_harness import (
    exec_and_eval_agent_code,
    make_pillarA_datasets,
)


def safe_exec_and_eval(code: str, arm: str, tname: str, timeout_s: int = 35) -> Dict[str, Any]:
    """Run `exec_and_eval_agent_code` in an isolated child process with hard timeout so broken looped models cannot hang."""
    tmp_dir = Path(tempfile.gettempdir())
    tmp_in = tmp_dir / "q9_eval_in.json"
    tmp_out = tmp_dir / "q9_eval_out.json"
    if tmp_out.exists():
        tmp_out.unlink()
    tmp_in.write_text(json.dumps({"code": code, "arm": arm, "tname": tname}), encoding="utf-8")
    runner = (
        f"import json, sys, torch; sys.path.insert(0, {str(ROOT)!r}); "
        "from neumann_net.v5.pillarA_harness import exec_and_eval_agent_code, make_pillarA_datasets; "
        f"cfg = json.loads(open({str(tmp_in)!r}, encoding='utf-8').read()); "
        "ds = make_pillarA_datasets(seed=20261229); "
        "ev = exec_and_eval_agent_code(cfg['code'], cfg['arm'], cfg['tname'], ds, torch.device('cpu')); "
        f"open({str(tmp_out)!r}, 'w', encoding='utf-8').write(json.dumps(ev))"
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        r = subprocess.run([sys.executable, "-c", runner], env=env, timeout=timeout_s, capture_output=True, text=True)
        if tmp_out.is_file():
            return json.loads(tmp_out.read_text(encoding="utf-8"))
        return {"ok": False, "error": f"SubprocessExit({r.returncode}): {r.stderr[-200:]}"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"EvalTimeoutError: exceeded {timeout_s}s on CPU (likely non-halting loop or oversized d_ff)"}

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:9b")
OUT_PATH = ROOT / "neumann_net" / "v5" / "pillarA_qwen9b_raw_and_eval.json"


def call_ollama(prompt: str, temperature: float = 0.6, seed: int = 0) -> str:
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You are an expert neural-circuit weight programmer. Return ONLY a single ```python code block defining `def build_weights(extra=None):` with pure analytical tensor weight assignments. No prose.",
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, "seed": seed, "num_predict": 1100, "num_ctx": 4096},
        "keep_alive": "10m",
    }
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                OLLAMA_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read().decode("utf-8"))
            return str(data.get("message", {}).get("content", ""))
        except Exception as exc:
            last_err = exc
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"Ollama failed after 3 attempts: {last_err}")


def unload_ollama() -> None:
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps({"model": MODEL, "prompt": "", "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20):
            pass
    except Exception:
        pass


def extract_code(txt: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", txt, flags=re.DOTALL)
    if m:
        return m[-1].strip()
    idx = txt.find("def build_weights")
    return txt[idx:].strip() if idx >= 0 else txt.strip()


def main() -> None:
    cards = json.loads((ROOT / "neumann_net" / "v5" / "pillarA_spec_cards_frozen.json").read_text(encoding="utf-8"))
    ds = make_pillarA_datasets(seed=20261229)
    dev = torch.device("cpu")  # Keep GPU 100% free for Ollama VRAM (zero HTTP-500 OOM contention!)

    tasks = list(cards["task_prompts"].keys())
    arms = ["A2", "A3", "B1"]
    n_trials = 5
    if OUT_PATH.is_file():
        results = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    else:
        results = {
            "agent": MODEL,
            "stdtrans_card_sha256": cards["stdtrans_sha256"],
            "neumann_card_sha256": cards["neumann_sha256"],
            "n_trials": n_trials,
            "records": [],
        }
    done_keys = {(r["arm"], r["task"], int(r["trial"])) for r in results.get("records", [])}
    t0 = time.time()
    try:
        # Phase 1: Complete Pass@1 across ALL (arm, task, trial) first, then Phase 2 runs Success@3 feedback!
        for arm in arms:
            card_txt = cards["neumann_card"] if arm == "B1" else cards["stdtrans_card"]
            arm_note = (
                "ARM B1: Return `QuantSafeProgramSlotV5` with raw hand-computed tensor weights."
                if arm == "B1"
                else (
                    "ARM A2: Return `StdTransWSPCore(..., looped=False, max_loop_steps=1)`."
                    if arm == "A2"
                    else "ARM A3: Return `StdTransWSPCore(..., looped=True, max_loop_steps=300)`."
                )
            )
            for tname in tasks:
                base_prompt = f"{card_txt}\n\n{arm_note}\n\n{cards['task_prompts'][tname]}\n\nWrite ONLY ```python\ndef build_weights(extra=None):\n...```"
                changed = False
                for tr in range(n_trials):
                    if (arm, tname, tr) in done_keys:
                        continue
                    raw1 = call_ollama(base_prompt, temperature=0.6, seed=1000 * tr + abs(hash((arm, tname))) % 997)
                    code1 = extract_code(raw1)
                    ev1 = exec_and_eval_agent_code(code1, arm, tname, ds, dev)
                    id_fp32_1 = float(ev1["modes"]["fp32"]["id"]) if ev1.get("ok") else 0.0
                    pass1 = id_fp32_1 >= 0.98
                    results["records"].append({
                        "arm": arm, "task": tname, "trial": tr,
                        "pass1_id_fp32": id_fp32_1, "pass1": pass1,
                        "success3": pass1, "rounds_used": 1,
                        "eval_round1": ev1, "eval_best": ev1,
                        "code_round1": code1, "code_best": code1,
                    })
                    done_keys.add((arm, tname, tr))
                    changed = True
                if changed:
                    sub = [r for r in results["records"] if r["arm"] == arm and r["task"] == tname]
                    p1_hits = sum(int(bool(r["pass1"])) for r in sub)
                    print(f"[Qwen3.5-9B Phase1 Pass@1] {arm} | {tname:32s} | Pass@1={p1_hits}/{len(sub)} ({time.time()-t0:.0f}s)", flush=True)
                    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

        # Phase 2: Success@3 ID-only feedback on any record where rounds_used < 3 and not success3!
        for rec in results["records"]:
            if rec.get("success3") or int(rec.get("rounds_used", 1)) >= 3:
                continue
            arm, tname, tr = rec["arm"], rec["task"], int(rec["trial"])
            card_txt = cards["neumann_card"] if arm == "B1" else cards["stdtrans_card"]
            arm_note = (
                "ARM B1: Return `QuantSafeProgramSlotV5` with raw hand-computed tensor weights."
                if arm == "B1"
                else (
                    "ARM A2: Return `StdTransWSPCore(..., looped=False, max_loop_steps=1)`."
                    if arm == "A2"
                    else "ARM A3: Return `StdTransWSPCore(..., looped=True, max_loop_steps=300)`."
                )
            )
            base_prompt = f"{card_txt}\n\n{arm_note}\n\n{cards['task_prompts'][tname]}\n\nWrite ONLY ```python\ndef build_weights(extra=None):\n...```"
            cur_code, cur_ev = rec["code_best"], rec["eval_best"]
            best_code, best_ev = cur_code, cur_ev
            rounds_used = int(rec.get("rounds_used", 1))
            passed = False
            while not passed and rounds_used < 3:
                rounds_used += 1
                fb = (
                    f"Round {rounds_used-1} failed ID unit test.\n"
                    f"Error/Status: {cur_ev.get('error', 'OK')}\n"
                    f"ID FP32 Accuracy: {cur_ev['modes']['fp32']['id'] if cur_ev.get('ok') else 0.0:.4f} (need >= 0.98).\n"
                    f"Previous code:\n```python\n{cur_code}\n```\nFix the bug analytically and return ONLY the corrected ```python block."
                )
                raw_r = call_ollama(base_prompt + "\n\n" + fb, temperature=0.4, seed=2000 * tr + rounds_used)
                cur_code = extract_code(raw_r)
                cur_ev = safe_exec_and_eval(cur_code, arm, tname, timeout_s=35)
                cur_id = float(cur_ev["modes"]["fp32"]["id"]) if cur_ev.get("ok") else 0.0
                if cur_id > (float(best_ev["modes"]["fp32"]["id"]) if best_ev.get("ok") else -1.0):
                    best_ev = cur_ev; best_code = cur_code
                if cur_id >= 0.98:
                    passed = True
            rec["success3"] = bool(passed or rec["pass1"])
            rec["rounds_used"] = rounds_used
            rec["eval_best"] = best_ev
            rec["code_best"] = best_code
            OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"[Qwen3.5-9B Phase2 Success@3] {arm} | {tname:32s} | trial={tr} | success3={rec['success3']} | r={rounds_used} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        unload_ollama()
    print(f"[Qwen3.5-9B PILLAR-A COMPLETE in {time.time()-t0:.1f}s] Saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
