# -*- coding: utf-8 -*-
"""Exact B1 Re-Evaluation of Stored Qwen3.5-9B Pillar A Programs with import torch/math Whitelisted."""
from __future__ import annotations

import json
import math
import pathlib
import statistics
import sys
import time
import traceback
from collections import Counter
from typing import Any, Dict

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from neumann_net.v5 import pillarA_harness as ph

ALLOWED_IMPORTS = {"torch", "math", "torch.nn", "torch.nn.functional"}


def _safe_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
    if name in ALLOWED_IMPORTS or name.startswith("torch."):
        return __import__(name, globals, locals, fromlist, level)
    raise ImportError(f"Disallowed import: {name}")


def classify_error(err: str) -> str:
    if not err:
        return "ok"
    if err.startswith("AST_REJECT:"):
        return "ast_reject"
    if "Missing build_weights" in err:
        return "missing_build_weights"
    if "Expected StdTransWSPCore" in err or "Expected QuantSafeProgramSlotV5" in err:
        if "NoneType" in err:
            return "returned_none"
        return "wrong_module_type"
    if "requires looped=" in err:
        return "looped_flag_mismatch"
    if "SyntaxError" in err or "IndentationError" in err:
        return "syntax_error"
    if "ImportError" in err or "ModuleNotFoundError" in err:
        return "disallowed_import"
    if "NameError" in err:
        return "name_error"
    if "AttributeError" in err:
        return "attribute_error"
    if "IndexError" in err or "RuntimeError" in err or "ValueError" in err or "TypeError" in err:
        return err.split(":")[0].strip()
    return err.split(":")[0].strip()[:40]


def eval_one_whitelisted(code_str: str, arm: str, task_name: str, datasets: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    if not code_str or not code_str.strip():
        return {"ok": False, "error": "EmptyCode: empty", "error_cat": "empty_code"}
    ok_ast, msg_ast = ph.audit_agent_builder_code(code_str)
    if not ok_ast:
        return {"ok": False, "error": f"AST_REJECT: {msg_ast}", "error_cat": "ast_reject"}
    ns: Dict[str, Any] = {
        "__builtins__": {
            "range": range, "len": len, "int": int, "float": float, "bool": bool, "str": str,
            "min": min, "max": max, "sum": sum, "abs": abs, "pow": pow, "enumerate": enumerate,
            "zip": zip, "list": list, "tuple": tuple, "dict": dict, "set": set, "round": round,
            "isinstance": isinstance, "hasattr": hasattr, "getattr": getattr, "setattr": setattr,
            "slice": slice, "any": any, "all": all, "sorted": sorted, "reversed": reversed,
            "__import__": _safe_import,
        },
        "torch": torch,
        "math": math,
        "StdTransWSPCore": ph.StdTransWSPCore,
        "QuantSafeProgramSlotV5": ph.QuantSafeProgramSlotV5,
    }
    try:
        exec(compile(code_str, f"<qwen9b_wl_{arm}_{task_name}>", "exec"), ns, ns)
        fn = ns.get("build_weights")
        if not callable(fn):
            return {"ok": False, "error": "Missing build_weights(extra=None) function", "error_cat": "missing_build_weights"}
        extra = datasets[task_name].get("extra")
        core = fn(extra)
        if arm in ("A2", "A3") and not isinstance(core, ph.StdTransWSPCore):
            err = f"Expected StdTransWSPCore, got {type(core)}"
            return {"ok": False, "error": err, "error_cat": classify_error(err)}
        if arm == "B1" and not isinstance(core, ph.QuantSafeProgramSlotV5):
            err = f"Expected QuantSafeProgramSlotV5, got {type(core)}"
            return {"ok": False, "error": err, "error_cat": classify_error(err)}
        if arm == "A2" and core.looped:
            return {"ok": False, "error": "Arm A2 requires looped=False", "error_cat": "looped_flag_mismatch"}
        if arm == "A3" and not core.looped:
            return {"ok": False, "error": "Arm A3 requires looped=True", "error_cat": "looped_flag_mismatch"}
        core = core.to(device)
        res = ph.evaluate_core_on_task(core, task_name, datasets, device)
        res["ok"] = True
        res["error_cat"] = "ok"
        res["loc"] = len([ln for ln in code_str.splitlines() if ln.strip() and not ln.strip().startswith("#")])
        return res
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        return {"ok": False, "error": err[:300], "error_cat": classify_error(err), "tb": traceback.format_exc()[-300:]}


def main() -> None:
    t0 = time.time()
    raw_p = ROOT / "neumann_net" / "v5" / "pillarA_qwen9b_raw_and_eval.json"
    raw = json.loads(raw_p.read_text(encoding="utf-8"))
    recs = raw["records"]
    ds = ph.make_pillarA_datasets(seed=20261229)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running exact B1 re-eval on device={device}", flush=True)

    err_orig_r1 = Counter()
    err_orig_best = Counter()
    err_wl_r1 = Counter()
    err_wl_best = Counter()
    by_arm = {
        a: {"p1": 0, "s3": 0, "ok_r1": 0, "ok_best": 0, "id_scores": [], "fp32_oods": [], "bf16_oods": [], "w8a8_oods": []}
        for a in ("A2", "A3", "B1")
    }
    out_recs = []

    for idx, r in enumerate(recs):
        arm, task, trial = r["arm"], r["task"], r["trial"]
        err_orig_r1[classify_error("" if r["eval_round1"].get("ok") else r["eval_round1"].get("error", ""))] += 1
        err_orig_best[classify_error("" if r["eval_best"].get("ok") else r["eval_best"].get("error", ""))] += 1

        ev_r1 = eval_one_whitelisted(r.get("code_round1", ""), arm, task, ds, device)
        if r.get("code_best") and r.get("code_best") != r.get("code_round1"):
            ev_b_raw = eval_one_whitelisted(r.get("code_best", ""), arm, task, ds, device)
            id1 = float(ev_r1.get("modes", {}).get("fp32", {}).get("id", -1.0)) if ev_r1.get("ok") else -1.0
            id2 = float(ev_b_raw.get("modes", {}).get("fp32", {}).get("id", -1.0)) if ev_b_raw.get("ok") else -1.0
            # Track both stored-code_best re-eval AND true best-of-(r1, best)
            ev_best = ev_b_raw if (id2 > id1 or (not ev_r1.get("ok") and ev_b_raw.get("ok"))) else ev_r1
        else:
            ev_b_raw = ev_r1
            ev_best = ev_r1

        id_r1 = float(ev_r1.get("modes", {}).get("fp32", {}).get("id", 0.0)) if ev_r1.get("ok") else 0.0
        id_b = float(ev_best.get("modes", {}).get("fp32", {}).get("id", 0.0)) if ev_best.get("ok") else 0.0
        p1 = bool(ev_r1.get("ok") and id_r1 >= 0.98)
        s3 = bool(ev_best.get("ok") and id_b >= 0.98)

        err_wl_r1[ev_r1["error_cat"]] += 1
        err_wl_best[ev_best["error_cat"]] += 1

        by_arm[arm]["p1"] += int(p1)
        by_arm[arm]["s3"] += int(s3)
        by_arm[arm]["ok_r1"] += int(bool(ev_r1.get("ok")))
        by_arm[arm]["ok_best"] += int(bool(ev_best.get("ok")))
        by_arm[arm]["id_scores"].append(id_b)
        if ev_best.get("ok"):
            for mk, dst in (("fp32", "fp32_oods"), ("native_bf16", "bf16_oods"), ("w8a8", "w8a8_oods")):
                md = ev_best["modes"][mk]
                oods = [v for k, v in md.items() if k != "id"]
                by_arm[arm][dst].append(sum(oods) / max(1, len(oods)))
        else:
            for dst in ("fp32_oods", "bf16_oods", "w8a8_oods"):
                by_arm[arm][dst].append(0.0)

        out_recs.append({
            "arm": arm, "task": task, "trial": trial,
            "pass1": p1, "success3": s3,
            "id_fp32_r1": round(id_r1, 4), "id_fp32_best": round(id_b, 4),
            "r1_cat": ev_r1["error_cat"], "best_cat": ev_best["error_cat"],
            "best_error": ev_best.get("error", ""),
            "modes_best": ev_best.get("modes") if ev_best.get("ok") else None,
        })
        if (idx + 1) % 35 == 0:
            print(f"[{idx+1}/105] elapsed={time.time()-t0:.1f}s", flush=True)

    summary = {
        "schema": "pillarA_qwen9b_whitelisted_import_reeval_v2",
        "elapsed_sec": round(time.time() - t0, 1),
        "allowed_imports": sorted(ALLOWED_IMPORTS),
        "n_records": len(recs),
        "original_sandbox_error_cats_round1": dict(err_orig_r1),
        "original_sandbox_error_cats_best": dict(err_orig_best),
        "whitelisted_error_cats_round1": dict(err_wl_r1),
        "whitelisted_error_cats_best": dict(err_wl_best),
        "by_arm": {
            a: {
                "pass1": f"{v['p1']}/35 ({v['p1']/35*100:.1f}%)",
                "success3": f"{v['s3']}/35 ({v['s3']/35*100:.1f}%)",
                "executable_r1": f"{v['ok_r1']}/35",
                "executable_best": f"{v['ok_best']}/35",
                "mean_id_fp32": round(statistics.mean(v["id_scores"]), 4),
                "max_id_fp32": round(max(v["id_scores"]), 4),
                "mean_fp32_ood": round(statistics.mean(v["fp32_oods"]), 4),
                "mean_bf16_ood": round(statistics.mean(v["bf16_oods"]), 4),
                "mean_w8a8_ood": round(statistics.mean(v["w8a8_oods"]), 4),
            } for a, v in by_arm.items()
        },
        "passing_records": [x for x in out_recs if x["success3"] or x["id_fp32_best"] >= 0.5],
        "records": out_recs,
    }
    out_p = ROOT / "results" / "v5_pillarA" / "pillarA_qwen9b_reeval_whitelist.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== QWEN3.5-9B WHITELISTED-IMPORT RE-EVAL SUMMARY ===")
    print("Orig Best:", dict(err_orig_best))
    print("WL R1:    ", dict(err_wl_r1))
    print("WL Best:  ", dict(err_wl_best))
    print("By Arm:   ", json.dumps(summary["by_arm"], indent=2))
    print("Passing/High-ID recs:", len(summary["passing_records"]))
    for pr in summary["passing_records"]:
        print("  *", pr["arm"], pr["task"], f"t={pr['trial']}", f"id={pr['id_fp32_best']}", f"s3={pr['success3']}", pr["modes_best"])


if __name__ == "__main__":
    main()
