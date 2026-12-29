# -*- coding: utf-8 -*-
"""Complete Pillar A Aggregator & Statistical Evaluator (`neumann_net/v5/eval_pillarA_complete.py`).

Evaluates ALL blind agent families (Family 1: Gemini Neon XHigh `n=5` trials; Family 2: Qwen3.5-9B `n=5` trials)
across ALL 3 agent arms (`A2`, `A3`, `B1`) + Reference Ceilings (`A4` Analytical RASP/Tracr StdTrans, `B2` Compiled
NeumannNet) across ALL 7 tasks (`T1..T7`, incl. anti-bias `T7_InContext_Associative_Recall`) and ALL 5 precisions
(`fp32`, `native_bf16`, `w8_pc`, `w8_pt`, `w8a8`), reporting:
  - Unbiased `Pass@1` (`id_fp32 >= 0.98`) and `Success@3-rounds` (`M28`, ID-only feedback)
  - Pre-registered headline metric: **Macro-mean OOD accuracy under `w8_pc` and `w8a8`** (separately over T1..T6 AND T1..T7!)
  - Hierarchical bootstrap 95% CIs across independent trials (`n=5`, 2,000 resamples)
  - Weight dynamic range (`max|W|`), `writable_scalars`, and code complexity (`LOC`)!
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from neumann_net.v5.core_v5 import VALID_COMPUTE_MODES
from neumann_net.v5.pillarA_harness import (
    build_A4_reference_stdtrans,
    build_B2_compiled_neumann,
    evaluate_core_on_task,
    exec_and_eval_agent_code,
    make_pillarA_datasets,
)

TASKS = [
    "T1_Chomsky_Parity",
    "T2_Chomsky_CycleNav5",
    "T3_Priority_Logic_3Class",
    "T4_Ripple_Carry_Add",
    "T5_Associative_KV_256",
    "T6_Dynamic_MultiHop_Graph",
    "T7_InContext_Associative_Recall",
]

# Pre-registered primary OOD split key per task (or ID/OOD key when task has noise/miss/OOD splits)
OOD_KEYS = {
    "T1_Chomsky_Parity": ["ood_40", "ood_64", "ood_128", "ood_256"],
    "T2_Chomsky_CycleNav5": ["ood_40", "ood_64", "ood_128", "ood_256"],
    "T3_Priority_Logic_3Class": ["ood_noisy"],
    "T4_Ripple_Carry_Add": ["ood_32", "ood_64", "ood_128"],
    "T5_Associative_KV_256": ["ood_all_and_miss"],
    "T6_Dynamic_MultiHop_Graph": ["ood_k5", "ood_k8"],
    "T7_InContext_Associative_Recall": ["ood_16"],
}


def ood_score_of_eval(ev: Dict[str, Any], task: str, mode: str) -> float:
    if not ev.get("ok", True) or "modes" not in ev or mode not in ev["modes"]:
        return 0.0
    m = ev["modes"][mode]
    keys = [k for k in OOD_KEYS[task] if k in m]
    if not keys:
        return 0.0
    return float(sum(float(m[k]) for k in keys) / len(keys))


def id_score_of_eval(ev: Dict[str, Any], mode: str = "fp32") -> float:
    if not ev.get("ok", True) or "modes" not in ev or mode not in ev["modes"]:
        return 0.0
    return float(ev["modes"][mode].get("id", 0.0))


def bootstrap_ci(vals: Sequence[float], n_boot: int = 2000, seed: int = 2026) -> List[float]:
    if not vals:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        samp = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(samp) / n)
    means.sort()
    return [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)]


def summarize_agent_records(records: Sequence[Dict[str, Any]], use_field: str = "eval_best") -> Dict[str, Any]:
    """Summarize records grouped by `(arm, task)` and macro-averaged across tasks (`T1..T6` and `T1..T7`)."""
    by_arm: Dict[str, Any] = {}
    for arm in ("A2", "A3", "B1"):
        arm_recs = [r for r in records if r["arm"] == arm]
        if not arm_recs:
            continue
        per_task: Dict[str, Any] = {}
        trials_set = sorted({int(r["trial"]) for r in arm_recs})
        for task in TASKS:
            t_recs = [r for r in arm_recs if r["task"] == task]
            if not t_recs:
                continue
            p1 = sum(int(bool(r.get("pass1"))) for r in t_recs)
            s3 = sum(int(bool(r.get("success3", r.get("pass1")))) for r in t_recs)
            mode_means: Dict[str, Dict[str, float]] = {}
            for mode in VALID_COMPUTE_MODES:
                id_vs = [id_score_of_eval(r[use_field], mode) for r in t_recs]
                ood_vs = [ood_score_of_eval(r[use_field], task, mode) for r in t_recs]
                mode_means[mode] = {
                    "id_mean": round(sum(id_vs) / len(id_vs), 4),
                    "ood_mean": round(sum(ood_vs) / len(ood_vs), 4),
                    "ood_max": round(max(ood_vs), 4),
                }
            max_ws = [float(r[use_field].get("max_abs_w", 0.0)) for r in t_recs if r[use_field].get("ok")]
            locs = [len([ln for ln in r.get("code_best", r.get("code_round1", "")).splitlines() if ln.strip()]) for r in t_recs]
            per_task[task] = {
                "n_trials": len(t_recs),
                "pass1": f"{p1}/{len(t_recs)}",
                "pass1_rate": round(p1 / len(t_recs), 4),
                "success3": f"{s3}/{len(t_recs)}",
                "success3_rate": round(s3 / len(t_recs), 4),
                "median_max_abs_w": round(statistics.median(max_ws), 3) if max_ws else None,
                "mean_loc": round(sum(locs) / max(1, len(locs)), 1),
                "modes": mode_means,
            }

        # Trial-level macro means across T1..T6 AND T1..T7 for hierarchical bootstrap CIs!
        macro: Dict[str, Any] = {}
        for subset_name, t_subset in (("T1_to_T6_wsp_core", TASKS[:6]), ("T1_to_T7_all_incl_recall", TASKS)):
            sub_m: Dict[str, Any] = {}
            for mode in VALID_COMPUTE_MODES:
                trial_macros = []
                for tr in trials_set:
                    vals = []
                    for task in t_subset:
                        hit = [r for r in arm_recs if r["task"] == task and int(r["trial"]) == tr]
                        vals.append(ood_score_of_eval(hit[0][use_field], task, mode) if hit else 0.0)
                    trial_macros.append(sum(vals) / len(vals))
                mean_v = sum(trial_macros) / max(1, len(trial_macros))
                sub_m[mode] = {
                    "macro_ood_mean": round(mean_v, 4),
                    "trial_values": [round(v, 4) for v in trial_macros],
                    "bootstrap_95ci": bootstrap_ci(trial_macros),
                }
            # Overall Pass@1 & Success@3 rates on subset
            sub_recs = [r for r in arm_recs if r["task"] in t_subset]
            p1_tot = sum(int(bool(r.get("pass1"))) for r in sub_recs)
            s3_tot = sum(int(bool(r.get("success3", r.get("pass1")))) for r in sub_recs)
            sub_m["overall_pass1"] = f"{p1_tot}/{len(sub_recs)} ({100.0*p1_tot/max(1,len(sub_recs)):.1f}%)"
            sub_m["overall_success3"] = f"{s3_tot}/{len(sub_recs)} ({100.0*s3_tot/max(1,len(sub_recs)):.1f}%)"
            macro[subset_name] = sub_m

        by_arm[arm] = {"per_task": per_task, "macro": macro}
    return by_arm


def main() -> None:
    ds = make_pillarA_datasets(seed=20261229)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v5_dir = ROOT / "neumann_net" / "v5"
    out_dir = ROOT / "results" / "v5_pillarA"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reference Ceilings: A4 (Analytical RASP/Tracr StdTrans) and B2 (Compiled NeumannNet)
    refs: Dict[str, Any] = {"A4_ref_stdtrans": {}, "B2_compiled_neumann": {}}
    for task in TASKS:
        ex = ds[task].get("extra")
        ev_a4 = evaluate_core_on_task(build_A4_reference_stdtrans(task, ex), task, ds, dev)
        ev_b2 = evaluate_core_on_task(build_B2_compiled_neumann(task, ex), task, ds, dev)
        ev_a4["ok"] = True; ev_b2["ok"] = True
        refs["A4_ref_stdtrans"][task] = ev_a4
        refs["B2_compiled_neumann"][task] = ev_b2

    ref_macro: Dict[str, Any] = {}
    for rname in ("A4_ref_stdtrans", "B2_compiled_neumann"):
        ref_macro[rname] = {}
        for sname, tsub in (("T1_to_T6_wsp_core", TASKS[:6]), ("T1_to_T7_all_incl_recall", TASKS)):
            ref_macro[rname][sname] = {
                mode: round(sum(ood_score_of_eval(refs[rname][t], t, mode) for t in tsub) / len(tsub), 4)
                for mode in VALID_COMPUTE_MODES
            }

    # 2. Evaluate Family 1 (Gemini Neon XHigh blind trials) if raw programs JSON exists
    neon_summary = None
    neon_raw_p = v5_dir / "pillarA_neon_raw_programs.json"
    if neon_raw_p.is_file():
        raw_neon = json.loads(neon_raw_p.read_text(encoding="utf-8"))
        neon_recs: List[Dict[str, Any]] = []
        for rec in raw_neon["records"]:
            arm, task, tr = rec["arm"], rec["task"], int(rec["trial"])
            code1 = rec["code_round1"]
            ev1 = exec_and_eval_agent_code(code1, arm, task, ds, dev)
            id1 = id_score_of_eval(ev1, "fp32")
            pass1 = bool(ev1.get("ok") and id1 >= 0.98)
            code_best = rec.get("code_best", code1)
            ev_best = ev1 if code_best == code1 else exec_and_eval_agent_code(code_best, arm, task, ds, dev)
            id_best = id_score_of_eval(ev_best, "fp32")
            succ3 = bool(pass1 or (ev_best.get("ok") and id_best >= 0.98))
            neon_recs.append({
                "arm": arm, "task": task, "trial": tr,
                "pass1": pass1, "success3": succ3,
                "rounds_used": int(rec.get("rounds_used", 1)),
                "eval_round1": ev1, "eval_best": ev_best,
                "code_round1": code1, "code_best": code_best,
            })
        neon_summary = {
            "agent": raw_neon.get("agent", "Gemini Neon (XHigh)"),
            "n_records": len(neon_recs),
            "round1_pass1_summary": summarize_agent_records(neon_recs, use_field="eval_round1"),
            "best_success3_summary": summarize_agent_records(neon_recs, use_field="eval_best"),
            "records_eval_only": [
                {k: v for k, v in r.items() if not k.startswith("code_")} for r in neon_recs
            ],
        }
        (out_dir / "pillarA_neon_evaluated.json").write_text(json.dumps(neon_summary, indent=2), encoding="utf-8")

    # 3. Aggregate Family 2 (Qwen3.5-9B local offline blind trials) if present
    qwen_summary = None
    qwen_p = v5_dir / "pillarA_qwen9b_raw_and_eval.json"
    if qwen_p.is_file():
        raw_q = json.loads(qwen_p.read_text(encoding="utf-8"))
        q_recs = raw_q.get("records", [])
        if q_recs:
            qwen_summary = {
                "agent": raw_q.get("agent", "qwen3.5:9b"),
                "n_records": len(q_recs),
                "round1_pass1_summary": summarize_agent_records(q_recs, use_field="eval_round1"),
                "best_success3_summary": summarize_agent_records(q_recs, use_field="eval_best"),
            }

    master = {
        "schema": "neumann_v5_pillarA_master_v1",
        "reference_ceilings": refs,
        "reference_macro": ref_macro,
        "family1_gemini_neon_xhigh": neon_summary,
        "family2_qwen35_9b": qwen_summary,
    }
    out_p = out_dir / "pillarA_master_results.json"
    out_p.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"[PILLAR A MASTER SAVED] {out_p}", flush=True)
    print("REF MACRO T1..T6:", json.dumps(ref_macro["A4_ref_stdtrans"]["T1_to_T6_wsp_core"]), "vs B2:", json.dumps(ref_macro["B2_compiled_neumann"]["T1_to_T6_wsp_core"]))
    if neon_summary:
        for arm in ("A2", "A3", "B1"):
            if arm in neon_summary["best_success3_summary"]:
                m6 = neon_summary["best_success3_summary"][arm]["macro"]["T1_to_T6_wsp_core"]
                print(f"NEON {arm} (T1..T6): Pass@1={m6['overall_pass1']} Succ@3={m6['overall_success3']} | FP32={m6['fp32']['macro_ood_mean']} BF16={m6['native_bf16']['macro_ood_mean']} W8pc={m6['w8_pc']['macro_ood_mean']} W8A8={m6['w8a8']['macro_ood_mean']}")
    if qwen_summary:
        for arm in ("A2", "A3", "B1"):
            if arm in qwen_summary["best_success3_summary"]:
                m6 = qwen_summary["best_success3_summary"][arm]["macro"]["T1_to_T6_wsp_core"]
                print(f"QWEN9B {arm} (T1..T6): Pass@1={m6['overall_pass1']} Succ@3={m6['overall_success3']} | FP32={m6['fp32']['macro_ood_mean']} W8A8={m6['w8a8']['macro_ood_mean']}")


if __name__ == "__main__":
    main()
