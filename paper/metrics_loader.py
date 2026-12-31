# -*- coding: utf-8 -*-
"""Single-Source-of-Truth Verified JSON Metrics Loader for NeumannNet v5.4 / v6.0 / v6.1 Closure.

Every quantitative value entering `fig16_v61_sota_and_cross_backbone.{png,svg}`,
`neumann_net/v6_1/NEUMANN_V61_FINAL_REPORT.md`, and `paper/NeumannNet_WSP_Manuscript.docx`
MUST come exclusively from `_req()` calls or trace-verified helpers in this module.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def _load(rel: str, results_dir: Optional[Path] = None) -> Dict[str, Any]:
    base = results_dir or RESULTS_DIR
    p = base / rel
    if not p.is_file():
        raise FileNotFoundError(f"Required verified result JSON missing: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _req(obj: Any, *keys: Any) -> Any:
    cur = obj
    trail: List[str] = []
    for k in keys:
        trail.append(str(k))
        if isinstance(cur, dict):
            if k not in cur:
                raise KeyError(f"Missing required key path: {' -> '.join(trail)}")
            cur = cur[k]
        elif isinstance(cur, (list, tuple)):
            cur = cur[int(k)]
        else:
            raise TypeError(f"Cannot descend into {type(cur)} at {' -> '.join(trail)}")
    return cur


def exact_mcnemar_2sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value from discordant pair counts (b, c)."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return min(1.0, 2.0 * tail)


def wilson_ci_95(hits: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def load_all_verified_results(
    require_final_v61: bool = True,
    require_audit_closure: bool = True,
    results_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    base = results_dir or RESULTS_DIR
    data: Dict[str, Any] = {
        "pillarA": _load("v5_pillarA/pillarA_master_results.json", base),
        "pillarA_9b_wl": _load("v5_pillarA/pillarA_qwen9b_reeval_whitelist.json", base),
        "v5_sealed": _load("colab_v5_qwen4b/neumann_v5_sealed_test_results.json", base),
        "v5_supp": _load("colab_v5_qwen4b/neumann_v5_gate2_supplement.json", base),
        "v5_m2": _load("colab_v5_qwen4b/m2_hamming_unit_test.json", base),
        "v6_sealed": _load("colab_v6_qwen4b/neumann_v6_sealed_test_results.json", base),
        "v6_r3": _load("colab_v6_qwen4b/r3_patch/neumann_v6_r3_patch_results.json", base),
        "exp1_v2": _load("v6_1/exp1_rg_oslw_v2/exp1_rg_oslw_v2_results.json", base),
        "exp2a": _load("v6_1/exp2a_editing_sota/exp2a_editing_sota_results.json", base),
        "exp3": _load("v6_1/exp3_llama8b/exp3_llama31_8b_results.json", base),
    }
    if require_final_v61:
        data["exp2b_legacy"] = _load("v6_1/exp2b_reasoning_sota/exp2b_reasoning_sota_results.json", base)
        data["exp3_l0"] = _load("v6_1/exp3_llama8b/exp3_llama8b_rg_oslw_l0_patch.json", base)
    else:
        p_e2b = base / "v6_1/exp2b_reasoning_sota/exp2b_reasoning_sota_results.json"
        p_e3l0 = base / "v6_1/exp3_llama8b/exp3_llama8b_rg_oslw_l0_patch.json"
        data["exp2b_legacy"] = json.loads(p_e2b.read_text(encoding="utf-8")) if p_e2b.is_file() else None
        data["exp3_l0"] = json.loads(p_e3l0.read_text(encoding="utf-8")) if p_e3l0.is_file() else None

    # Audit-closure zero-contamination & independently verified artifacts (closes B01, B02, M02, M03, M04, M06, M07)
    closure_specs = {
        "closure_qwen4b": "v6_1/audit_closure/audit_closure_part1_qwen4b.json",
        "closure_llama8b": "v6_1/audit_closure/audit_closure_part1_llama8b.json",
        "exp2b": "v6_1/exp2b_closure_verified/exp2b_closure_verified_results.json",
    }
    for key, rel in closure_specs.items():
        fp = base / rel
        if require_audit_closure:
            data[key] = _load(rel, base)
        else:
            data[key] = json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else None
    return data


def mean_std(vals: List[float]) -> Dict[str, float]:
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": m, "std": sd}


def _dict_mean_acc(d: Dict[str, Any]) -> float:
    hits, tot = 0, 0
    for v in d.values():
        h_s, n_s = str(v["hits"]).split("/")
        hits += int(h_s)
        tot += int(n_s)
    return hits / max(1, tot)


def summarize_v6_3seed(v6: Dict[str, Any]) -> Dict[str, Any]:
    seeds = [v6["per_seed_results"][f"seed_{s}"] for s in (0, 1, 2)]
    out: Dict[str, Any] = {}
    for prec in ("fp32", "native_bf16", "w8_pc", "w8_pt", "w8a8"):
        sub_seeds = [sd for sd in seeds if prec in sd["by_precision"]]
        cf500 = {k: mean_std([_req(sd, "by_precision", prec, "counterfact", "by_scale", "M_500", k) for sd in sub_seeds]) for k in ("ES", "PS", "NS", "S")}
        cf2000 = {k: mean_std([_req(sd, "by_precision", prec, "counterfact", "by_scale", "M_2000", k) for sd in sub_seeds]) for k in ("ES", "PS", "NS", "S")}
        cf500["compile_ms"] = mean_std([_req(sd, "by_precision", prec, "counterfact", "by_scale", "M_500", "compile_info", "compile_ms") for sd in sub_seeds])
        cf2000["compile_ms"] = mean_std([_req(sd, "by_precision", prec, "counterfact", "by_scale", "M_2000", "compile_info", "compile_ms") for sd in sub_seeds])
        ch_4000 = mean_std([_dict_mean_acc(_req(sd, "by_precision", prec, "chomsky", "sealed_4000_L5_L256")) for sd in sub_seeds])
        ch_ext = mean_std([_dict_mean_acc(_req(sd, "by_precision", prec, "chomsky", "ext_400_L512_L1024")) for sd in sub_seeds])
        ar_500 = mean_std([_dict_mean_acc(_req(sd, "by_precision", prec, "arith", "sealed_500_8_to_128d")) for sd in sub_seeds])
        ar_ext = mean_std([_dict_mean_acc(_req(sd, "by_precision", prec, "arith", "ext_50_256d_512d")) for sd in sub_seeds])
        ms_256 = mean_std([_req(sd, "by_precision", prec, "chomsky", "mean_ms_L256") for sd in sub_seeds])
        ms_1024 = mean_std([_req(sd, "by_precision", prec, "chomsky", "mean_ms_L512_L1024") for sd in sub_seeds])
        out[prec] = {
            "n_seeds": len(sub_seeds),
            "cf500": cf500, "cf2000": cf2000,
            "ch_4000": ch_4000, "ch_ext_400": ch_ext,
            "ar_500": ar_500, "ar_ext_50": ar_ext,
            "ms_L256": ms_256, "ms_L512_1024": ms_1024,
        }
    lat_seeds = [sd for sd in seeds if "same_gpu_latency_v54_vs_v60" in sd]
    ret_seeds = [sd for sd in seeds if "retention_all_slots_mounted" in sd]
    out["lat_n_seeds"] = len(lat_seeds)
    out["ret_n_seeds"] = len(ret_seeds)
    out["lat_bf16_v60_ms"] = mean_std([_req(sd, "same_gpu_latency_v54_vs_v60", "v60_dyadic_log2T_native_bf16_ms") for sd in lat_seeds])
    out["lat_bf16_v54_ms"] = mean_std([_req(sd, "same_gpu_latency_v54_vs_v60", "v54_linear_T300_native_bf16_ms") for sd in lat_seeds])
    out["lat_w8_v60_ms"] = mean_std([_req(sd, "same_gpu_latency_v54_vs_v60", "v60_dyadic_log2T_w8a8_ms") for sd in lat_seeds])
    out["lat_w8_v54_ms"] = mean_std([_req(sd, "same_gpu_latency_v54_vs_v60", "v54_linear_T300_w8a8_ms") for sd in lat_seeds])
    out["delta_wt103"] = mean_std([_req(sd, "retention_all_slots_mounted", "delta_wt103_ppl") for sd in ret_seeds])
    out["delta_fw"] = mean_std([_req(sd, "retention_all_slots_mounted", "delta_fineweb_ppl") for sd in ret_seeds])
    out["delta_arc"] = mean_std([_req(sd, "retention_all_slots_mounted", "delta_arc") for sd in ret_seeds])
    out["delta_boolq"] = mean_std([_req(sd, "retention_all_slots_mounted", "delta_boolq") for sd in ret_seeds])
    out["delta_mmlu"] = mean_std([_req(sd, "retention_all_slots_mounted", "delta_mmlu") for sd in ret_seeds])
    return out


def summarize_untouched_sota_mquake(results_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Compute exact identical-denominator untouched MQuAKE scores on Qwen3-4B.

    Uses the strictly entity-disjoint holdout `mq_2h_disj179` (`n=179` full, `n=112` locked common cond)
    and `mq_3h_disjoint202` (`n=202` full, `n=64` locked common cond) across ALL Exp-2A SOTA traces
    (`wise`, `memit`, `mello`, `alphaedit`) and the untouched NeumannNet v6.1 trace (`base`, `oslw`, `rg`).
    """
    base = results_dir or RESULTS_DIR
    ac = _load("v6_1/audit_closure/audit_closure_part1_qwen4b.json", base)
    u2_ids = set(int(x) for x in _req(ac, "untouched_split_meta", "untouched_2h_case_ids"))

    cm_path = base / "v6_1/audit_closure/traces/mquake_common_mask_qwen4b.jsonl"
    cm_rows = [json.loads(l) for l in cm_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cond_ids = {
        "2hop_untouched_179": {int(r["case_id"]) for r in cm_rows if r["split"] == "2hop_untouched_179" and r["common_cond_eligible"]},
        "3hop_disjoint_202": {int(r["case_id"]) for r in cm_rows if r["split"] == "3hop_disjoint_202" and r["common_cond_eligible"]},
    }
    full_ids = {
        "2hop_untouched_179": u2_ids,
        "3hop_disjoint_202": {int(r["case_id"]) for r in cm_rows if r["split"] == "3hop_disjoint_202"},
    }

    # Load untouched NeumannNet trace (base, oslw_bf16, oslw_w8, rg_bf16, rg_w8)
    nn_path = base / "v6_1/audit_closure/traces/mquake_untouched_qwen4b_trace.jsonl"
    nn_rows = [json.loads(l) for l in nn_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    nn_map: Dict[Tuple[str, int], Dict[str, Any]] = {(r["split"], int(r["case_id"])): r for r in nn_rows}

    def _pack(ok_map: Dict[int, bool], id_set: set[int]) -> Dict[str, Any]:
        n = len(id_set)
        hits = sum(1 for cid in id_set if ok_map[cid])
        return {"n": n, "hits": f"{hits}/{n}", "hits_int": hits, "acc": round(hits / max(1, n), 4), "wilson_95": list(wilson_ci_95(hits, n))}

    out: Dict[str, Any] = {
        "denominators": {
            "2hop_untouched_179": {"full": len(full_ids["2hop_untouched_179"]), "common_cond": len(cond_ids["2hop_untouched_179"])},
            "3hop_disjoint_202": {"full": len(full_ids["3hop_disjoint_202"]), "common_cond": len(cond_ids["3hop_disjoint_202"])},
        },
        "methods": {},
        "paired_mcnemar_w8": {},
    }

    # Extract NeumannNet arms
    for arm_name, key in (
        ("base", "base_ok"),
        ("oslw_bf16", "oslw_bf16_ok"),
        ("oslw_w8", "oslw_w8_ok"),
        ("rg_bf16", "rg_bf16_ok"),
        ("rg_w8", "rg_w8_ok"),
    ):
        out["methods"][arm_name] = {}
        for sp in ("2hop_untouched_179", "3hop_disjoint_202"):
            ok_m = {cid: bool(nn_map[(sp, cid)][key]) for cid in full_ids[sp]}
            out["methods"][arm_name][sp] = {
                "full": _pack(ok_m, full_ids[sp]),
                "common_cond": _pack(ok_m, cond_ids[sp]),
            }

    # Extract Exp-2A SOTA traces on the exact same IDs
    tdir = base / "v6_1/exp2a_editing_sota/traces"
    sp_to_fn = {
        "2hop_untouched_179": "2hop_full240",
        "3hop_disjoint_202": "3hop_disjoint202",
    }
    sota_maps: Dict[Tuple[str, str, str], Dict[int, bool]] = {}
    for method in ("wise", "memit", "mello", "alphaedit"):
        for prec in ("bf16", "w8"):
            mkey = f"{method}_{prec}"
            out["methods"][mkey] = {}
            for sp, fn_sp in sp_to_fn.items():
                fp = tdir / f"{method}_mquake_{fn_sp}_{prec}.jsonl"
                rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
                ok_m = {int(r["case_id"]): bool(r["passed"]) for r in rows if int(r["case_id"]) in full_ids[sp]}
                assert len(ok_m) == len(full_ids[sp]), f"Missing IDs in {fp.name}: {len(ok_m)} != {len(full_ids[sp])}"
                sota_maps[(method, prec, sp)] = ok_m
                out["methods"][mkey][sp] = {
                    "full": _pack(ok_m, full_ids[sp]),
                    "common_cond": _pack(ok_m, cond_ids[sp]),
                }

    # Exact paired McNemar tests: RG-OSLW v2 (W8) vs AlphaEdit (W8) & vs Base on untouched common pools
    for sp in ("2hop_untouched_179", "3hop_disjoint_202"):
        rg_m = {cid: bool(nn_map[(sp, cid)]["rg_w8_ok"]) for cid in full_ids[sp]}
        ae_m = sota_maps[("alphaedit", "w8", sp)]
        bs_m = {cid: bool(nn_map[(sp, cid)]["base_ok"]) for cid in full_ids[sp]}
        out["paired_mcnemar_w8"][sp] = {}
        for pool_name, id_set in (("full", full_ids[sp]), ("common_cond", cond_ids[sp])):
            for ref_name, ref_m in (("alphaedit_w8", ae_m), ("base", bs_m)):
                b = sum(1 for cid in id_set if rg_m[cid] and not ref_m[cid])
                c = sum(1 for cid in id_set if (not rg_m[cid]) and ref_m[cid])
                out["paired_mcnemar_w8"][sp][f"rg_w8_vs_{ref_name}_{pool_name}"] = {
                    "b": b, "c": c, "p": exact_mcnemar_2sided(b, c)
                }
    return out


if __name__ == "__main__":
    d = load_all_verified_results(require_final_v61=True, require_audit_closure=False)
    v6s = summarize_v6_3seed(d["v6_sealed"])
    print("=== v6.0 3-SEED VERIFIED SUMMARY (Qwen3-4B) ===")
    for prec in ("fp32", "native_bf16", "w8a8"):
        p = v6s[prec]
        print(
            f"  [{prec:11s}] Ch4000={p['ch_4000']['mean']*100:.2f}% Ext1024={p['ch_ext_400']['mean']*100:.2f}% "
            f"Ar512d={p['ar_ext_50']['mean']*100:.2f}% | CF500 S={p['cf500']['S']['mean']*100:.2f}±{p['cf500']['S']['std']*100:.2f}% "
            f"| CF2000 S={p['cf2000']['S']['mean']*100:.2f}±{p['cf2000']['S']['std']*100:.2f}% "
            f"(L4 {p['cf2000']['compile_ms']['mean']:.3f}ms)"
        )
    if d.get("closure_qwen4b") is not None:
        mq = summarize_untouched_sota_mquake()
        print("\n=== UNTOUCHED ZERO-CONTAMINATION COMMON-MASK MQUAKE (Qwen3-4B, W8) ===")
        print("  Denominators:", mq["denominators"])
        for arm in ("base", "wise_w8", "memit_w8", "mello_w8", "alphaedit_w8", "oslw_w8", "rg_w8"):
            m2 = mq["methods"][arm]["2hop_untouched_179"]
            m3 = mq["methods"][arm]["3hop_disjoint_202"]
            print(
                f"  {arm:14s}: 2h Full={m2['full']['hits']:7s} ({m2['full']['acc']*100:5.2f}%) Cond={m2['common_cond']['hits']:7s} ({m2['common_cond']['acc']*100:5.2f}%) | "
                f"3h Full={m3['full']['hits']:7s} ({m3['full']['acc']*100:5.2f}%) Cond={m3['common_cond']['hits']:7s} ({m3['common_cond']['acc']*100:5.2f}%)"
            )
        print("  Paired McNemar (RG W8 vs AlphaEdit W8):")
        for sp, dct in mq["paired_mcnemar_w8"].items():
            for k, v in dct.items():
                if "alphaedit" in k:
                    print(f"    {sp} {k}: b={v['b']}, c={v['c']}, p={v['p']:.3e}")
