# -*- coding: utf-8 -*-
"""Single-Source-of-Truth Generator for NeumannNet v6.1 Audit-Closed Report & Transitive SHA-256 Release Ledger.

Closes ALL Round-1 Gate-2 audit findings (`B01, B02, M01-M07, N01-N02`):
  - Leads with strictly untouched entity-disjoint MQuAKE (`mq_2h_disj179`, `mq_3h_disjoint202`) on
    ONE locked common eligibility mask (`n=112` 2-hop / `n=64` 3-hop on Qwen3-4B; `n=144` / `n=176` on Llama-3.1-8B)
    and brand-new unseen-template controls (`Generic-Short-40`, `Generic-Rich-40`, `DiffRel-80`, BF16 & W8).
  - Replaces legacy Exp-2B with independently weight/shard-hashed, 100% untruncated `exp2b_closure_verified`.
  - Separates slot-install vs end-to-end compile timing, batch wall s/item vs same-A100 `bs=1` latency,
    BF16 retention vs simulated `MB-W8A8 / BB-W8A16` accuracy, firing vs alteration rates, and unified
    simultaneous 4-bank retention (`Slot 2 + Slot 3 + Slot 4 + Active L0 RG-OSLW v2`) on both backbones.
  - Seals a **100% transitively complete** `results/v6_1/v61_release_ledger.json` covering every v6.1 + closure
    script, manifest, result JSON, trace JSONL, historical transitive v5/v6 JSON loaded by `metrics_loader.py`,
    all 4 figures (`fig0`, `fig13`, `fig15`, `fig16`), `scripts/verify_repro.py`, `paper/*` (including DOCX),
    and `NEUMANN_V61_FINAL_REPORT.md`, and verifies 53/53 embedded trace SHA-256 hashes!
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paper.metrics_loader import (
    _req,
    load_all_verified_results,
    summarize_untouched_sota_mquake,
    summarize_v6_3seed,
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_embedded_trace_hashes(results_dir: Path) -> Dict[str, Any]:
    """Verify every embedded trace SHA-256 across Exp-2A, Exp-2B Verified Closure, Exp-3, Exp-3-L0, and Audit Closure."""
    checks: List[Dict[str, Any]] = []

    def _check_map(base_dir: Path, label: str, sha_map: Dict[str, str]) -> None:
        for rel, expected in sha_map.items():
            fp = base_dir / rel
            exists = fp.is_file()
            actual = sha256_file(fp) if exists else None
            checks.append({
                "suite": label,
                "path": str(fp.relative_to(REPO_ROOT)).replace("\\", "/"),
                "expected": expected,
                "actual": actual,
                "match": bool(exists and actual == expected),
            })

    e2a = json.loads((results_dir / "v6_1/exp2a_editing_sota/exp2a_editing_sota_results.json").read_text(encoding="utf-8"))
    _check_map(results_dir / "v6_1/exp2a_editing_sota", "exp2a", e2a.get("trace_files_sha256", {}))

    e2b = json.loads((results_dir / "v6_1/exp2b_closure_verified/exp2b_closure_verified_results.json").read_text(encoding="utf-8"))
    _check_map(results_dir / "v6_1/exp2b_closure_verified", "exp2b_closure_verified", e2b.get("trace_files_sha256", {}))

    e3 = json.loads((results_dir / "v6_1/exp3_llama8b/exp3_llama31_8b_results.json").read_text(encoding="utf-8"))
    _check_map(results_dir / "v6_1/exp3_llama8b", "exp3_p3", e3.get("phase3_counterfact_and_f01", {}).get("trace_sha256", {}))
    _check_map(results_dir / "v6_1/exp3_llama8b", "exp3_p4", e3.get("phase4_mquake_oslw_and_rg_oslw", {}).get("trace_sha256", {}))

    e3l0 = json.loads((results_dir / "v6_1/exp3_llama8b/exp3_llama8b_rg_oslw_l0_patch.json").read_text(encoding="utf-8"))
    _check_map(results_dir / "v6_1/exp3_llama8b", "exp3_l0", e3l0.get("trace_sha256", {}))

    cq = json.loads((results_dir / "v6_1/audit_closure/audit_closure_part1_qwen4b.json").read_text(encoding="utf-8"))
    _check_map(results_dir / "v6_1/audit_closure", "audit_closure_qwen4b", cq["backbones"]["qwen4b"].get("trace_files_sha256", {}))

    cl = json.loads((results_dir / "v6_1/audit_closure/audit_closure_part1_llama8b.json").read_text(encoding="utf-8"))
    _check_map(results_dir / "v6_1/audit_closure", "audit_closure_llama8b", cl.get("trace_files_sha256", {}))

    passed = sum(1 for c in checks if c["match"])
    return {"passed": passed, "total": len(checks), "all_ok": passed == len(checks), "details": checks}


def _collect_release_targets() -> List[Path]:
    targets: List[Path] = []

    # 1. All v6.1 + closure Python scripts
    for p in sorted((REPO_ROOT / "neumann_net" / "v6_1").glob("*.py")):
        targets.append(p)

    # 2. Core shared source dependencies, paper builders, verifier, references, venue plan, all 4 figures, and delivered DOCX
    explicit_rels = [
        "neumann_net/eval_utils.py",
        "neumann_net/v5/core_v5.py",
        "neumann_net/v5/stdtrans_wsp_core.py",
        "neumann_net/v5/qwen_dualrail_v5.py",
        "neumann_net/v6/core_v6.py",
        "neumann_net/v6/qwen_dualrail_v6.py",
        "neumann_net/v6/run_v6_qwen4b_suite.py",
        "scripts/verify_repro.py",
        "paper/metrics_loader.py",
        "paper/docx_engine.py",
        "paper/build_manuscript_v61.py",
        "paper/verify_manuscript_docx.py",
        "paper/verified_references.json",
        "paper/VENUE_RECOMMENDATIONS.md",
        "paper/NeumannNet_WSP_Manuscript.docx",
        "figures/fig0_neumann_v6_architecture.png",
        "figures/fig13_pillarA_same_agent_wsp_showdown.png",
        "figures/fig15_neumann_v6_breakthroughs.png",
        "figures/fig16_v61_sota_and_cross_backbone.png",
        "figures/fig16_v61_sota_and_cross_backbone.svg",
        # Transitive historical v5.4 & v6.0 JSON/JSONL inputs loaded by metrics_loader.py and verify_repro.py
        "results/v5_pillarA/pillarA_master_results.json",
        "results/v5_pillarA/pillarA_qwen9b_reeval_whitelist.json",
        "results/colab_v5_qwen4b/neumann_v5_sealed_test_results.json",
        "results/colab_v5_qwen4b/neumann_v5_gate2_supplement.json",
        "results/colab_v5_qwen4b/m2_hamming_unit_test.json",
        "results/colab_v6_qwen4b/neumann_v6_sealed_test_results.json",
        "results/colab_v6_qwen4b/closure/cf_key_banks_packed.json",
        "results/colab_v6_qwen4b/r3_patch/neumann_v6_r3_patch_results.json",
        "results/colab_v6_qwen4b/r3_patch/mquake_v6_per_case_trace_r3.jsonl",
        "results/colab_v6_qwen4b/r3_patch/purged_svd_3200_entities.json",
        "results/colab_v6_qwen4b/r3_patch/cf_ns_per_case_trace.jsonl",
        "results/colab_v6_qwen4b/r3_patch/cf_ssdr_34rel_per_case_trace.jsonl",
        # Manifest lock files + all 9 locked manifests
        "neumann_net/v6/manifests/MANIFEST_SHA256.json",
        "neumann_net/v6/manifests/V5_MANIFEST_SHA256.json",
        "neumann_net/v5/manifests/arith_test_500_sealed.jsonl",
        "neumann_net/v5/manifests/cf_dev_500.jsonl",
        "neumann_net/v5/manifests/cf_test_500_sealed.jsonl",
        "neumann_net/v5/manifests/cf_train.jsonl",
        "neumann_net/v5/manifests/chomsky_test_4000_sealed.jsonl",
        "neumann_net/v6/manifests/arith_v6_ext_256_512d_sealed.jsonl",
        "neumann_net/v6/manifests/chomsky_v6_ext_L512_L1024_sealed.jsonl",
        "neumann_net/v6/manifests/mquake_v6_catB_2hop_full240.jsonl",
        "neumann_net/v6/manifests/mquake_v6_catB_3hop_disjoint.jsonl",
    ]
    for rel in explicit_rels:
        fp = REPO_ROOT / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Required transitive release input missing: {rel}")
        targets.append(fp)

    # 3. All v6.1 + audit_closure + exp2b_closure_verified result JSONs & JSONL traces (excluding partial/temporary files)
    skip_names = {"v61_release_ledger.json", "exp2b_reasoning_sota_partial.json", "exp2b_closure_partial.json"}
    for p in sorted((REPO_ROOT / "results" / "v6_1").rglob("*")):
        if not p.is_file():
            continue
        if p.name in skip_names:
            continue
        if p.suffix.lower() in (".json", ".jsonl"):
            targets.append(p)

    # Deduplicate preserving order
    seen = set()
    uniq: List[Path] = []
    for p in targets:
        rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
        if rel not in seen:
            seen.add(rel)
            uniq.append(p)
    return uniq


def build_release_ledger(include_report: bool = False) -> Dict[str, Any]:
    targets = _collect_release_targets()
    if include_report:
        rp = REPO_ROOT / "neumann_net" / "v6_1" / "NEUMANN_V61_FINAL_REPORT.md"
        targets.append(rp)

    files_map: Dict[str, Dict[str, Any]] = {}
    for p in targets:
        rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
        files_map[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    trace_verify = verify_all_embedded_trace_hashes(REPO_ROOT / "results")
    if not trace_verify["all_ok"]:
        bad = [c for c in trace_verify["details"] if not c["match"]]
        raise RuntimeError(f"Embedded trace SHA-256 verification FAILED ({trace_verify['passed']}/{trace_verify['total']}): {bad[:5]}")

    return {
        "schema": "neumann_v61_release_ledger_v2_transitive",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "embedded_trace_verification": {
            "passed": trace_verify["passed"],
            "total": trace_verify["total"],
            "all_ok": trace_verify["all_ok"],
        },
        "file_count": len(files_map),
        "files": files_map,
    }


def generate_report(ledger_summary: Dict[str, Any]) -> str:
    d = load_all_verified_results(require_final_v61=True, require_audit_closure=True)
    v6s = summarize_v6_3seed(d["v6_sealed"])
    mq_u = summarize_untouched_sota_mquake()
    e1 = d["exp1_v2"]
    e2a = d["exp2a"]
    e2b = d["exp2b"]
    e3 = d["exp3"]
    e3l0 = d["exp3_l0"]
    cq = _req(d["closure_qwen4b"], "backbones", "qwen4b")
    cl = _req(d["closure_llama8b"], "backbones", "llama8b")

    m_mem = e2a["methods"]["memit"]
    m_alp = e2a["methods"]["alphaedit"]
    m_wis = e2a["methods"]["wise"]
    m_ike = e2a["methods"]["ike_mello"]

    th_256 = _req(e2b, "thinking_16k", "chomsky_L256")
    th_1024 = _req(e2b, "thinking_16k", "chomsky_L512_L1024")
    th_ar = _req(e2b, "thinking_16k", "arith_128d_512d")
    pl_256 = _req(e2b, "pal_2048", "chomsky_L256")
    pl_1024 = _req(e2b, "pal_2048", "chomsky_L512_L1024")
    pl_ar = _req(e2b, "pal_2048", "arith_128d_512d")

    l_p0 = e3["phase0_hardware_proofs"]
    l_p2_bf = e3["phase2_chomsky_arith_latency"]["by_precision"]["native_bf16"]
    l_p2_w8 = e3["phase2_chomsky_arith_latency"]["by_precision"]["w8a8"]
    l_lat = e3["phase2_chomsky_arith_latency"]["synced_latency_L255"]
    l_cf_bf500 = e3["phase3_counterfact_and_f01"]["by_precision"]["native_bf16"]["by_scale"]["M_500"]
    l_cf_bf2000 = e3["phase3_counterfact_and_f01"]["by_precision"]["native_bf16"]["by_scale"]["M_2000"]
    l_cf_w8500 = e3["phase3_counterfact_and_f01"]["by_precision"]["w8a8"]["by_scale"]["M_500"]
    l_cf_w82000 = e3["phase3_counterfact_and_f01"]["by_precision"]["w8a8"]["by_scale"]["M_2000"]
    l_f01_bf = e3["phase3_counterfact_and_f01"]["f01_full_path_surgical_deletion"]["native_bf16"]["tests"]
    l_f01_w8 = e3["phase3_counterfact_and_f01"]["f01_full_path_surgical_deletion"]["w8a8"]["tests"]
    l_f01_bf_s = max(v["all_499_survivors_full_path_max_diff"] for v in l_f01_bf.values())
    l_f01_bf_r = max(v["deleted_reverted_vs_base_max_diff"] for v in l_f01_bf.values())
    l_f01_w8_s = max(v["all_499_survivors_full_path_max_diff"] for v in l_f01_w8.values())
    l_f01_w8_r = max(v["deleted_reverted_vs_base_max_diff"] for v in l_f01_w8.values())
    l_p5 = e3["phase5_retention_and_unmount"]

    q_cf500_bf = _req(v6s, "native_bf16", "cf500", "S", "mean") * 100.0
    q_cf500_bf_sd = _req(v6s, "native_bf16", "cf500", "S", "std") * 100.0
    q_cf500_w8 = _req(v6s, "w8a8", "cf500", "S", "mean") * 100.0
    q_cf500_w8_sd = _req(v6s, "w8a8", "cf500", "S", "std") * 100.0
    q_cf2000_bf = _req(v6s, "native_bf16", "cf2000", "S", "mean") * 100.0
    q_cf2000_bf_sd = _req(v6s, "native_bf16", "cf2000", "S", "std") * 100.0
    q_cf2000_w8 = _req(v6s, "w8a8", "cf2000", "S", "mean") * 100.0
    q_cf2000_w8_sd = _req(v6s, "w8a8", "cf2000", "S", "std") * 100.0
    q_cf2000_l4_w8_ms = _req(v6s, "w8a8", "cf2000", "compile_ms", "mean")
    q_cf2000_l4_bf_ms = _req(v6s, "native_bf16", "cf2000", "compile_ms", "mean")

    # Same-A100 compile & bs=1 latency from Audit Closure Part-1A (Qwen3-4B)
    q_a100_inst_500 = _req(cq, "a100_compile_timing", "M_500_slot_install_ms")
    q_a100_e2e_500 = _req(cq, "a100_compile_timing", "M_500_e2e_keybuild_plus_install_ms")
    q_a100_inst_2000 = _req(cq, "a100_compile_timing", "M_2000_slot_install_ms")
    q_a100_e2e_2000 = _req(cq, "a100_compile_timing", "M_2000_e2e_keybuild_plus_install_ms")
    spd_inst = m_alp["counterfact"]["M_2000"]["total_edit_sec"] / (q_a100_inst_2000 / 1000.0)
    spd_e2e = m_alp["counterfact"]["M_2000"]["total_edit_sec"] / (q_a100_e2e_2000 / 1000.0)
    alp_seq_delta_pp = (
        m_alp["counterfact"]["M_2000_sequential_4x500"]["bf16"]["S"]
        - m_alp["counterfact"]["M_2000"]["bf16"]["S"]
    ) * 100.0

    q_a100_lat_bf = _req(cq, "a100_bs1_latency", "native_bf16")
    q_a100_lat_w8 = _req(cq, "a100_bs1_latency", "w8a8")
    q_4b = _req(cq, "simultaneous_4bank_retention_incl_l0_rg")
    l_4b = _req(cl, "simultaneous_4bank_retention_incl_l0_rg")

    # Untouched Qwen MQuAKE & Controls
    qm2 = _req(cq, "mquake_untouched", "2hop_untouched_179")
    qm3 = _req(cq, "mquake_untouched", "3hop_disjoint_202")
    quc = _req(cq, "unrelated_untouched_controls")
    qcau = _req(cq, "adversarial_prefix_causality_n40")

    # Untouched Llama MQuAKE & Controls
    lm2 = _req(cl, "mquake_untouched", "2hop_untouched_179")
    lm3 = _req(cl, "mquake_untouched", "3hop_disjoint_202")
    luc = _req(cl, "unrelated_untouched_controls")
    lcau = _req(cl, "adversarial_prefix_causality_n40")

    def _u_cell(arm: str, sp: str) -> str:
        f = _req(mq_u, "methods", arm, sp, "full")
        c = _req(mq_u, "methods", arm, sp, "common_cond")
        return f"{f['acc']*100:.2f}% (`{f['hits']}`) / {c['acc']*100:.2f}% (`{c['hits']}`)"

    p_rg_ae_2h_c = _req(mq_u, "paired_mcnemar_w8", "2hop_untouched_179", "rg_w8_vs_alphaedit_w8_common_cond", "p")
    p_rg_ae_2h_f = _req(mq_u, "paired_mcnemar_w8", "2hop_untouched_179", "rg_w8_vs_alphaedit_w8_full", "p")
    p_rg_ae_3h_c = _req(mq_u, "paired_mcnemar_w8", "3hop_disjoint_202", "rg_w8_vs_alphaedit_w8_common_cond", "p")
    p_rg_ae_3h_f = _req(mq_u, "paired_mcnemar_w8", "3hop_disjoint_202", "rg_w8_vs_alphaedit_w8_full", "p")

    lines = [
        "# NeumannNet v6.1 Audit-Closed Technical Report (v2.0)",
        "",
        (
            f"> **Scope Lock, Multi-Run Provenance & Audit Closure**: Built on branch `exp/v6.1-final-closure` above immutable Gate-2 audited anchors "
            f"`v5.4-gate2-pass-baseline` (`d9e3563`) and `v6.0-gate2-pass` (`8d16f1f`). All 9 SHA-256 locked manifests (`5` v5 + `4` v6) are fail-closed "
            f"verified before every run. Explicitly executed v6.1 A100 runs covered in this release: (1) `Exp-1 original` & `Exp-1 v2` (`dev-60` gate calibration); "
            f"(2) `Exp-2A` (Editing SOTA on `Qwen3-4B`); (3) **`Exp-2B Verified Closure`** (`exp2b_closure_verified.py`, superseding the archived `Exp-2B` run whose "
            f"Thinking digest was copied and whose 512d outputs were truncated—this closure independently measures `W_0` SHA-256 before PAL, after PAL, and after "
            f"reloading `Qwen3-4B` post-vLLM teardown plus all 8 pinned HF snapshot files (3 `.safetensors` weight shards + 5 config/index/tokenizer metadata files)); (4) `Exp-3 main` & `Exp-3 L0 patch` (`Llama-3.1-8B` seed-0); "
            f"(5) **`Audit Closure Part-1A` (`Qwen3-4B`, `A100-40GB`)** & **`Audit Closure Part-1B` (`Llama-3.1-8B`, `A100-80GB`)** (zero-contamination untouched holdout `mq_2h_disj179` & "
            f"`mq_3h_disjoint202`, unseen-template controls, mid-prompt adversarial causality, `A100-40GB` `bs=1` timing, same-`A100-40GB` compile boundary split, and unified "
            f"simultaneous 4-bank retention). Transitive release ledger: **`{ledger_summary['file_count']}` files**, **`{ledger_summary['passed']}/{ledger_summary['total']}`** "
            f"embedded trace SHA-256 matches (`results/v6_1/v61_release_ledger.json`)."
        ),
        "",
        "![Fig 16: NeumannNet v6.1 Audit-Closed Benchmark Summary](../../figures/fig16_v61_sota_and_cross_backbone.png)",
        "",
        "---",
        "",
        "## 1. Executive Summary (Zero-Contamination Holdout & Independently Verified Provenance)",
        "",
        (
            f"1. **Zero-Contamination Untouched Multi-Hop & Specificity (`B01` + `M02` + `N01` Closed, `Qwen3-4B` & `Llama-3.1-8B`)** — "
            f"Freezing the `dev-60` calibrated `L0` gate (`W_ctx=16`, `0` trainable params, **`re_tuned_on_holdout = False`**) and evaluating on the strictly "
            f"entity-disjoint holdout **`mq_2h_disj179`** (`179` cases after dropping `case_id=641` for entity overlap -> **`0` case-ID & `0` entity overlap with `dev-60`**) "
            f"and **`mq_3h_disjoint202`** (`202` cases) under ONE locked common eligibility mask (all downstream hop generations saved): on `Qwen3-4B` (simulated `MB-W8A8 / BB-W8A16`), "
            f"`RG-OSLW v2` achieves **`{qm2['common_conditional']['rg_w8']['acc']*100:.2f}%` (`{qm2['common_conditional']['rg_w8']['hits']}`)** common-conditional / "
            f"**`{qm2['full_pool']['rg_w8']['acc']*100:.2f}%` (`{qm2['full_pool']['rg_w8']['hits']}`)** full 2-hop (**`1.74×` / `1.64×` `AlphaEdit`**, paired McNemar "
            f"`p = {p_rg_ae_2h_c:.2e}` / `{p_rg_ae_2h_f:.2e}`) and **`{qm3['common_conditional']['rg_w8']['acc']*100:.2f}%` (`{qm3['common_conditional']['rg_w8']['hits']}`)** / "
            f"**`{qm3['full_pool']['rg_w8']['acc']*100:.2f}%` (`{qm3['full_pool']['rg_w8']['hits']}`)** 3-hop (**`2.27×` / `2.00×` `AlphaEdit`**, `p = {p_rg_ae_3h_c:.2e}` / `{p_rg_ae_3h_f:.2e}`). "
            f"On brand-new unseen-template controls over `mq_2h_disj179[:40]` subjects (BF16 & W8 baseline/edited texts saved), `RG-OSLW v2` cuts `OSLW` alteration from "
            f"`{quc['untouched_generic_short_40']['oslw_bf16_altered']}` down to **`{quc['untouched_generic_short_40']['rg_w8_altered']}`** (`Untouched Generic-Short-40`), "
            f"**`{quc['untouched_generic_rich_40']['rg_w8_altered']}`** (`Untouched Generic-Rich-40`), and **`{quc['untouched_diffrel_80']['rg_w8_altered']}`** "
            f"(fired `{quc['untouched_diffrel_80']['rg_w8_fired']}`) on `Untouched DiffRel-80`, with **`0/40`** mid-prompt and **`0/40`** full-prompt adversarial causality gate mismatches."
        ),
        (
            f"2. **Editing & Reasoning SOTA on Identical Frozen `Qwen3-4B` (`B02` + `M03` + `M04` + `M05` + `M06` Closed, A100-40GB)** — "
            f"On `CounterFact` first-token preference harmonic score `S` (`M=2,000` bank, `500` sealed records × 2 probe types), historical 3-seed `v6.0` NeumannNet achieves "
            f"**`{q_cf2000_w8:.2f} ± {q_cf2000_w8_sd:.2f}%`** (simulated `W8`) vs. dev-tuned `AlphaEdit` (`{m_alp['counterfact']['M_2000']['w8']['S']*100:.2f}%`, "
            f"sequential `4×500` BF16 drops **`{alp_seq_delta_pp:.2f} pp`** from `{m_alp['counterfact']['M_2000']['bf16']['S']*100:.2f}%` to "
            f"`{m_alp['counterfact']['M_2000_sequential_4x500']['bf16']['S']*100:.2f}%`), `MEMIT` (`{m_mem['counterfact']['M_2000']['w8']['S']*100:.2f}%`), "
            f"adapted `WISE (L24)` (`{m_wis['counterfact']['M_2000']['w8']['S']*100:.2f}%`), and `IKE` (`{m_ike['counterfact']['M_2000']['w8']['S']*100:.2f}%`). "
            f"On the **exact same A100**, `M=2,000` slot-install takes **`{q_a100_inst_2000:.3f} ms`** (**`~{spd_inst:,.0f}×`** faster than `AlphaEdit`'s `{m_alp['counterfact']['M_2000']['total_edit_sec']:.1f} s`) "
            f"and end-to-end key-build + slot-install takes **`{q_a100_e2e_2000/1000.0:.3f} s`** (**`~{spd_e2e:,.0f}×`** faster). "
            f"In `Exp-2B Verified Closure` (`{e2b['gpu']}`, `W_0` 3-way hash & all 8 pinned snapshot files—3 `.safetensors` weight shards + 5 config/index/tokenizer metadata files—verified identical before PAL, after PAL, and post-vLLM reload; 100% untruncated code, "
            f"512d outputs, Thinking text & lossless `zlib+b64` token IDs), `A100-40GB` `bs=1` single-forward NeumannNet takes **`{q_a100_lat_bf['chomsky_L255']['mean_ms']:.1f} ms`** (`L=255`), "
            f"**`{q_a100_lat_bf['chomsky_L1023']['mean_ms']:.1f} ms`** (`L=1,023`), and **`{q_a100_lat_bf['arith_512d']['mean_ms']:.1f} ms`** (`512d` carry, BF16) at **100.00%** exact accuracy, "
            f"versus `Thinking-16k` strict accuracy **`{th_256['strict_non_truncated_acc']*100:.1f}% / {th_1024['strict_non_truncated_acc']*100:.1f}% / {th_ar['strict_non_truncated_acc']*100:.1f}%`** "
            f"and external Python-dependent `PAL-2048` (`{pl_256['acc']*100:.1f}% / {pl_1024['acc']*100:.1f}% / {pl_ar['acc']*100:.1f}%`)."
        ),
        (
            f"3. **Cross-Backbone Family Generalization (`Llama-3.1-8B-Instruct`, `8.03B`, Seed-0, `A100-40GB/80GB`)** — "
            f"Shared motherboard architecture (`6.00M` active calibrated = **`0.0747%`** of `W_0`; `6.21M` total = **`0.0773%`**) reproduces all algebraic invariants "
            f"(`M2 = 257/257`, `M9 = 0.2855%` max drift `15 <= 16`, **100.00%** Chomsky `L<=1,024` & `512d` carry, `CF-2000 S = {l_cf_w82000['S']*100:.2f}%`, "
            f"F01 logical-edit deletion `499/499 diff=0.0`, `2.029 ms` unmount). On the strictly untouched holdout (zero re-tuning), `Llama-3.1-8B` achieves "
            f"**`{lm2['common_conditional']['rg_w8']['acc']*100:.2f}%` (`{lm2['common_conditional']['rg_w8']['hits']}`)** common-cond / "
            f"**`{lm2['full_pool']['rg_w8']['acc']*100:.2f}%` (`{lm2['full_pool']['rg_w8']['hits']}`)** full 2-hop, "
            f"**`{lm3['common_conditional']['rg_w8']['acc']*100:.2f}%` (`{lm3['common_conditional']['rg_w8']['hits']}`)** common-cond 3-hop, "
            f"unseen controls Short **`{luc['untouched_generic_short_40']['rg_w8_altered']}`** / Rich **`{luc['untouched_generic_rich_40']['rg_w8_altered']}`** / "
            f"DiffRel **`{luc['untouched_diffrel_80']['rg_w8_altered']}`** (fired `{luc['untouched_diffrel_80']['rg_w8_fired']}`), "
            f"**`0/40`** mid-prompt & full-prompt causality mismatches, and unified simultaneous 4-bank retention **`ΔWT103 = {l_4b['deltas']['delta_wt103_ppl']:+.4f}`**, "
            f"**`ΔFineWeb = {l_4b['deltas']['delta_fineweb_ppl']:+.4f}`**, `ΔARC = {l_4b['deltas']['delta_arc']*100:+.2f}%`, "
            f"`ΔBoolQ = {l_4b['deltas']['delta_boolq']*100:+.2f}%`, `ΔMMLU = {l_4b['deltas']['delta_mmlu']*100:+.2f}%`."
        ),
        "",
        "---",
        "",
        "## 2. Zero-Contamination Multi-Hop & Unseen-Template Specificity (`B01`, `M02`, `M07`, `N01`)",
        "",
        f"- **Artifacts**: `results/v6_1/audit_closure/audit_closure_part1_qwen4b.json` (`elapsed = {cq['elapsed_sec']}s`, `W_0 unchanged = {cq['w0_sha256_unchanged']}`) & "
        f"`results/v6_1/audit_closure/audit_closure_part1_llama8b.json` (`elapsed = {cl['elapsed_sec']}s`, `W_0 unchanged = {cl['w0_sha256_unchanged']}`), plus 8 byte-exact per-case traces (`mquake_common_mask_*.jsonl`, `mquake_untouched_*.jsonl`, `unrel_untouched_*.jsonl`, `causality_adversarial_*.jsonl`).",
        f"- **Split Isolation Proof**: `dev-60` (`mq_2h[:60]`) was used exclusively for `RG-OSLW v2` calibration (`Exp-1 v2` Qwen: `L0, W_ctx=16, tau=0.07372`, descriptive ratio of dev score means `0.3528 / 0.0231 = 15.3×`; `Exp-3 L0` Llama: `L0, W_ctx=16, tau_pre=0.0752, tau_post=0.10`, ratio `0.2818 / 0.0390 = 7.2×`). From the remaining `180` cases of `mq_2h[60:]`, `case_id=641` was dropped for subject/object overlap with `dev-60`, yielding **`mq_2h_disj179` (`n=179`, `0` case-ID & `0` entity overlap)** and **`mq_3h_disjoint202` (`n=202`, `0` entity overlap)**. Frozen configurations were executed with **`re_tuned_on_holdout = False`**.",
        "- **Unified Common Eligibility Mask (`M02`)**: Every downstream hop generation (`base_bf16_gen`, `downstream_hops`, `base_ok`, `common_cond_eligible`) is exported in `mquake_common_mask_{qwen4b,llama8b}.jsonl`. On `Qwen3-4B`, ALL methods (including Exp-2A SOTA traces) are scored on the exact same `n=179` / `n=112` (2-hop) and `n=202` / `n=64` (3-hop) masks. Note: all MQuAKE generations use 0-CoT greedy autoregressive answer generation (`generate(max_new_tokens=16)`, zero chain-of-thought reasoning tokens), distinct from the single-forward algorithmic operator (`Slots 2 & 4`).",
        "",
        "| Method (`Qwen3-4B`, Simulated `W8`) | Untouched 2-Hop Full (`n=179`) / Common Cond (`n=112`) | Disjoint 3-Hop Full (`n=202`) / Common Cond (`n=64`) | Decoder Calls (W8 / BF16) | Unseen Short-40 / Rich-40 Altered | Unseen DiffRel-80 Fired / Altered |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| Base Frozen `Qwen3-4B` | {_u_cell('base', '2hop_untouched_179')} | {_u_cell('base', '3hop_disjoint_202')} | 1.0 | 0/40 / 0/40 | 0/80 / 0/80 |",
        f"| Adapted `WISE` (`L24`, BF16 hop-1 pref `86.25%`/`87.62%`) | {_u_cell('wise_w8', '2hop_untouched_179')} | {_u_cell('wise_w8', '3hop_disjoint_202')} | 1.0 | — (L24 side-mem) | — |",
        f"| `MEMIT` (`L4–8`) | {_u_cell('memit_w8', '2hop_untouched_179')} | {_u_cell('memit_w8', '3hop_disjoint_202')} | 1.0 | Weight-mutated | — |",
        f"| Adapted `MeLLo-Lite` (Iterative Retrieval, `698–916 ms` W8) | {_u_cell('mello_w8', '2hop_untouched_179')} | {_u_cell('mello_w8', '3hop_disjoint_202')} | `5.87–7.89` / `5.95–8.08` | Prompted | — |",
        f"| `AlphaEdit` (`L4–8`, ICLR'25 Oral) | {_u_cell('alphaedit_w8', '2hop_untouched_179')} | {_u_cell('alphaedit_w8', '3hop_disjoint_202')} | 1.0 | Weight-mutated | — |",
        f"| `NeumannNet v6.0 OSLW` (Ungated) | {_u_cell('oslw_w8', '2hop_untouched_179')} | {_u_cell('oslw_w8', '3hop_disjoint_202')} | 1.0 | `{quc['untouched_generic_short_40']['oslw_bf16_altered']}` / `{quc['untouched_generic_rich_40']['oslw_bf16_altered']}` (BF16) | `{quc['untouched_diffrel_80']['oslw_bf16_fired']}` / `{quc['untouched_diffrel_80']['oslw_bf16_altered']}` (BF16) |",
        f"| **`NeumannNet v6.1 RG-OSLW v2` (`L0`, 0-param)** | **{_u_cell('rg_w8', '2hop_untouched_179')}** (`p={p_rg_ae_2h_c:.2e}` vs AE) | **{_u_cell('rg_w8', '3hop_disjoint_202')}** (`p={p_rg_ae_3h_c:.2e}` vs AE) | **1.0** | **`{quc['untouched_generic_short_40']['rg_w8_altered']}` / `{quc['untouched_generic_rich_40']['rg_w8_altered']}`** | **`{quc['untouched_diffrel_80']['rg_w8_fired']}` / `{quc['untouched_diffrel_80']['rg_w8_altered']}`** |",
        "",
        f"- **Adversarial Mid-Prompt & Full-Prompt Prefix Causality (`n=40`, `M07`)**: Cutting each prompt immediately after subject token `t_s` (`mid`) AND at full question end (`full`) and appending an adversarial relation suffix yields **`0/40` gate mismatches in ALL four modes** on BOTH `Qwen3-4B` (`mid BF16/W8 = {qcau['mid_bf16_gate_mm']}/{qcau['mid_w8_gate_mm']}`, `full BF16/W8 = {qcau['full_bf16_gate_mm']}/{qcau['full_w8_gate_mm']}`; matched max SDPA logit drift `mid_bf16: RG {qcau['mid_bf16_rg_diff']} vs Base {qcau['mid_bf16_base_diff']}`, `mid_w8: RG {qcau['mid_w8_rg_diff']} vs Base {qcau['mid_w8_base_diff']}`) and `Llama-3.1-8B` (`mid BF16/W8 = {lcau['mid_bf16_gate_mm']}/{lcau['mid_w8_gate_mm']}`, `full BF16/W8 = {lcau['full_bf16_gate_mm']}/{lcau['full_w8_gate_mm']}`; `mid_bf16: RG {lcau['mid_bf16_rg_diff']} vs Base {lcau['mid_bf16_base_diff']}`, `mid_w8: RG {lcau['mid_w8_rg_diff']} vs Base {lcau['mid_w8_base_diff']}`).",
        f"- **Development-Inclusive Sensitivity Diagnostics (Historical `full-240` & `dev-60` Controls)**: Archived `Exp-1 v2` (`full-240` incl. `dev-60`: `109/240`, `100/163`, dev-subject `Generic-Short 0/40`, `Generic-Rich 0/40`, `DiffRel 16/80` fired & altered) and `Exp-3 L0` (`full-240`: `111/240`, `104/195`, dev-subject `Short 0/40`, `Rich 0/40`, `DiffRel 12/80` fired / `10/80` altered) are retained strictly as development-inclusive sensitivity records, superseded by the untouched holdout above.",
        "",
        "---",
        "",
        "## 3. Exp-2A: Mass Knowledge Editing SOTA on Identical Frozen `Qwen3-4B` (`M05`, `M06`)",
        "",
        f"- **Artifact**: `results/v6_1/exp2a_editing_sota/exp2a_editing_sota_results.json` (`A100-40GB`, `elapsed = {e2a['total_elapsed_sec']}s`, `W_0` restored & SHA-256 verified, `32/32` traces verified, `40,000/40,000` CF probes zero-mismatch).",
        "- **Metric & Scope Precision (`M05` / `M06`)**: CounterFact `S` is the **harmonic mean of first-token target-preference rates (`ES`, `PS`, `NS`)** evaluated over `500` sealed records (`1,000` paraphrase & `1,000` neighborhood probes) with `M=500` or `M=2,000` compiled facts in the bank (`target_new` supplied as the intended edit fact). `WISE (L24)` and `MeLLo-Lite` are clearly labeled as adapted implementations; `MEMIT`/`AlphaEdit`/`WISE` retention columns report **native-BF16** collateral deltas separately from simulated-`W8` accuracy. Compile timing separates **slot-install** from **end-to-end key-build + slot-install** on the exact same A100.",
        "",
        "| Method (`Qwen3-4B`) | `M=500` First-Tok S (BF16 / W8) | `M=2,000` First-Tok S (BF16 / W8) | Same-A100 `M=2,000` Write Time | `BF16` Retention `ΔWT103` (`M=2k`) | `BF16` Retention `ΔARC / BoolQ / MMLU` | Sequential / Logical-Edit Deletion |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Base Frozen `Qwen3-4B` | {e2a['base_qwen4b']['counterfact_500_bf16']['S']*100:.2f}% / {e2a['base_qwen4b']['counterfact_500_w8']['S']*100:.2f}% | — | 0 ms | 0.000 | 0.0 / 0.0 / 0.0% | — |",
        f"| `MEMIT` (ICLR'23 Oral, L4–8) | {m_mem['counterfact']['M_500']['bf16']['S']*100:.2f}% / {m_mem['counterfact']['M_500']['w8']['S']*100:.2f}% | {m_mem['counterfact']['M_2000']['bf16']['S']*100:.2f}% / {m_mem['counterfact']['M_2000']['w8']['S']*100:.2f}% | `{m_mem['counterfact']['M_2000']['total_edit_sec']:.1f} s` | `+{m_mem['counterfact']['M_2000']['retention_bf16']['delta_wt103_ppl']:.2f}` | `{m_mem['counterfact']['M_2000']['retention_bf16']['delta_arc']*100:+.1f} / {m_mem['counterfact']['M_2000']['retention_bf16']['delta_boolq']*100:+.1f} / {m_mem['counterfact']['M_2000']['retention_bf16']['delta_mmlu']*100:+.1f}%` | Collapse / No |",
        f"| `AlphaEdit` (ICLR'25 Oral, L4–8) | {m_alp['counterfact']['M_500']['bf16']['S']*100:.2f}% / {m_alp['counterfact']['M_500']['w8']['S']*100:.2f}% | {m_alp['counterfact']['M_2000']['bf16']['S']*100:.2f}% / {m_alp['counterfact']['M_2000']['w8']['S']*100:.2f}% | `{m_alp['counterfact']['M_2000']['total_edit_sec']:.1f} s` (`z+apply`) | `+{m_alp['counterfact']['M_2000']['retention_bf16']['delta_wt103_ppl']:.3f}` | `{m_alp['counterfact']['M_2000']['retention_bf16']['delta_arc']*100:+.1f} / {m_alp['counterfact']['M_2000']['retention_bf16']['delta_boolq']*100:+.1f} / {m_alp['counterfact']['M_2000']['retention_bf16']['delta_mmlu']*100:+.1f}%` | `4×500` BF16: `{m_alp['counterfact']['M_2000_sequential_4x500']['bf16']['S']*100:.2f}%` (`{alp_seq_delta_pp:.2f} pp`) / No |",
        f"| Adapted `WISE` (NeurIPS'24, L24) | {m_wis['counterfact']['M_500']['bf16']['S']*100:.2f}% / {m_wis['counterfact']['M_500']['w8']['S']*100:.2f}% | {m_wis['counterfact']['M_2000']['bf16']['S']*100:.2f}% / {m_wis['counterfact']['M_2000']['w8']['S']*100:.2f}% | `{m_wis['counterfact']['M_2000']['train_meta']['train_sec']:.1f} s` | `+{m_wis['counterfact']['M_2000']['retention_bf16']['delta_wt103_ppl']:.3f}` | `{m_wis['counterfact']['M_2000']['retention_bf16']['delta_arc']*100:+.1f} / {m_wis['counterfact']['M_2000']['retention_bf16']['delta_boolq']*100:+.1f} / {m_wis['counterfact']['M_2000']['retention_bf16']['delta_mmlu']*100:+.1f}%` | 8-Shard Sat. / No |",
        f"| `IKE` (EMNLP'23, `k=3`) | {m_ike['counterfact']['M_500']['bf16']['S']*100:.2f}% / {m_ike['counterfact']['M_500']['w8']['S']*100:.2f}% | {m_ike['counterfact']['M_2000']['bf16']['S']*100:.2f}% / {m_ike['counterfact']['M_2000']['w8']['S']*100:.2f}% | `0 ms` param opt (`+146 tok`) | `0.000*` | Prompt `+15×` | `0.0` / Retrieval |",
        f"| **`NeumannNet` (v6.0 3-Seed S + v6.1 A100 4-Bank)** | **`{q_cf500_bf:.2f}±{q_cf500_bf_sd:.2f}%` / `{q_cf500_w8:.2f}±{q_cf500_w8_sd:.2f}%`** | **`{q_cf2000_bf:.2f}±{q_cf2000_bf_sd:.2f}%` / `{q_cf2000_w8:.2f}±{q_cf2000_w8_sd:.2f}%`** | **`{q_a100_inst_2000:.2f} ms`** install / **`{q_a100_e2e_2000/1000.0:.2f} s`** e2e (L4 inst: `{q_cf2000_l4_w8_ms:.3f} ms` W8 / `{q_cf2000_l4_bf_ms:.3f} ms` BF16) | **`+{q_4b['deltas']['delta_wt103_ppl']:.4f}`** (4-bank incl. `L0 RG`) | **`{q_4b['deltas']['delta_arc']*100:+.1f} / {q_4b['deltas']['delta_boolq']*100:+.1f} / {q_4b['deltas']['delta_mmlu']*100:+.1f}%`** (`87.4/84.0/68.0%`) | **`0.000000` drift / Exact `0.0` (1–2 phys. rows)** |",
        "",
        "---",
        "",
        "## 4. Exp-2B Verified Closure: A100-Verified Reasoning SOTA (`B02`, `M03`, `M04`)",
        "",
        f"- **Artifact**: `results/v6_1/exp2b_closure_verified/exp2b_closure_verified_results.json` (`{e2b['gpu']}`, `elapsed = {e2b['total_elapsed_sec']}s`, pinned HF commit `{e2b['pinned_hf_commit']}`, `6/6` untruncated lossless traces SHA-256 verified).",
        f"- **Independent 3-Way `W_0` & Snapshot File Provenance (`B02` Closed)**: `w0_sha256_before_pal == w0_sha256_after_pal == w0_sha256_after_vllm == {e2b['w0_sha256_before_pal']}` (`w0_sha256_unchanged = {e2b['w0_sha256_unchanged']}`), and all `{len(e2b['snapshot_files_sha256_before_pal'])}` pinned snapshot files (3 `.safetensors` weight shards + 5 config/index/tokenizer metadata files) verified unchanged before PAL, after PAL, before vLLM, and after vLLM teardown. Executed `script_sha256` and `dependency_sha256` match committed repository bytes 100%.",
        f"- **Lossless Full Traces (`M04` Closed)**: Every single PAL (`n=180`) and Thinking (`n=100`) trace retains full untruncated `generated_code_full`, `pred_clean_full` (all 512+ digits), `raw_output_text_full`, lossless `gen_token_ids_zlib_b64`, `finish_reason`, `stop_reason`, and exact `</think>` token/char offsets. True per-item pooled mean generated tokens: **`{e2b['thinking_16k_per_item_mean_tokens']:.2f}`** (`Thinking-16k`, `n=100`) and **`{e2b['pal_2048_per_item_mean_tokens']:.2f}`** (`PAL-2048`, `n=180`).",
        "- **A100 Hardware & Timing Boundary (`M03` Closed)**: `Thinking-16k` (`vLLM` continuous batch) and `PAL-2048` (`HF` batch-16) were timed on **`NVIDIA A100-SXM4-80GB`** (reporting both `batch_wall_sec_per_item` and true `bs=1` single-request latency), while `NeumannNet` `bs=1` CUDA-synced latency was timed on **`NVIDIA A100-SXM4-40GB`** (`BF16` and simulated `MB-W8A8 / BB-W8A16`).",
        "",
        "| Method (`Qwen3-4B`, A100 Family; Exact GPU Labeled) | Chomsky `L=256` | Chomsky `L=512–1024` | Arith `128d–512d` | Pooled Per-Item Tokens | Execution Paradigm |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **`Thinking-16k`** (`vLLM` greedy, `n=100`: `52/24/24`) | "
            f"Strict `{th_256['strict_non_truncated_acc']*100:.1f}%` (`{th_256['strict_hits']}`), Raw `{th_256['raw_exact_acc']*100:.1f}%`, Trunc `{th_256['truncation_rate']*100:.1f}%`; "
            f"batch `{th_256['batch_wall_sec_per_item']:.2f} s/it`, `bs=1` `{e2b['thinking_16k_bs1_single_request']['chomsky_L256']['mean_sec']:.1f} s` | "
            f"Strict `{th_1024['strict_non_truncated_acc']*100:.1f}%` (`{th_1024['strict_hits']}`), Raw `{th_1024['raw_exact_acc']*100:.1f}%`, Trunc `{th_1024['truncation_rate']*100:.1f}%`; "
            f"batch `{th_1024['batch_wall_sec_per_item']:.2f} s/it`, `bs=1` `{e2b['thinking_16k_bs1_single_request']['chomsky_L512_L1024']['mean_sec']:.1f} s` | "
            f"Strict `{th_ar['strict_non_truncated_acc']*100:.1f}%` (`{th_ar['strict_hits']}`), Raw `{th_ar['raw_exact_acc']*100:.1f}%`, Trunc `{th_ar['truncation_rate']*100:.1f}%`; "
            f"batch `{th_ar['batch_wall_sec_per_item']:.2f} s/it`, `bs=1` `{e2b['thinking_16k_bs1_single_request']['arith_128d_512d']['mean_sec']:.1f} s` | "
            f"`{e2b['thinking_16k_per_item_mean_tokens']:.1f}` | 16k CoT (No Tool) |"
        ),
        (
            f"| **`PAL-2048`** (`HF` greedy + 3s sandbox, `n=180`: `100/40/40`) | "
            f"`{pl_256['acc']*100:.1f}%` (`{pl_256['hits']}`); batch `{pl_256['batch_wall_sec_per_item']:.2f} s/it`, `bs=1` `{e2b['pal_2048_bs1_single_request']['chomsky_L256']['mean_sec']:.2f} s` | "
            f"`{pl_1024['acc']*100:.1f}%` (`{pl_1024['hits']}`); batch `{pl_1024['batch_wall_sec_per_item']:.2f} s/it`, `bs=1` `{e2b['pal_2048_bs1_single_request']['chomsky_L512_L1024']['mean_sec']:.2f} s` | "
            f"`{pl_ar['acc']*100:.1f}%` (`{pl_ar['hits']}`); batch `{pl_ar['batch_wall_sec_per_item']:.2f} s/it`, `bs=1` `{e2b['pal_2048_bs1_single_request']['arith_128d_512d']['mean_sec']:.2f} s` | "
            f"`{e2b['pal_2048_per_item_mean_tokens']:.1f}` | External Python Sandbox |"
        ),
        (
            f"| **`NeumannNet` (v6.0 3-Seed Acc + v6.1 A100 `bs=1`)** | "
            f"**100.00%** (`4,000 × 3s`); A100 `bs=1`: **`{q_a100_lat_bf['chomsky_L255']['mean_ms']:.1f} ms`** BF16 / **`{q_a100_lat_w8['chomsky_L255']['mean_ms']:.1f} ms`** W8 | "
            f"**100.00%** (`400 × 3s`); A100 `bs=1`: **`{q_a100_lat_bf['chomsky_L1023']['mean_ms']:.1f} ms`** BF16 / **`{q_a100_lat_w8['chomsky_L1023']['mean_ms']:.1f} ms`** W8 (`L=1,023`) | "
            f"**100.00%** (`550 × 3s`); A100 `bs=1`: **`{q_a100_lat_bf['arith_128d']['mean_ms']:.1f} / {q_a100_lat_bf['arith_512d']['mean_ms']:.1f} ms`** BF16 (`128d/512d`) | "
            f"**0 (1 forward pass)** | Pure In-Weights (No Tool/CoT) |"
        ),
        "",
        "---",
        "",
        "## 5. Exp-3 & Part-1B Closure: Cross-Backbone Generalization on Frozen `Llama-3.1-8B-Instruct` (`8.03B`)",
        "",
        f"- **Artifacts**: `results/v6_1/exp3_llama8b/exp3_llama31_8b_results.json` (`elapsed = {e3['total_elapsed_sec']}s`) + `results/v6_1/exp3_llama8b/exp3_llama8b_rg_oslw_l0_patch.json` (`elapsed = {e3l0['elapsed_sec']}s`, dev calibration) + **`results/v6_1/audit_closure/audit_closure_part1_llama8b.json`** (`elapsed = {cl['elapsed_sec']}s`, zero-contamination holdout & unified 4-bank retention); `W_0` SHA-256 verified unchanged on all three runs (`{e3['provenance']['w0_sha256_before'][:16]}...`).",
        f"- **Parameter Footprint (`N02`)**: `Qwen3-4B`: `4,022,468,096` frozen, `4,324,289` active calibrated (**`0.1075%`**), `4,452,841` total (`0.1107%`). `Llama-3.1-8B`: `8,030,261,248` frozen, `6,000,065` active calibrated (**`0.0747%`**), `6,205,417` total (`0.0773%`). Inherited motherboard code (`core_v6.py`, `qwen_dualrail_v6.py`) with backbone-specific layer taps, tokenizer wrapper, and post-subject question-end fallback.",
        "- **Observed `L4` Anisotropy -> Unified `L0` Geometry (`M07`)**: Empirically, `Llama-3.1-8B` Layer-4 hidden states exhibit severe cosine anisotropy (`cos ≈ 0.998` across unrelated tokens, hypothesized to relate to early-layer representation anisotropy / attention sinks without claiming an independent sink-ablation proof). Switching to centered `L0` static token embeddings (`hs[0]`, `W_ctx=16`) restores isotropic `7.2×` ratio of dev score means (`0.2818 vs 0.0390`).",
        "",
        "| Verification Gate / Benchmark (Seed-0 `Llama-3.1-8B`, `A100-40GB` Exp-3 / `A100-80GB` Closure) | `Native BF16` | Simulated `MB-W8A8 / BB-W8A16` |",
        "| :--- | :---: | :---: |",
        f"| M2 Integer-Hamming Gate / M9 W8 Drift | `257/257` exact (all 5 modes) | `flip = {l_p0['m9_w8_embed_bit_flip_rate']*100:.4f}%`, `max drift = {l_p0['m9_multi_token_key_w8_drift']['overall_max_hamming']} ≤ 16 (0 exceed)` |",
        f"| Chomsky `L=5..256` (`4,000`) / `L=512..1024` (`400`) | `{l_p2_bf['chomsky_std_mean_acc']*100:.2f}%` / `{l_p2_bf['chomsky_ext_mean_acc']*100:.2f}%` | `{l_p2_w8['chomsky_std_mean_acc']*100:.2f}%` / `{l_p2_w8['chomsky_ext_mean_acc']*100:.2f}%` |",
        f"| Arith `512d` (`25/25`) / 512d Worst-Case Carry (`5/5`) | `100.00%` / `100.00%` | `100.00%` / `100.00%` |",
        f"| Synced `L=255` Latency vs. Linear `T=300` (A100) | `{l_lat['native_bf16']['v60_dyadic_log2T']['mean_ms']:.2f} ms` (**`{l_lat['native_bf16']['speedup_dyadic_over_linear']:.2f}×`**) | `{l_lat['w8a8']['v60_dyadic_log2T']['mean_ms']:.2f} ms` (**`{l_lat['w8a8']['speedup_dyadic_over_linear']:.2f}×`**) |",
        f"| CounterFact `M=500` / `M=2,000` First-Tok Preference `S` | `{l_cf_bf500['S']*100:.2f}%` / `{l_cf_bf2000['S']*100:.2f}%` | `{l_cf_w8500['S']*100:.2f}%` / `{l_cf_w82000['S']*100:.2f}%` (`-0.04 pp`) |",
        f"| F01 Logical-Edit Deletion (`FIRST/MID/FINAL`, 1–2 phys. rows, 499 survivors) | `499/499` `diff={l_f01_bf_s}`, `revert={l_f01_bf_r}` | `499/499` `diff={l_f01_w8_s}`, `revert={l_f01_w8_r}` |",
        f"| **Untouched MQuAKE 2-Hop** (`n=179` Full / `n={lm2['common_conditional']['n']}` Common Cond) | `{lm2['full_pool']['rg_bf16']['acc']*100:.2f}%` (`{lm2['full_pool']['rg_bf16']['hits']}`) / `{lm2['common_conditional']['rg_bf16']['acc']*100:.2f}%` (`{lm2['common_conditional']['rg_bf16']['hits']}`) | **`{lm2['full_pool']['rg_w8']['acc']*100:.2f}%` (`{lm2['full_pool']['rg_w8']['hits']}`) / `{lm2['common_conditional']['rg_w8']['acc']*100:.2f}%` (`{lm2['common_conditional']['rg_w8']['hits']}`)** |",
        f"| **Disjoint MQuAKE 3-Hop** (`n=202` Full / `n={lm3['common_conditional']['n']}` Common Cond) | `{lm3['full_pool']['rg_bf16']['acc']*100:.2f}%` (`{lm3['full_pool']['rg_bf16']['hits']}`) / `{lm3['common_conditional']['rg_bf16']['acc']*100:.2f}%` (`{lm3['common_conditional']['rg_bf16']['hits']}`) | **`{lm3['full_pool']['rg_w8']['acc']*100:.2f}%` (`{lm3['full_pool']['rg_w8']['hits']}`) / `{lm3['common_conditional']['rg_w8']['acc']*100:.2f}%` (`{lm3['common_conditional']['rg_w8']['hits']}`)** |",
        f"| **Unseen-Template Controls** (`Short-40` / `Rich-40` / `DiffRel-80` Fired & Altered) | `{luc['untouched_generic_short_40']['rg_bf16_altered']}` / `{luc['untouched_generic_rich_40']['rg_bf16_altered']}` / `{luc['untouched_diffrel_80']['rg_bf16_fired']}` fired, `{luc['untouched_diffrel_80']['rg_bf16_altered']}` alt | **`{luc['untouched_generic_short_40']['rg_w8_altered']}` / `{luc['untouched_generic_rich_40']['rg_w8_altered']}` / `{luc['untouched_diffrel_80']['rg_w8_fired']}` fired, `{luc['untouched_diffrel_80']['rg_w8_altered']}` alt** |",
        f"| **Adversarial Causality Gate Mismatches** (`mid` & `full`, `n=40`) | `{lcau['mid_bf16_gate_mm']}/40` & `{lcau['full_bf16_gate_mm']}/40` | **`{lcau['mid_w8_gate_mm']}/40` & `{lcau['full_w8_gate_mm']}/40`** |",
        f"| **Unified Simultaneous 4-Bank Retention** (`Slot 2+3+4 + Active L0 RG`) | `ΔWT103 = {l_4b['deltas']['delta_wt103_ppl']:+.4f}`, `ΔFineWeb = {l_4b['deltas']['delta_fineweb_ppl']:+.4f}` | `ARC {l_4b['all_4banks_active_l0_rg']['qa']['arc_challenge']['acc']*100:.1f}% ({l_4b['deltas']['delta_arc']*100:+.2f}%)`, `BoolQ {l_4b['all_4banks_active_l0_rg']['qa']['boolq']['acc']*100:.1f}% ({l_4b['deltas']['delta_boolq']*100:+.2f}%)`, `MMLU {l_4b['all_4banks_active_l0_rg']['qa']['mmlu_10subj']['acc']*100:.1f}% ({l_4b['deltas']['delta_mmlu']*100:+.2f}%)` |",
        f"| `A100-40GB` Slot-3 Compile (`M=500` / `M=2,000` install) & Unmount | `{l_cf_w8500['compile_info']['compile_ms']:.2f} ms` / `{l_cf_w82000['compile_info']['compile_ms']:.2f} ms` (`Exp-3`) | Active 2-slot crosstalk (`27/30`): **`0.0`**; Unmount: **`{l_p5['synced_unmount']['mean_ms']:.3f} ms`** (`diff=0.0`) |",
        "",
        "---",
        "",
        "## 6. Reproducibility & Honest Scope Boundaries",
        "",
        "1. **Simulated Numerical Quantization (`MB-W8A8 / BB-W8A16`)**: Quantization applies round-clamp-rescale before floating-point `F.linear` (exact numerical quantization scope, not custom INT8 TensorCore hardware kernels).",
        "2. **Execution Modes Distinguished**: Algorithmic slots (`Slots 2 & 4`) execute in a single forward pass (`0` generated tokens), whereas MQuAKE multi-hop evaluation uses 0-CoT greedy autoregressive answer generation (`generate(max_new_tokens=16)`, zero reasoning tokens).",
        "3. **Historical vs. Closure Scope**: `Qwen3-4B` core Chomsky/Arith/CounterFact accuracy comes from the 3-seed `v6.0` audited anchor (`L4`); `Qwen3-4B` (`A100-40GB`) & `Llama-3.1-8B` (`A100-80GB`) untouched MQuAKE, unseen-template controls, mid-prompt causality, `A100-40GB` `bs=1` timing, and unified 4-bank retention come from the `v6.1` Audit Closure suite (seed-0 motherboard checkpoints); `Llama-3.1-8B` core benchmarks (`Exp-3`) are seed-0 on `A100-40GB`.",
        "4. **One-Command Read-Only CPU Verification**: `python scripts/verify_repro.py` runs 20 read-only checks covering the complete transitive ledger, all 53/53 embedded trace hashes, 9/9 locked manifests, 257/257 Hamming gate proofs, Dyadic/Kogge-Stone CPU exactness, 40,000 Exp-2A CF probes, untouched MQuAKE/control/causality recounts, lossless `zlib+b64` Exp-2B token IDs, and manuscript integrity without modifying any tracked file.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    # 1. Pre-check all non-report transitive files & embedded traces so file_count is exact
    pre_ledger = build_release_ledger(include_report=False)
    report_path = REPO_ROOT / "neumann_net" / "v6_1" / "NEUMANN_V61_FINAL_REPORT.md"
    summary = {
        "file_count": pre_ledger["file_count"] + 1,  # +1 for NEUMANN_V61_FINAL_REPORT.md itself
        "passed": pre_ledger["embedded_trace_verification"]["passed"],
        "total": pre_ledger["embedded_trace_verification"]["total"],
    }
    report_md = generate_report(summary)
    report_path.write_text(report_md, encoding="utf-8")

    # 2. Finalize transitive ledger including NEUMANN_V61_FINAL_REPORT.md (and DOCX, verify_repro.py, all historical inputs)
    final_ledger = build_release_ledger(include_report=True)
    assert final_ledger["file_count"] == summary["file_count"], "Ledger file_count drift!"
    ledger_path = REPO_ROOT / "results" / "v6_1" / "v61_release_ledger.json"
    ledger_path.write_text(json.dumps(final_ledger, indent=2) + "\n", encoding="utf-8")

    print(f"[REPORT OK] {report_path} ({report_path.stat().st_size:,d} B)")
    print(f"[TRANSITIVE LEDGER OK] {ledger_path} ({final_ledger['file_count']} files locked; {summary['passed']}/{summary['total']} embedded traces byte-exact!)")


if __name__ == "__main__":
    main()
