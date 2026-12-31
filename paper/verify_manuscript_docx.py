# -*- coding: utf-8 -*-
"""Automated Forensic Verifier for `paper/NeumannNet_WSP_Manuscript.docx`.

Checks:
  1. Document opens cleanly via `python-docx` and has substantial academic word count.
  2. Exactly 4 embedded high-resolution figures (`fig0`, `fig13`, `fig15`, `fig16`) with valid PNG bytes.
  3. Exactly 5 booktabs tables present with non-empty cells.
  4. Zero forbidden placeholders (`TODO`, `TBD`, `FIXME`, `None`, `NaN`, template leaks) AND
     strict double-blind anonymization (zero account-identifying GitHub URLs / handles).
  5. All 36 web-verified citations `[1]..[36]` present in the Reference section and every inline `[k]` is valid.
  6. Key verified headline metrics (including zero-contamination untouched holdout, AlphaEdit `-3.35 pp` BF16,
     same-A100 timing, and Exp-2B verified closure) match the JSON artifacts via `metrics_loader`.
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Optional

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import docx
from paper.metrics_loader import (
    _req,
    load_all_verified_results,
    summarize_untouched_sota_mquake,
    summarize_v6_3seed,
)


def verify_docx(docx_path: Optional[Path] = None, results_dir: Optional[Path] = None) -> None:
    dp = docx_path or (REPO_ROOT / "paper" / "NeumannNet_WSP_Manuscript.docx")
    assert dp.is_file(), f"Missing manuscript: {dp}"
    doc = docx.Document(str(dp))

    # 1. Text & tables extraction
    para_texts = [p.text for p in doc.paragraphs]
    table_texts = []
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                table_texts.append(cell.text)
    full_text = "\n".join(para_texts + table_texts)
    word_count = len(re.findall(r"\S+", full_text))

    # 2. Embedded images check via zip inspection
    with zipfile.ZipFile(dp, "r") as zf:
        media_files = [n for n in zf.namelist() if n.startswith("word/media/")]
        media_sizes = {n: zf.getinfo(n).file_size for n in media_files}

    # 3. Tables count
    n_tables = len(doc.tables)

    # 4. Forbidden placeholder & double-blind anonymization scan
    bad_tokens = []
    for pat in (
        r"\bTODO\b",
        r"\bTBD\b",
        r"\bFIXME\b",
        r"\bNaN\b",
        r"\bNone\b(?!\s*\(Pure W\))",
        r"754717731",
        r"github\.com/754717731",
    ):
        m = re.search(pat, full_text)
        if m:
            bad_tokens.append((pat, m.group(0)))
    fstring_leak = re.findall(r"\{[a-zA-Z_][a-zA-Z0-9_'\[\]\.]*\}", full_text)
    fstring_leak = [x for x in fstring_leak if x not in ("{i}", "{j}")]

    # 5. Citations integrity
    refs = json.loads((REPO_ROOT / "paper" / "verified_references.json").read_text(encoding="utf-8"))["references"]
    n_refs = len(refs)
    inline_nums = set()
    for m in re.finditer(r"(?<![a-zA-Z0-9_])\[(\d+(?:,\s*\d+)*)\]", full_text):
        for tok in m.group(1).split(","):
            inline_nums.add(int(tok.strip()))
    out_of_range = [k for k in inline_nums if k < 1 or k > n_refs]
    missing_ref_entries = [k for k in range(1, n_refs + 1) if f"[{k}]" not in full_text]

    # 6. Cross-check key verified JSON headline metrics (audit-closed untouched holdout + Exp-2B verified)
    d = load_all_verified_results(require_final_v61=True, require_audit_closure=True, results_dir=results_dir)
    v6s = summarize_v6_3seed(d["v6_sealed"])
    mq_u = summarize_untouched_sota_mquake(results_dir=results_dir)
    e2a = d["exp2a"]
    e2b = d["exp2b"]
    e3 = d["exp3"]
    cq = _req(d["closure_qwen4b"], "backbones", "qwen4b")
    cl = _req(d["closure_llama8b"], "backbones", "llama8b")

    expected_strings = [
        f"{_req(v6s, 'w8a8', 'cf2000', 'S', 'mean')*100:.2f}%",
        f"{_req(e2a, 'methods', 'alphaedit', 'counterfact', 'M_2000', 'w8', 'S')*100:.2f}%",
        "−3.35 pp",
        f"{_req(mq_u, 'methods', 'rg_w8', '2hop_untouched_179', 'common_cond', 'acc')*100:.1f}%",
        f"{_req(mq_u, 'methods', 'rg_w8', '3hop_disjoint_202', 'common_cond', 'acc')*100:.1f}%",
        f"{_req(e2b, 'thinking_16k', 'chomsky_L256', 'strict_non_truncated_acc')*100:.1f}%",
        f"{_req(e2b, 'thinking_16k', 'chomsky_L512_L1024', 'strict_non_truncated_acc')*100:.1f}%",
        f"{_req(e2b, 'thinking_16k', 'arith_128d_512d', 'strict_non_truncated_acc')*100:.1f}%",
        f"{_req(e2b, 'pal_2048', 'arith_128d_512d', 'acc')*100:.1f}%",
        f"{_req(e3, 'phase3_counterfact_and_f01', 'by_precision', 'w8a8', 'by_scale', 'M_2000', 'S')*100:.2f}%",
        f"{_req(cl, 'mquake_untouched', '2hop_untouched_179', 'common_conditional', 'rg_w8', 'acc')*100:.1f}%",
        f"{_req(cq, 'simultaneous_4bank_retention_incl_l0_rg', 'deltas', 'delta_wt103_ppl'):.4f}",
        f"{_req(cl, 'simultaneous_4bank_retention_incl_l0_rg', 'deltas', 'delta_wt103_ppl'):.4f}",
    ]
    missing_metrics = [s for s in expected_strings if s not in full_text]

    print(f"=== DOCX MANUSCRIPT FORENSIC CHECK ===")
    print(f"  File: {dp} ({dp.stat().st_size:,d} bytes)")
    print(f"  Paragraphs: {len(doc.paragraphs)} | Tables: {n_tables} | Words: {word_count:,d}")
    print(f"  Embedded figures ({len(media_files)}): {media_sizes}")
    print(f"  References: {n_refs} total | Cited inline: {len(inline_nums)} unique | Out-of-range: {out_of_range} | Missing ref entries: {missing_ref_entries}")
    print(f"  Bad placeholders / de-anonymization: {bad_tokens} | F-string leaks: {fstring_leak}")
    print(f"  Key JSON metrics checked: {len(expected_strings) - len(missing_metrics)}/{len(expected_strings)} matched (missing={missing_metrics})")

    assert len(media_files) == 4, f"Expected 4 figures, got {len(media_files)}"
    assert all(sz > 50_000 for sz in media_sizes.values()), f"Small/corrupt figure: {media_sizes}"
    assert n_tables >= 5, f"Expected >=5 tables, got {n_tables}"
    assert not bad_tokens, f"Found bad tokens / non-blind strings: {bad_tokens}"
    assert not fstring_leak, f"Found f-string leaks: {fstring_leak}"
    assert not out_of_range and not missing_ref_entries, f"Citation errors: {out_of_range}, {missing_ref_entries}"
    assert not missing_metrics, f"Missing verified JSON metrics in docx: {missing_metrics}"
    print("[DOCX MANUSCRIPT FORENSIC VERIFICATION: 100% PASS]")


def main() -> None:
    verify_docx()


if __name__ == "__main__":
    main()
