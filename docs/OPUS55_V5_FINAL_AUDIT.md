# NeumannNet v5 — Gate-2 Forensic Audit (Night-1 Sealed Results)

- **Auditor**: independent adversarial anti-cheat & rigor auditor (Claude Opus 5.5, effort=high), Orca task `task_94a4e39ac977`
- **Date**: 2026-12-29 (local)
- **Mode**: strictly read-only. No GPU, no edits to any audited file, nothing written to `C:\`. Scratch scripts and logs are in `D:\Temp\opus55_tmp\g2_*.py|log`, run with a D-drive venv (`numpy` + `tokenizers` only; no torch).
- **Audited artifacts**:
  - Final report `NEUMANN_PHASE5_V5_NONTOY_REPORT.md` (262 lines)
  - Pillar A JSONs: master, Neon raw programs, Qwen3.5-9B raw+eval, frozen spec cards
  - Pillar B JSONs: sealed test, dev pilot, ledger, `MANIFEST_SHA256.json`, plus all 7 manifest JSONLs and `sealed_baselines_train.log`
  - Code: `core_v5.py`, `stdtrans_wsp_core.py`, `qwen_dualrail_v5.py`, `baselines_v5.py`, `run_v5_qwen4b_suite.py`, `generate_v5_figures.py`, `data_manifests.py`. I also grepped `pillarA_harness.py`, `eval_pillarA_complete.py` and `run_pillarA_qwen9b_blind.py`.
  - Figures `fig13` and `fig14`
  - The four Phase 1–4 reports (M8 errata)

---

## 0. Verdict

### **REJECT, as written.** Revise and resubmit. The underlying sealed data passes the integrity audit.

| Dimension | Result |
|---|---|
| Data integrity: does every number trace to the raw JSONs? | **PASS.** Every headline number, CI, `ddof=1` std, exact McNemar p, bootstrap CI, parameter count and buffer count I checked reproduces exactly (§1). The figures are generated from the raw JSONs with no hard-coded values. |
| Train/test leakage | **PASS.** The M20 firewall is verified in code: random symbols, uniform-random readout targets, CF-Train spans and relations only. CF splits are subject-disjoint, verified by SHA and re-check. All 4,000 Chomsky sealed targets recompute correctly. |
| Hidden FP32 upcast in `native_bf16` | **PASS.** The only FP32 island is `decode_mar_logits`, which is disclosed. |
| Claims vs evidence | **FAIL.** Eight blocking overclaims or invalid measurements (§3, B1–B8), seventeen major or minor issues (§3, F9–F25), and several baselines that are crippled or mislabeled. |

None of the blocking fixes requires re-running the headline Neumann Chomsky, Arith or CounterFact runs. Three need cheap re-runs:
- Re-evaluate the existing Qwen3.5-9B code on CPU with an import whitelist.
- Measure the graft base PPL on the same 60 WT103 blocks (about 2 GPU-minutes).
- Compute same-hardware latency ratios.

Everything else is relabeling or disclosure. Once B1–B8 are fixed, I expect this to move to **PASS WITH MINOR NOTES**.

---

## 1. Numbers verified exactly against raw JSON and code

**Pillar A** (Neon, `eval_best`; recomputed from 105 records, 0 mismatches between master and raw `eval_best`):
- W8A8 OOD macro T1–T7 = **79.66 / 91.15 / 100.00** for A2 / A3 / B1. T1–T6 for A2 = 76.28, reported as 76.27 (rounding).
- Native BF16 = 91.28 / 100 / 100. W8-pc = 83.72 / 92.86 / 100. W8-pt = 83.69 / 92.86 / 100.
- Round-1 W8A8 = 78.24 (A2) vs 80.00 (B1). Pass@1 = 34 / 32 / 28 of 35. Success@3 = 35/35 for all arms. Mean rounds 1.03 / 1.11 / 1.26.
- Per-trial W8A8 macro: A2 = [0.8989, 0.8821, 0.8532, 0.6875, 0.6614], mean 79.66, sd 11.31 (`ddof=1`). Bootstrap (2,000 resamples, seed 2026) reproduces **[71.02, 88.31]**; A3 reproduces **[84.00, 98.29]**.
- McNemar on exact-100 % W8A8 cells: B1 vs A2 = 12–0–23, **p = 4.88e-4**, Holm-adjusted 9.77e-4. B1 vs A3 = 4–0–31, **p = 0.125**.
- max|W|: A2 156.0 (median 4.0), A3 160.0 (median 4.0), **B1 12.875** (median 2.5). Max attention β: A2 **1.1048e8** (T2 trial 0), 5.727e7 (T1 trial 0); A3 359.2.
- Median writable scalars 1,900,608 / 431,456 / 350,560. I re-derived B1's 350,560 analytically for `d_reg=224, d_hid=160, n_hop=256, d_addr=128`.
- Mean LOC per task matches. Spec cards: 3,497 vs 3,754 chars. Both SHA-256 hashes re-hashed and match. 6.85 % length difference.

**Pillar B**:
- Chomsky: 4,000/4,000 in every (seed, precision) cell. Latency per sequence at L=256: 28.65 (FP32), 27.09 (BF16), 42.20 / 42.18 (W8), 51.08 ms (W8A8) for seed 0.
- Wilson CIs: [98.12, 100] for 200/200, [96.3, 100] for 100/100, [92.87, 100] for 50/50.
- CF-500 at M=500, all 5 precisions of seed 0: S = 88.04 / 87.98 / 87.75 / 87.73 / **87.66**. Each harmonic mean re-checked.
- 3-seed values with `ddof=1`: BF16 S = **87.65 ± 0.31**, W8A8 S = **87.36 ± 0.28**; ES 92.00 ± 0.87, PS 87.10 ± 0.20, NS 83.40 ± 0.00.
- Wilson CIs for ES (n=500) and for PS and NS (n=1000) match the report.
- IKE: S 64.78. LoRA: S 53.48, dev sweep 49.05 / 38.42 / 41.58.
- Qwen OOD macro: 0-shot 33.125 %, 3-shot 33.625 %, chance 35 %. 3-shot McNemar 531–0 gives p = 2^-530 = **2.85e-160**. Ablation 50 vs 28 gives p = 2^-21 = **4.77e-7**.
- Ratios: 653,214.1 / 27.09 = **24,113×** and / 51.08 = **12,788×**. 336.0 s / 1.535 ms = **218,892×**.
- Retention numbers, CE counts, gates and unmount time all match.

**Parameter and buffer table (§2.2)**: every row re-derived analytically from the module shapes and exact.
- Stream 1 = 604,048
- Stream 2 = 3,307,920
- Pointer = 1,315,840 parameters + 667,651 buffers
- Readout = 412,321
- Semantic bridge = 128,552
- Core = 1,094,188 per slot, 5,470,940 total
- Total = **5,768,681** (0.14341 % of 4,022,468,096). Buffers 6,139,299.

**Manifests**: all 7 SHA-256 hashes match the files on disk.
- CF subject overlap: train/test = 0, dev/test = 0, train/dev = 0. CF-test ∩ MQuAKE edit subjects = 0.
- Chomsky labels are balanced (PARITY and EVEN_PAIRS 500/500). Arith targets are all correct.

---

## 2. Module-by-module check: report §2.1/§2.2 vs v5.4 code

| Report row | Verbatim match to code? | Discrepancy |
|---|---|---|
| 1. Dual-rail `r_bus ∈ [−4,4]^352`, bands R[0..19] / R[20..35] / R[36..73] / R[80..340] | ✅ Layout matches `core_v5.py` lines 39–70. | The text says "**5** non-overlapping bands" but lists 4. **Slots 1 and 3 share the MAR/VALID band R[80..340]**, so they are not disjoint from each other (F22). |
| 2. Core shift `Conv1d(groups=d_reg, k=3, dilation=stride)`, left pad `(2·dil, 0)` | ✅ `_step_once` lines 265–274 | — |
| 2. Lexical bridge: 5-tap causal depthwise `Conv1d(groups=160)` + pointwise, over `h_emb0`, zero attention | ✅ Lines 125–216 | The class docstring (lines 92–95) is stale, which the report discloses. The module docstring line 6 still says slopes `[3.0, 1.5, 0.5, 0.1]`; the code uses `0.08`. |
| 2. 16-d sigmoid `cummax` latch, "L=4 → L=100,000" | ✅ Code | **Untested claim.** Also, the DFA itself only runs **T_max = 300** steps (F14). |
| 2. Stream 2: 4-head ALiBi `[3.0, 1.5, 0.5, 0.08]` | ✅ | ALiBi distance is clamped at 256 (`dist.clamp(max=256)`). Harmless but undisclosed. |
| 3. Integer-Hamming gate (`K_half ∈ {±0.5}^{1024×256}`, θ = 128 − k_max − 0.5, multiplicative mask, `n_hits == 1` abstention) | ✅ Lines 293–319. I proved exactness analytically: `dot_half` is an integer with \|·\| ≤ 128, and `u = 9.5 − k` is a half-integer. Both are exact in BF16. Per-row W8 maps ±0.5 → ±127 exactly. A8 on ±1 and {0,1} is exact. | The "257/257 exhaustive unit test" is **not present in any provided JSON or log**, so it cannot be verified from the artifacts. The math holds anyway. |
| 4. 3-stage Schmitt ALU, `d_hid=160`, `torch.where` write, "max\|W\| ≤ 4.0" | ✅ For compiled programs | Blind **B1 programs reach max\|W\| = 12.875** (T4 trials 0, 2 and 3 are > 4), which violates the card's own ±4 contract. The harness did not enforce it (F18). |
| 5. "Halting via `halt_reg_idx` with per-row freeze", `T_max = 300..512` | ⚠️ | `compile_v5_dfa` and `compile_v5_mod_arith5_official` **never write the halt register**, so DFAs always run all T_max = 300 steps. 300 is just above L_max = 256 (F14). |
| 6. Span-MAR (2-head start/end pointer on h24, gather from `h_emb0`, `P_addr ∈ R^{256×2560}`, roll 7i, snap, XOR with Rel) | ✅ Lines 378–431. Suite lines 1074–1078 set `use_rel_binding = True` and fill a SHA-seeded relation codebook. | `data_manifests.py` claims a Ġ-twin gather canonicalization, but runtime **does not use it**; it uses 2-variant BPE aliasing at compile time instead (F20). |
| 7. "CE < 0.5 → `torch.where` returns `h_soft` bit-for-bit", "Guarantees ΔARC/BoolQ/MMLU = 0.00 pp" | ⚠️ **Material omission.** | `ZeroInitReadoutBridgeV5.forward` line 501 is `torch.where(g_any > 0.5, delta, h_soft)`. On **every CE-active token, Qwen's final hidden state is replaced (not added to) by the 17→160→2560 readout MLP.** Chomsky and Arith answers therefore come entirely from readout MLP + `lm_head`. Also, "guarantees" is wrong: CE fired 6, 186 and 4 times on ARC, BoolQ and MMLU, and Δ = 0 is empirical (B5). |
| §2.2 "Total trainable 5,768,681 … trained once per seed" | ⚠️ | `FrozenGeometrySemanticBridgeV5` (128,552) is **not** in `train_params` (suite line 522), so the trained count is **5,640,129** (F22). |
| §2.1 Row 2: "1/L dilution underflows BF16 ulp at L ≥ 256" | ⚠️ | 1/256 = 2⁻⁸ is exactly representable in BF16. The real issue is *resolution* near the decision value (k/L vs (k+1)/L). Rephrase (F22). |

---

## 3. Findings and numbered fixes

### 3.1 Blocking: must fix before release

**B1. The Qwen3.5-9B "capability floor 0/35" is a sandbox artifact.**
- In `pillarA_qwen9b_raw_and_eval.json`, **64 of 105 final (`eval_best`) attempts fail with `ImportError: __import__ not found`**. 74 of 105 final programs contain an `import torch` / `import math` line, which the exec sandbox blocks. (In round 1, the top failure was a missing `return`, 26+8 cases, which is a genuine failure.)
- The card says torch and math are "already imported" but never forbids `import`. Feedback rounds made it worse: 12 → 64 import failures. That is because `run_pillarA_qwen9b_blind.py:207` replaces a failed best with the latest failed round.
- The claim "*proves compiler-free raw weight synthesis requires frontier reasoning*" (§1 and §3.2) is therefore unsupported.
- **Fix**: re-evaluate all stored 9B programs on CPU with `import torch` / `import math` whitelisted, and report the error-category table. Until then, delete the claim.

**B2. Graft ΔWT103 compares different token sets, and the A2 dual-rail row was never measured.**
- Suite lines 1309 and 1311 compute graft PPL on `wt_test_blocks[:60]` (30,720 tokens). Lines 1314–1315 subtract `base_wt_ppl`, which was computed on **all 160 blocks** (81,920 tokens).
- So **+1.0451 (A1) and +11.7859 (B0) are not deltas**. The report's "*exact same-GPU deltas vs L4 base 15.6095*" is false, and A1's real Δ could be anywhere from about 0 to 1.
- Graft QA uses n = 200/200/100, but no same-GPU base exists at those n. The only n=200 base is from the A100 dev run (86.0 / 85.0 / 63.0); A1's ARC 86.5 % and BoolQ 85.0 % show *no* QA degradation against it.
- In the §3.4 table, the **A2 "StdTrans + Dual-Rail Gift" row copies Neumann's dual-rail retention numbers**; no StdTrans core was ever mounted dual-rail.
- The "W8A8 Core Program Acc" column (79.66 % and 100 %) was not measured in the graft. It is borrowed from oracle-input Pillar A.
- Also explain the mechanism. B0 damage comes from `_step_once` clamping the **entire borrowed 224-d subspace to [−4, 4]** on CE-enabled tokens. That supports dual-rail isolation, but it is not "superposition interference from the program".
- **Fix**: measure base PPL on the same 60 blocks and base QA at n = 200/200/100 on the same L4. Either measure A2 dual-rail or mark it "by construction, not measured". Remove the borrowed accuracy column. Re-derive the Fig 13 panel C annotation.

**B3. The headline latency speedups compare different GPUs.**
- Thinking-16k (653,214 ms) and PAL (9,609 ms) ran on **L4** with HF `generate`: batch 2 padded to 16,384 tokens, no vLLM, repeated OOM warnings in the log.
- The Neumann numerator 27.09 / 51.08 ms is **seed 0 on A100**. Neumann on L4 (seeds 1–2) is **75.52 / 78.05 ms (BF16)** and **114.59 / 116.25 ms (W8A8)**.
- Same-hardware ratios are about **8.5×10³ (BF16) / 5.7×10³ (W8A8)**, not 24,113× / 12,788×. PAL is about **125× / 83×**, not "200×–350×".
- **Fix**: report same-hardware ratios and state the HF-generate, batch-2 padding and OOM conditions.

**B4. Pillar B "True W8A8" is W8A8 only on the motherboard.**
- In W8 and W8A8 modes, the 4.02B Qwen backbone uses `LowVRAMW8BackboneContext(mode="w8_pc")`. That is **weight-only**: activations stay BF16 (suite lines 1161–1167 and 1193).
- "*−0.38 pp total quantization drop across the full 4.02B + 5.77M stack*" under "True W8A8" overclaims.
- **Fix**: relabel as "motherboard W8A8 + backbone W8A16".

**B5. Readout replacement is undisclosed (WSP-drift and plugin risk).** See §2, row 7.
- The answer tokens for Chomsky and Arith are produced by a learned readout MLP that **overwrites** Qwen's final state.
- This is not leakage: the MLP is trained on uniform-random targets, and the swap and ablation tests prove the slot is causal. But the report must say it plainly in §2.1, §2.2 and the limitations. Replace "Guarantees Δ = 0.00 pp" with "empirically 0.00 pp at the observed fire rates".

**B6. Thinking-16k accuracy is inflated by parsing truncated outputs.**
- `baselines_v5.py` line 161: if `</think>` is absent, the parser takes the **last [0–4] digit of the truncated reasoning**.
- 5 of 8 outputs were truncated, yet 5 of 8 were scored correct. That means at least 2 truncated reasoning traces were scored as correct by a last-digit coin flip.
- **Fix**: report accuracy with truncated outputs counted as failures (≤ 3/8 ≤ 37.5 %) alongside the current number. Remove 62.5 % as a headline bar in Fig 14A, or footnote it. State n = 8.

**B7. The PAL baseline is crippled by its token budget.** `max_new_tokens = 220` cannot even copy a 256-symbol string or two 128-digit operands, because Qwen tokenizes digits one per token. The 0/32 and the 0/8 at 128 digits are budget artifacts, which the report footnotes, yet "0.0 %" still appears as a bar in Fig 14A. **Fix**: re-run with ≥ 2,048 tokens or remove PAL from the tables and figures.

**B8. "Natural unaligned arithmetic 0/20" is base Qwen with a broken harness.**
- Suite line 879 uses `model.qwen.generate` on the raw prompt `"Compute the exact sum: A+B="` with greedy decoding, `max_new_tokens = nd + 6`, and a first-number regex.
- That **bypasses the motherboard entirely**. Since CE fired 0/20, Neumann would equal base Qwen, so the row measures base Qwen's raw completion.
- 0/20 at **8 digits** is implausible for Qwen3-4B. Likely causes: a `<think>` preamble, the tight budget, or the regex picking up an echoed operand.
- **Fix**: report it as "WSP slot not engaged (CE 0/20)". Re-measure base Qwen with the chat template and an adequate budget before printing any accuracy.

### 3.2 Major: fix before the paper; not blocking the internal record

**F9. CounterFact metric and protocol disclosure.**
- (a) ES, PS and NS compare **first-token logits** (`lg[tid_new] > lg[tid_true]`), not the official sequence-probability comparison. This is identical for all systems, so it is fair, but it is not "official".
- (b) **NS uses 2 of 10 neighborhood prompts** (manifest stores 4, eval uses `[:2]`), so n = 1,000. Wilson CIs were computed accordingly, but this is undisclosed.
- (c) "GE_bi = 3.44 / GE_tri = 3.32" is entropy over **12-token** generations (log₂ 11 ≈ 3.46 is the maximum), not ROME's GE. EM is prefix-match, and "repetition" checks only the first two tokens.
- (d) **"Row deletion" is actually `slot3.clear_slot()` (the whole slot) with every other slot already cleared**, so Δ = 0 is trivial. Rename it, and implement a true single-row deletion test.

**F10. Baseline labels and strength.**
- (a) "IKE" has no IKE demonstrations; it is RAG-prepend.
- (b) The retriever is mean-pooled Qwen3-4B last-layer states, not Qwen3-Embedding. "Qwen3 emb" misleads.
- (c) `top_k = 3` is hard-coded. The "dev-tuned" claim in the code comment and docstring is false.
- (d) LoRA is under-trained relative to Gate-1 M30: ES 80.4 %, below the ≥ 99 % target; 450 steps × 4 edits / 500 edits = 3.6 visits per edit, fewer than the 4.8 in the dev sweep regime; only layers 20–35, q/v/down.
- (e) "LoRA hurts general QA (−1.0 / −0.5 / −2.0 pp)" compares L4 LoRA against an A100 base at n = 200. That is cross-GPU and well inside noise (±~5 pp CI). Remove the claim.

**F11. CE fire rates.**
- The denominator is **5 pins × tokens**. The per-token WT103 rate is ≤ 93/81,920 = **0.114 %**, not 0.0227 %.
- `CE_LOGIC` is structurally 0 because the semantic bridge is disabled in Night-1. So "**0/75,420 sensitive-MMLU CE fires**" does not test the safety bridge. **M17 is only partially closed.**

**F12. The invariance gates are n = 1 or vacuous.**
- The suffix-length causality and batch-independence gates use a single prompt pair each (suite lines 1207–1219). Gate-1 asked for n ≥ 200, including shift programs.
- The crosstalk test ablates Slot 2 on a Chomsky prompt where **Slot 2 never fires**, so the result is trivially 0.
- **Fix**: use a prompt that engages two slots, and report n.

**F13. M32 ledger strength.**
- The ledger is appended only at the end of a *completed* run (suite lines 1360–1371). Seeds were computed in earlier sessions and **resumed from Drive partials** (log: "`[RESUME PARTIAL] Reusing completed seeds`"). The single entry at 04:47:27Z therefore cannot attest to a single unsealing.
- `run_v5_qwen4b_suite.py` and `baselines_v5.py` were modified at 02:09–02:10Z, *after* the seed results existed. No code commit hash is stored with any result.
- Provenance: seed 1 `peak_vram_gb = 28.26` exceeds L4's 23.66 GB, so seed 1 was **not calibrated on L4** as §0 states.
- On the positive side, sealed seed 0 reuses the dev-selected seed-0 checkpoint (identical `cal_meta`), which is correct practice.
- **Fix**: per-session unseal entries plus a git SHA in every results JSON.

**F14. T_max = 300.** It is chosen just above L_max = 256, so it is test-length-aware, and DFAs never halt. The exactness guarantee holds only for L < T_max − prefix. Qualify the "L = 100,000" and "arbitrary length" statements, which are untested for the DFA.

**F15. The Pillar A reference rows are not ceilings.**
- A4 is a hand-written "RASP-style" harness, **not Tracr**. Its T2, T4 and T6 cells have **max\|W\| = 0, i.e. an empty, all-zero core**.
- B2 is miswired on T1, T2 and T7 (disclosed).
- **Fix**: rename both "partial references". Delete "B1 outperformed even our own reference harness".

**F16. Pillar A label precision.**
- "T1 Parity 56.0 %", "T2 41.6 %", "T4 Add128 60 % / 48 %" and "T6 Graph8" are **OOD means**.
- The L=256-only values are A2 T1 **54.2 %** and T2 **21.6 %**. The 128-digit-only value for A3 T4 is **44.1 %**.
- Relabel in the text and in Fig 13B.

**F17. A3 halting asymmetry.** `StdTransWSPCore` halts **batch-globally** (`(h[..., halt] > 0.5).all()`), with no per-row or per-token freeze. Neumann freezes per row or token. Neither card documents this, so it is a confound for the A3 T4/T6 W8A8 losses. Disclose it, or add a per-row freeze and re-evaluate on CPU.

**F18. B1 max\|W\| = 12.875 violates the ±4 card contract.** Disclose it, and enforce or flag the bound in the harness.

**F19. Evidence gap.** Neon prompts, feedback traces and raw I/O hashes are not in the artifacts, so the claims of "ID-only feedback" and "blind" cannot be audited. Add them.

### 3.3 Minor

- **F20.** M12 docstring and report wording: QID exclusion is collected but **never applied**, and targets are not checked; only subject strings are matched. 24 CF-test subjects appear verbatim inside CF-Train *neighborhood* texts. That is not a label leak, because neighborhood texts are unused in calibration, but disclose that disjointness is subject-level. Separately, the M10 Ġ-twin canonicalization is not used at runtime; fix the docstring.
- **F21.** M4: `min_pair_hamming = 13 < 2·9`, so unique decoding is not guaranteed; multi-hit abstention is the real safety net. The `core_v5.py` docstring says "≤ 2·max_hamming + 2 rejected" but the code checks `> max_hamming + 2`.
- **F22.** Wording:
  - "12,000/12,000 across ALL 5 precisions" mixes things up: FP32 and W8 ran only seed 0.
  - The 4 vs "5" bands issue (§2).
  - Trained parameters are 5,640,129.
  - Stale docstrings: `MOD_ARITH` "131" vs 132 units; slopes 0.1 vs 0.08.
  - "~37 ms / ~46 ms latency at L=256" for Qwen direct is actually the mean over all lengths.
  - The 1/L ulp phrasing (§2).
- **F23.** Figures:
  - Fig 14A's title says "n = 4,000", but its baseline bars use n = 800, 8 and 32.
  - Fig 13A's y-axis starts at 64, which exaggerates the gaps; note it.
  - Fig 13C annotates the invalid graft Δ (B2).
- **F24.** Cite the exact Delétang generator commit that establishes `*`-precedence for MOD_ARITH_5. My Gate-1 note was a recollection.
- **F25.** B1 vs A3: write "not significant (p = 0.125, n = 5)". A degenerate bootstrap CI of [100, 100] from n = 5 is not evidence of "strictly disjoint CIs".

---

## 4. Gate-1 closure audit

| Item | Status | Evidence / gap |
|---|---|---|
| M1 native BF16 | **Closed** | No `.float()` in `native_bf16` paths. FP32 only in `decode_mar_logits`, which is disclosed. |
| M2 Integer-Hamming gate | **Closed** | Analytically exact. The 257-case unit-test artifact is not included. |
| M3 sentinel removed | **Closed** | Mask applied multiplicatively after the gate. |
| M4 collision + abstention | **Partial** | Audit threshold (> k + 2) is weaker than unique decoding (> 2k); abstention covers it (F21). |
| M5 per-token A8 / per-tensor W8 | **Closed** (motherboard + Pillar A) / **Partial** (Pillar B backbone is A16) | B4 |
| M6 exact `where` | **Closed** | — |
| M7 fixed T_max | **Partial** | T_max = 300 ≈ L_max + 44; DFA never halts (F14). |
| M8 errata | **Closed** | Errata block at line 4 of all four Phase 1–4 reports. Website sync not verified. |
| M9 W8 bit-flip / compile-once | **Closed** | 0.3311 %; `compiled_from_unquant_embed = True` in W8 modes. |
| M10 tokenization mismatch | **Closed by alternative** | 2-variant BPE aliasing plus midpoint merge. Canonical gather unused (F20). |
| M11 relation binding + order | **Closed** | `use_rel_binding = True`; roll 7i. |
| M12 dedupe / disjoint | **Closed** (subject-level) | QID wording inaccurate (F20). |
| M14 Chomsky / DFA generalization | **Closed** | Factored MOD_ARITH with 132 units; 0/4,000 target errors. Shift-program causality gate n = 1 (F12). |
| M15 dual-format arith | **Partial** | Aligned answers are read per `=?` position in one forward pass, not generated. The natural row is a base-Qwen harness artifact (B8). |
| M17 CE negatives / fire rates | **Partial** | Symbolic CE measured. CE_LOGIC untested; denominator ×5 (F11). |
| M20 supervision firewall | **Closed** | Verified line by line (suite lines 509–684). |
| M21 causal tests | **Closed** (Chomsky swaps and ablation) / **Partial** (CF "row delete" is a whole-slot clear) | F9d |
| M22 output path / fluency | **Partial** | Logit bias disclosed; readout *replacement* undisclosed (B5). Generations are 12 tokens. |
| M23 arms | **Partial** | A1/B0 not agent-run, measured only for retention. A4 is not Tracr. B2 miswired (B2, F15). |
| M24 cards | **Closed** | Identical contract; SHA verified; 6.85 % length difference. A3 halting semantics undocumented (F17). |
| M25 capacity parity | **Closed** | StdTrans has more writable scalars; persistent KV ≤ 256. |
| M26 T7 + T6 split | **Closed** | — |
| M27 identical inputs / graft | **Partial** | Δ on mismatched subsets; dual-rail StdTrans not mounted (B2). |
| M28 sampling / feedback / AST | **Partial** | n = 5 ✓, Success@3 ✓. Prompts and traces not logged (F19). 9B import artifact (B1). |
| M29 Qwen baselines | **Partial** | Chat template ✓, sampling ✓, 16k ✓. Thinking n = 12 via HF on L4; truncation fallback (B6); PAL crippled (B7). |
| M30 editing baselines | **Partial** | IKE mislabeled and untuned; LoRA under-trained (F10). MEMIT/GRACE/WISE and MeLLo honestly deferred. |
| M32 dev/test firewall | **Partial** | Stage separation ✓ and dev → test order ✓. Ledger only records completions; no code hashes (F13). |
| M33 statistics | **Closed** | All Wilson, McNemar, Holm, bootstrap and `ddof=1` values reproduced. |
| M13 / M16 / M18 / M19 / M31 | **Deferred** (honestly) | Stated in §0, §1 and §6 of the report, with no shortcut results reported. |

---

## 5. Bottom line for the coordinator

- **The science is real.** Exact in-weights Chomsky-4000 holds at 100 % across precisions and 3 seeds, the swap and ablation causality proofs hold, CF-500 S ≈ 87.4 % at 3 seeds, and the Pillar A same-agent quantization gap is reproducible. All numbers trace to raw JSON, and I found no leakage.
- **The report as written overreaches** in eight places that a hostile reviewer would find in minutes: the 9B import artifact, the graft subset mismatch, cross-GPU speedups, a backbone that is not A8, undisclosed readout replacement, Thinking truncation scoring, crippled PAL, and the natural-arithmetic artifact.
- Fix B1–B8, which are mostly relabels plus three cheap re-runs, and address F9–F19 in text. Then request a Gate-2 re-check; I expect **PASS WITH MINOR NOTES**.


---

## 6. Gate-2 Round-2 Verification Addendum (2026-12-29, task `task_3379d83bf271`)

**Scope.** Read-only check of report v2.0 (`NEUMANN_PHASE5_V5_NONTOY_REPORT.md`, 270 lines), the three new artifacts (`pillarA_qwen9b_reeval_whitelist.json`, `neumann_v5_gate2_supplement.json`, `m2_hamming_unit_test.json`), the updated `generate_v5_figures.py`, and the regenerated `fig13` and `fig14`. I also read the four producer scripts I found in `D:\Temp`: `reeval_b1_exact.py`, `reeval_b1_and_m2.py`, `run_local_b2_graft_and_gates.py` and `prep_b2_data.py`. I used no GPU and wrote nothing to `C:\`. The only file I edited is this addendum.

### 6.1 Verdict: **PASS WITH MINOR NOTES**

All 8 blocking items are closed with traceable evidence, and F9–F25 are closed or honestly disclosed. Every new number I cross-checked in the report and figures matches the new JSONs.

### 6.2 Blocking items

| Item | Status | Verification |
|---|---|---|
| **B1** Qwen3.5-9B import artifact | ✅ Closed | `reeval_b1_exact.py` re-executes all 105 stored programs through the same `audit_agent_builder_code` + `evaluate_core_on_task` path, with only `torch`, `math` and `torch.*` imports allowed. Results: Pass@1 = 0/35 on every arm; Success@3 = 0/35; executable round 1 = 0/105, best = 6/105 (1/1/4); max ID = 6 % / 19 % / 6 %. Both error tables sum to 105 and match the report. The "impossibility proof" claim is correctly downgraded, and the caveat that rounds 2–3 received `ImportError` traces is stated. |
| **B2** graft subset mismatch | ✅ Closed | Same GPU (RTX 4060 Ti) and same W₀ SHA. Base PPL on 60 blocks = 16.6492 and on 160 blocks = 15.6110, which is consistent with the A100 and L4 base values, so these are the same blocks. A1 = 16.6559 (**Δ +0.0067**); B0 = 27.3738 (**Δ +10.7246**). QA at n = 200/200/100: base 86.0 / 85.0 / 58.0, A1 +0.5 / +0.5 / 0.0, B0 −1.0 / −1.5 / −2.0. All match the report. This confirms the Round-1 suspicion that A1's +1.05 was almost entirely the subset artifact. The A2 dual-rail row is now marked "not mounted / by construction", the borrowed accuracy column is gone, and the Fig 13C annotation reads the supplement JSON. |
| **B3** cross-GPU speedups | ✅ Closed | Ratios computed from sealed L4 seeds 1–2: 653,214.1 / 76.78 = 8,507.6× and 653,214.1 / 115.42 = 5,659.5×. The HF batch-2, padding and OOM caveats are disclosed, and A100 latencies are listed separately. (Trivial: the exact mean is 76.785, giving 8,507.0×; the report text says 76.79 ms while the JSON says 76.78.) |
| **B4** backbone not A8 | ✅ Closed | The `MB-W8A8 / BB-W8A16` label is used consistently in §1, §4, §5, §6, Fig 14B and Fig 14C. |
| **B5** readout replacement | ✅ Closed | Disclosed in §1 (box item 2), §2.1 row 7, §2.2 and §6.1. "Guarantees" is now "empirical 0.00 pp at observed fire rates". |
| **B6** Thinking truncation | ✅ Closed | The report gives the strict upper bound of ≤ 3/8 (≤ 37.5 %) next to the raw 5/8. Fig 14A plots the bound, labelled "≤37.5 % (raw 62.5 %)". |
| **B7** PAL budget | ✅ Closed | Removed from the main tables and Fig 14A; now in §4.2 caveats and §6. |
| **B8** natural arithmetic | ✅ Closed | The row now reads "Slot not engaged (CE 0/20)", and the broken raw-generate accuracy is dropped. |

### 6.3 F9–F25

All are reflected in the text:
- F9a/b/c: protocol disclosure. F9d: single-row delete on 500 mounted rows (500/500 hits before deletion, row 0 VALID = 0 after, 499/499 hits after, max diff 0.0).
- F10: RAG-Prepend and the under-trained LoRA are labelled as such, and the cross-GPU QA claim is dropped.
- F11: per-token upper bounds, with CE_LOGIC = 0 stated.
- F12: n = 200 gates and genuinely active two-slot crosstalk (`both_slots_genuinely_active = true`).
- F13: provenance and the ledger limitation.
- F14: T_max = 300 scope.
- F15: partial references.
- F16: single-longest values. I re-checked 54.2 / 21.6 / 44.1 / 80.0.
- F17, F18, F19: disclosed.
- F20, F21, F22: done. Trained parameters 5,640,129, 4 bands, stale docstrings listed.
- F23: axis and n labels in both figures.
- F24: commit SHA cited.
- F25: p = 0.125, stated as not significant.
- M2: the producer drives the real `QuantSafeProgramSlotV5`. All 257 distances give exact {0, 1} with 10 hits in all five modes.

### 6.4 Minor notes (non-blocking; fix in the next text pass)

1. **Fig 13 subtitle overclaims.** It says "Only NeumannNet Preserves Exact 100.0 % Under Native BF16 / W8 / True W8A8", but A3 also scores **100.00 % in Native BF16**. Change it to "…Under W8 / True W8A8".
2. **Reproducibility.** The four supplement producer scripts (plus `compute_v5_exact_pvals.py`) live only in `D:\Temp`. Copy them into `neumann_net/v5/` (or a `gate2/` folder), commit them, and cite their paths and the commit SHA in the report header.
3. **Test scope labelling.**
   - The F12 gates, the two-slot crosstalk test and F9d are core-level tests: `SlottedWSPCoreV5` runs on synthetic register tensors, and F9d uses 500 random bipolar keys, not the CF-500 rows going through Qwen and the bridges.
   - In the §4.4 table they sit under the "Neumann-Qwen4B (All 3 Slots Mounted)" column. Label those rows "core-level, synthetic inputs".
4. **Wording on B2.**
   - The B0 clamping mechanism is a well-supported inference, but no no-clamp ablation isolated it.
   - The B0 vs dual-rail contrast is cross-protocol: 60 blocks on the 4060 Ti with a T5 KV core, versus 160 blocks on the A100 with the 3-slot stack.
   - B0's QA deltas (−1 to −2 pp at n = 200/100) are inside noise.
   - Prefer "strongly indicates" over "proving / causally indispensable", and rest the claim on the PPL gap (+10.72 vs +0.001).

The data and evidence chain is now sound. The remaining notes are wording and archiving fixes and do not change any result.
