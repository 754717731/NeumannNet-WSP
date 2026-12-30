# NeumannNet v6.0 Technical Report (v2.1 — Complete Gate-2 Closure & Per-Case Evidence Edition)

**Version**: `v6.0` (Report `v2.1`, closing ALL 14 Round-1 & Round-2 audit findings `F01`–`F14` from `neumann_net/v6/INDEPENDENT_V6_FINAL_AUDIT.md`)  
**Immutable Baseline Preservation**: Permanent Git tag `v5.4-gate2-pass-baseline` (`d9e3563`) preserves all 37 tracked `neumann_net/v5/` and `results/colab_v5_qwen4b/` files unmodified (Git blob contents identical; local Windows checkout reflects `core.autocrlf=true` CRLF on 17 JSON/JSONL files, 20 byte-identical).  
**Target Living Backbone**: Frozen `Qwen/Qwen3-4B` (`4,022,468,096` parameters, streaming SHA-256 `91e6502c7b75f2011e35650e5c275b3b3be9743edae1acf8e295d64007760f57`, verified unchanged before and after every cloud run).  
**Cloud Execution**: NVIDIA L4 (`24 GB`, sealed suite + closure Sections 1–6) and NVIDIA A100-SXM4-40GB (Round-3 micro-closure patch: recursively purged SVD + tokenized negation-aware MQuAKE + per-case SSDR/NS trace exports), via Colab Local Pilot (`--auto-stop`, zero local GPU runs).  
**Authoritative Raw Artifacts & Provenance Chain**:
- `results/colab_v6_qwen4b/neumann_v6_sealed_test_results.json` & historical Round-1 ledger `results/colab_v6_qwen4b/test_eval_ledger.json` (3-seed sealed suite; seed 0 covers all 5 simulated precision lanes, seeds 1–2 cover `native_bf16` and `MB-W8A8 / BB-W8A16`)
- `results/colab_v6_qwen4b/closure/neumann_v6_gate2_closure_results.json` (`sha256 = edaebcca100be24f1522786cb2835c307d22558ebc449dbdbf1129b952239f50`, live L4 closure Sections 1–6) + `closure_ledger.json` + `cf_key_banks_packed.json` (`sha256 = fba493add9a3782e551f02275c039d2c45e4191afa871b31be0cd247e1e83705`) + `cf_m22_generations_trace.jsonl` (`sha256 = 291033090199fbfdf5507f9273b02fe900af51d07921151ea0d7d36d2d616b4e`)
- `results/colab_v6_qwen4b/r3_patch/neumann_v6_r3_patch_results.json` (`sha256 = 60488c9303d6607f...`) & Historical R3 Cloud Measurement Ledger `results/colab_v6_qwen4b/r3_patch/r3_patch_ledger.json` (untouched historical record of the A100 R3 run; current post-R3 source/lockfile/report/figure release hashes are bound in **`results/colab_v6_qwen4b/r3_patch/release_manifest_ledger.json`**, see §5):
  - `purged_svd_3200_entities.json` (`3,200` recursively purged SVD entities + 10-way `0`-overlap report; `sha256 = c9d2761e9cbe9b47e49a460e3878c5e09a3ce6112a798ea50211ce122bc53980`)
  - `mquake_v6_per_case_trace_r3.jsonl` (`442` per-case generations + tokenized negation-aware decisions & match/rejection reasons; `sha256 = 58292ff7cf092d0f976de45e075af0d141e25cfdb252f9e871b0ec6bf6416289`)
  - `cf_ns_per_case_trace.jsonl` (`1,000` per-prompt CounterFact NS records with exact `base_bf16`, `base_w8`, `m500_w8`, `m2000_w8` logits, ties, `slot3_valid`, `pred_rel`; `sha256 = 4c541271e7fd424e7c8db50f805994ffd495a77b4fa7657b2b127de2aff4344f`)
  - `cf_ssdr_34rel_per_case_trace.jsonl` (`340` per-prompt stratified 34-relation SSDR records for `M=500` and `M=2,000`; `sha256 = 3abedde501f18e44fed61a32b25cf6d0a010c20463f29fdf61c2c63e2c42e6bf`)
- `results/v6_probes/neumann_v6_all3_probes_results.json`, `results/v6_probes/rsi1/neumann_v6_rsi1_results.json`, `results/v6_probes/rsi2/neumann_v6_rsi2_results.json`, `results/colab_v5_qwen4b/neumann_v5_sealed_test_results.json`

---

## 1. Executive Summary

Starting from the Gate-2 audited **NeumannNet v5.4** baseline (`5,768,681` total trainable motherboard parameters), we derived three mathematically principled algebraic operator upgrades that **reduce trainable motherboard parameters by `-1,315,840` (`-22.81%`)** (`5,768,681 -> 4,452,841` total = `0.1107%` of `Qwen3-4B`; `4,324,289` active calibrated = `0.1075%`, with `128,552` uncalibrated `sem_bridge` parameters retained for Slot 0 compatibility). Zero trainable parameters are added by `CanonHadamardScanBridgeV6` (`0` params) or `OrthogonalSubspaceWriteBackV6` (`0` params; `17.25 MB` FP32 buffer storage alongside `21.87 MB` primary core buffers).

![Fig 0: NeumannNet v6.0 Dual-Rail Architecture & Micro-Modules](../figures/fig0_neumann_v6_architecture.png)

![Fig 15: NeumannNet v6.0 Three Algebraic Upgrades & Closure-Verified Scorecard](../figures/fig15_neumann_v6_breakthroughs.png)

| Benchmark / Invariant (Exact Scope & Provenance Labeled) | `NeumannNet v5.4` (Measured) | `NeumannNet v6.0` (Measured) | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **Motherboard Trainable Params** (total / active calibrated) | `5,768,681` (`0.1434%`) | **`4,452,841` / `4,324,289`** (`0.1107%` / `0.1075%`) | **`-1,315,840` (`-22.81%`)** (`scan_bridge=0`, `oslw=0`; `+17.25 MB` OSLW buffers) |
| **Active-Path `native_bf16` Float Upcasts (`F14`)** | `1` (`decode_mar_logits`) | **`0`** (`51` reg. / `21` exec. incl. active scan, uncached decode, active OSLW) | Exact `1/16 = 0.0625` BF16 scaling eliminates last FP32 arithmetic island |
| **`M2` Integer-Hamming Bipolar Gate (all 5 simulated lanes)** | `257/257` | **`257/257`** (`fp32, native_bf16, w8_pc, w8_pt, w8a8`) | Exact `{0, 1}` across all Hamming distances `0..256` |
| **Chomsky 4 Official Tasks `L=5..256`** (`4,000` ex., 3 seeds, L4) | `100.00% ± 0.00%` | **`100.00% ± 0.00%`** (`BF16/W8`, 3s; s0 all 5 lanes) | `12,000/12,000` evaluations exact (`4,000` unique examples × 3 seeds) |
| **Chomsky Ultra-OOD `L=512(511) & L=1,024(1,023)`** (`400` ex., L4) | **Live 4-task closure: `0/160` (`0.00%`)** (`0/20` all 8 cells) | **Live closure: `160/160` (`100.00%`)**; **3-seed sealed: `100.00% ± 0.00%`** (`1,200/1,200` evals) | **`+100.00 pp`** across ALL 4 tasks incl. `EVEN_PAIRS` (`51.2×` train max `L=20`) |
| **Aligned BCD Addition (`8..128d`, `256d/512d` Random & Worst-Carry)** | `8..128d`: `100.00%`; `rnd 256d/512d`: `25/25`; **`512d` worst carry `999...9+1`: `0/5` (`0.00%`)** | **3-seed sealed `8..512d`: `100.00% ± 0.00%`**; **`512d` worst carry: `5/5` (`100.00%`)** | Ripple `T_max=300` fails when carry chain `>300`; Kogge–Stone exact in `⌈log2 d⌉` stages |
| **True Full-System Synced Latency (`MOD_ARITH_5`, `255` ch / `258` tok, L4)** | `369.17 ± 2.90 ms` (BF16) / `906.80 ± 6.26 ms` (W8) | **`85.34 ± 1.10 ms`** (BF16) / **`117.27 ± 0.48 ms`** (W8) | **`4.33×`** (BF16) / **`7.73×`** (`MB-W8A8 / BB-W8A16`, actual v5.4 vs v6.0 wrappers) |
| **Sealed `CounterFact M=500` (`MB-W8A8 / BB-W8A16`, 3 seeds, L4)** | `S = 87.36% ± 0.28%` (`997` rows, `minH=13`) | **`S = 90.21% ± 0.15%`** (`683` rows, `minH=92`, `0` viol.) | **`+2.85 pp`** (`PS: 87.10% -> 93.13%`, `-31.5%` rows); packed-bank `minH=92` verified on CPU |
| **Sealed `CounterFact M=2,000` (`MB-W8A8 / BB-W8A16`, 3 seeds, L4)** | Probe-2 `add_v5`: `3,978` rows, `all_minH=13` (`cross=21`, `158` all-row viol. at `2k=18`, `0` cross-subj viol.) | **`S = 90.17% ± 0.15%`** (`2,740` rows, `minH=52`, `0` viol.) | **`-0.04 pp`** across `4×` scale; 34-rel stratified `SSDR = 4/340` (`1.18%`, per-case trace exported) |
| **`M21` Full-Path Surgical Deletion (`M=500`, First/Middle/Final, `F01`)** | N/A (v5 pointer) | **`0.000000`** across **ALL `499/499`** survivors, delete revert, & restore (BF16 & W8, L4) | Fixed `write_scan_mar` via `index_select(0, act_idx)`; verified live on `rec 0`, multi-row `rec 200`, `rec 499` |
| **E2E 0-CoT `MQuAKE Cat-B` 2-Hop Full Pool (`n=240`, R3 Purged SVD + Fixed Matcher, A100)** | Base `4/240` (`1.67%`) / **Actual v5.4 `5/240` (`2.08%`)** | **BF16 `123/240` (`51.25%`)** / **W8 (incl. Q) `124/240` (`51.67%`)** | Cond. (`n=163`): Base `0/163`, v5.4 `1/163` (`0.61%`), v6.0 W8 **`114/163` (`69.94%`)**; McNemar `p = 9.18e-35` (full) |
| **E2E 0-CoT `MQuAKE Cat-B` 3-Hop Disjoint (`n=202`, Unseen, R3 Purged SVD + Fixed Matcher, A100)** | Base `2/202` (`0.99%`) / **Actual v5.4 `2/202` (`0.99%`)** | **BF16 `38/202` (`18.81%`)** / **W8 (incl. Q) `40/202` (`19.80%`)** | Cond. (`n=64`): Base/v5.4 `0/64`, v6.0 W8 **`35/64` (`54.69%`)**; McNemar `p = 7.28e-12` (full) |
| **Base-LLM Retention (All 4 Banks Mounted Incl. Active OSLW, L4, `F10`)** | No OSLW: `ΔWT103 +0.0010` | No OSLW: `ΔWT103 +0.0044`, `QA 0.00`; **With Active OSLW**: `ΔWT103 +0.0458`, `ΔFW +0.0222`, `ARC -0.20 pp`, `BoolQ/MMLU 0.00 pp` | Natural-text OSLW fires `0.024%–0.062%`; **caveat**: unrelated same-subject Q changed `39/40`; synced unmount `1.880 ± 0.025 ms` |

---

## 2. Mathematical First Principles, Minimal Operator Primitives & Precision Map

Each upgrade starts from an exact mathematical bottleneck, is expressed as a `<= 20`-line algebraic core primitive (while full compiler, validation, and integration scaffolding naturally spans hundreds of lines), and was tested against falsifiable numerical predictions prior to sealed benchmarking.

### 2.1 Upgrade 1 — `O(log2 T)` Parallel-Depth Dyadic Semigroup-Scan Core (`neumann_net/v6/core_v6.py`, `+0` trainable params)

- **Root Failure in v5.4**: `QuantSafeProgramSlotV5` ran fixed `dilation=1` shift convolution inside a loop capped at `T_max = 300`, imposing a hard `O(T)` parallel-depth cliff for any DFA sequence exceeding `L = 300` (`0/160 = 0.00%` across all 4 live Chomsky tasks at `L = 512(511) / 1,024(1,023)`) and any BCD addition carry chain exceeding `300` digits (`0/5` on `512d` `999...9 + 1`), alongside high linear inference latency (`369.17 ms` BF16 / `906.80 ms` W8 full-system on L4 at `L=255` chars / `258` tokens).
- **Algebraic Isomorphism (Blelloch / Kogge–Stone Semigroup Prefix Scan)**: Every regular-language DFA and carry-propagation circuit induces a finite associative transition semigroup $(S, \circ)$ (cyclic group $\mathbb{Z}_m$ for `PARITY` / `CYCLE_NAV_5` / `COUNT_1_MOD_3`; 4-element rectangular band `(first, last)` for `EVEN_PAIRS`; closed $3\times 3$ upper-triangular affine monoid over $\mathbb{Z}_5$ for official `*`-precedence `MOD_ARITH_5`; carry-generate/propagate `(G, P)` monoid for Kogge–Stone 4-bit BCD addition).
- **Complexity Distinction (`F14`)**: Doubling `cur_dil = scan_stride << (step_i - 1)` for `⌈log2(⌈T / scan_stride⌉)⌉` stages reduces **parallel scan depth** from `O(T)` to **`O(log2 T)`** (total tensor element-work per scan is `O(T log2 T)` across `T` positions, and the frozen Transformer backbone retains standard causal attention complexity). Slot buffer rows keep the same `5,120` total rows redistributed `[256, 256, 256, 4096, 256]` (`21,868,545` bytes vs `21,868,460` bytes in v5.4).
- **Core Probe Breakdown (`results/v6_probes/neumann_v6_all3_probes_results.json`, `F03` lanes split)**:
  - **Step-by-step litmus (`MOD_ARITH_5`, `L=255`, native BF16)**: `linear_v5_T300` stayed at `18.75%` through steps `1..255` before jumping to `100.00%` at step `256`; `dyadic_v6_logT` jumped directly to **`100.00%` at Step 9**.
  - **Core-level latency (`L=256 / L=2,048`)**:
    - `native_bf16`: `9.188 -> 0.256 ms` (**`35.89×`**) at `L=256`; `68.397 -> 2.926 ms` (**`23.38×`**) at `L=2,048`.
    - `w8a8` (simulated fake-quant): `29.100 -> 0.941 ms` (**`30.92×`**) at `L=256`; `402.913 -> 17.861 ms` (**`22.56×`**) at `L=2,048`.
  - **Core accuracy (`MOD_ARITH_5`, W8A8)**: `dyadic_v6_logT` stays **`100.00%`** at `L = 256, 512, 1024, 2048`; `linear_v5_T300` collapses to `18.75%` (`L=512`), `25.00%` (`L=1024`), `9.38%` (`L=2048`).

### 2.2 Upgrade 2 — Parameter-Free Canonical Hadamard Multi-Width `Span-MAR` (`neumann_net/v6/qwen_dualrail_v6.py`, `-1,315,840` trainable params)

- **Root Failures in v5.4**:
  1. **Sheppard Arcsine Superposition Collapse**: Summing projections before snapping (`sign(sum(roll(z_i, 7i)))`) correlates multi-token keys sharing tokens: in Probe-2 (`add_v5`, `M=2,000`, `k_max=9`, `2k=18`), `3,978` rows yield `all_min_hamming = 13`, `cross_subj_min_hamming = 21`, `158` all-row pairs violating `2k=18` (`0` cross-subject violations), and `M=500` sealed v5.4 yields `997` rows with `minH = 13`.
  2. **Noisy Learned Pointer Overhead**: `ZeroMemPointerBridgeV5` used `1,315,840` trainable parameters yet got distracted by Wikipedia paraphrase prefixes (`PS = 87.10%`).
  3. **Last `M1` FP32 Upcast Island**: v5.4 `decode_mar_logits` upcast `r_bus` to `.float()` inside `native_bf16`.
- **Minimal Algebraic Replacement (`CanonHadamardScanBridgeV6`, `0` trainable params)**:
  1. Map `c_ids = canon_table[input_ids]`, binarize each token to exact `z_bip ∈ {-1, +1}^256` *before* binding, and compute causal multi-width Hadamard products for `w ∈ {1..8}`:
     $$m(t, w) = \bigodot_{j=0}^{w-1} \operatorname{roll}\!\big(z_{\text{bip}}[t - w + 1 + j],\, 7j\big) \in \{-1, +1\}^{256}.$$
  2. Bind causal spans with `sym_bridge`'s predicted `Rel(r_t)` and query Slot 3 using **explicit active-row indexing** (`act_idx = torch.nonzero(slot3.hop_active_mask, as_tuple=False).view(-1); hk = slot3.hop_keys.index_select(0, act_idx)`, closing `F01`).
  3. **Pure Native-BF16 `decode_mar_logits`**: Using `1/sqrt(256) = 0.0625` (exact power of 2 in BF16) eliminates the final `.float()` arithmetic upcast (`0` non-BF16 float outputs across active scan, uncached decode, and active OSLW; `100/100` Top-1 on random unseen vocab tokens, `max_logit_diff = 0.25` vs FP32).

### 2.3 Upgrade 3 — Strictly-Causal Orthogonal Subspace Latent Write-Back (`OSLW`, `0` trainable params, `+17.25 MB` FP32 buffers)

- **Root Failure in v5.4**: Writing factual edits only at Layer 36 (`decode_mar_logits`) never informs intermediate layers; **live execution of actual `NeumannQwen4BV5`** confirms `1/163` (`0.61%`) on 2-hop conditional (`5/240 = 2.08%` full pool) and `0/64` (`0.00%`) on 3-hop conditional (`2/202 = 0.99%` full pool, identical to Base Qwen).
- **Ideal Algebraic Operator vs. Measured Finite-Precision Implementation (`F08`)**:
  - In **ideal real arithmetic** with exact orthonormal `Q_l ∈ R^{2560 × 256}` (`Q_l^T Q_l = I_256`), the projection
    $$h_l'[t] = h_l[t] + Q_l\big(c_{\text{new}} - Q_l^\top h_l[t]\big)$$
    is an in-subspace idempotent write-back.
  - **Finite-Precision Reality (NOT exact zero on active tokens!)**: In finite precision (`BF16` hidden states, BF16/W8A8 `Q_l` projections, BF16 return cast), active tokens incur small bounded orthogonal-complement and idempotence residuals, whereas **idle tokens (`enabled_flag == False` or `VALID == 0`) remain bit-exact `0.000000` passthrough**. Measured on real `Qwen3-4B` hidden states (`n=32`, `L8/12/16`) using the recursively purged R3 bases (`neumann_v6_r3_patch_results.json`):
    - `fp32` (with BF16 hidden return cast): `max_abs_ortho = 0.049690`, `mean_rel_ortho = 0.002104` (`0.21%`), `max_abs_idemp = 0.015625`, `mean_rel_idemp = 0.000567` (`0.06%`).
    - `native_bf16`: `max_abs_ortho = 0.054555`, `mean_rel_ortho = 0.002572` (`0.26%`), `max_abs_idemp = 0.125000`, `mean_rel_idemp = 0.003353` (`0.34%`).
    - `w8a8` (with genuine `q_linear` W8A8 fake-quant on BOTH `Q^T h` and `Q Δc`, `F06`): `max_abs_ortho = 0.065259`, `mean_rel_ortho = 0.006624` (`0.66%`), `max_abs_idemp = 0.318359`, `mean_rel_idemp = 0.027591` (`2.76%`).
- **RSI Diagnostics (`rsi1` & `rsi2`, Exact Raw JSON Numbers `F12`)**:
  - **Marchenko–Pastur SVD Sample Size (`rsi1`)**: Raising `CF-Train` SVD entities from `N=320` to `N=3,200` increased OOS explained variance across all 6 probed layers (`L8, L10, L12, L14, L16, L20`) by **`+11.54 to +14.30 pp`** (exact raw RSI-1 values: **`L12: 47.11% -> 61.41%` (`+14.30 pp`)**, **`L16: 57.72% -> 71.07%` (`+13.35 pp`)**), lifting `L12` 1-token W8 MQuAKE dev accuracy by **`+18.33 pp`** (`26/60 -> 37/60`).
  - **Tri-Layer `L8+12+16` OSLW vs. Full Replacement (`rsi1` / `rsi2`)**: On the 60-case dev subset, strictly-causal 1-token tri-layer `L8+12+16` OSLW reached `45/60` (`75.00%` BF16) / `44/60` (`73.33%` W8A8), outperforming tri-layer full 2,560-d replacement (`39/60 = 65.00%`) while single-layer `L12` non-causal full-span replacement reached `46/60` (`76.67%`).
  - **Recursively Purged SVD (`F05` R3 Patch)**: Re-fitting `Q_8, Q_12, Q_16` on `N=3,200` `CF-Train` entities **recursively purged of ALL top-level AND nested `single_hops`/`new_single_hops` answers, aliases, subjects, and targets** across `CF-Dev`, `CF-Test`, `MQuAKE 2-hop`, and `MQuAKE 3-hop` (`4,736` unique forbidden strings; machine-checked `0` overlap across all 10 role groups in `purged_svd_3200_entities.json`) yields clean OOS variance on `CF-Dev` of **`L8 = 39.89%`, `L12 = 61.07%`, `L16 = 70.78%`**.
  - **Random-Target Anti-Cheat (`rsi2` Part A)**: Training `SubspaceTransportV6` (`r=256`, `65,793` params) on `3,000` random English output targets paired with `CF-Train` prompt contexts (excluding exact `CF-Dev/Test` `target_new` strings) achieved `99.00%` Top-1 (`100.00%` ES) on `100` unseen random words and `94.74%` (`18/19`) Top-1 (`100.00%` ES) on unseen-target `CF-Dev`.
  - **Falsified Relation Gate (`rsi2` Part B)**: Zero-shot orthogonal-complement cosine relation gating failed (`pos = 0.1946` vs `neg = 0.1978`, `n=40`) and was discarded.

### 2.4 Operation-Level Precision & Quantization Simulation Map (`F06`)

All `w8_pc`, `w8_pt`, and `w8a8` lanes in this study are **numerical fake-quantization simulations** (round-clamp-dequantize executed via floating-point GEMMs, NOT hardware INT8 Tensor-Core packed kernels) designed to evaluate numerical robustness, not INT8 deployment latency:

| Operator / Component | `native_bf16` Lane | `MB-W8A8 / BB-W8A16` (`w8a8`) Lane |
| :--- | :--- | :--- |
| Frozen `Qwen3-4B` Backbone (`4.02B`) | Native BF16 weights & activations | Per-channel W8 fake-quant weights restored to BF16 (`LowVRAMW8BackboneContext`), BF16 activations (`BB-W8A16`) |
| `sym_bridge` & `read_bridge` linears/convs | Native BF16 | Per-channel W8 weights + per-token A8 fake-quant (`q_linear` / `q_conv1d`) |
| `DyadicProgramSlotV6` (`w1/w2/w3/w_out`, `hop_keys/vals`) | Native BF16 (`K_half ±0.5` exact integers) | Per-channel W8 weights + per-token A8 fake-quant (`q_linear` / `q_act_a8`) |
| `OrthogonalSubspaceWriteBackV6` (`Q^T h` & `Q Δc`, `F06`) | Native BF16 | **Genuine W8A8 fake-quant via `q_linear` on BOTH `Q^T h` and `Q Δc`** + pre-quantized W8 `c_new` |
| `CanonHadamardScanBridgeV6` (`p_addr` proj & `decode_mar_logits`) | Native BF16 (`1/16` exact scale) | FP32 projection/decode using W8-quantized `embed_weight` (`w=1..8` max Hamming drift `12 <= 16`, `0/500` failures) |
| RMSNorm / LayerNorm / `hard_step` / `cummax` | Native BF16 | FP32 elementwise math |

---

## 3. Complete Sealed, Gate-2 Closure & R3 Per-Case Results

### 3.1 Exact Disjointness & Scope Contracts (`F05`, `F12`, `F13`)

1. **Subject & Manifest Disjointness (`F13` literal statement)**:
   - `CF-Train`, `CF-Dev`, and `CF-Test` have **`0`** subject-to-subject overlap.
   - `MQuAKE 3-hop` (`202` rows) and `MQuAKE 2-hop` (`240` rows) have **`0`** normalized-subject overlap and **`0`** raw `case_id` overlap.
   - `MQuAKE 3-hop` and `CF-Train` have **`0`** normalized-subject overlap, **and `45` raw integer `case_id` collisions** (e.g., ID `1140` denotes `Pattern Recognition` in MQuAKE and `Bank Mellat` in CounterFact) because the two datasets assign integer IDs in independent namespaces. Raw cross-dataset integer IDs are **not** literally disjoint; all cross-dataset joins must namespace `(dataset, case_id)`.
2. **Direct Data-Flow Isolation (`M20`) vs. All-Role Recursive Purge (`F05`)**:
   - **Calibration direct data-flow isolation**: `sym_bridge` + `read_bridge` (`4,324,289` active params) receive strictly synthetic `L <= 20` random Chomsky sequences with random labels `0..4`, `<= 18` aligned digit pairs with random sum digits `0..9`, `CF-Train` relation prompts + `M22` post-target silence, and **zero** `CF-Dev`, `CF-Test`, or `MQuAKE` rows. Because CounterFact splits share object strings across subjects (`480/500 = 96.00%` of `CF-Test` `target_new` strings also occur as `CF-Train` targets, and `3` held-out subjects `Kuwait`, `Alberta`, `Florida` occur as `CF-Train` targets), calibration is certified for **direct split/subject data-flow isolation**, NOT literal zero string sharing across CounterFact target vocabularies.
   - **R3 Recursively Purged SVD (`purged_svd_3200_entities.json`)**: Explicitly purged of ALL `4,736` unique normalized strings appearing in ANY top-level or nested role (`subject`, `target_new`, `target_true`, `answer`, `new_answer`, `answer_alias`, `new_answer_alias`, `single_hops`, `new_single_hops`) across `CF-Dev`, `CF-Test`, `MQuAKE 2-hop`, and `MQuAKE 3-hop` — verified **`0`** intersections across all 10 role sets!
3. **Seed & Scope Coverage (`F12`)**: In `neumann_v6_sealed_test_results.json`, `seed 0` evaluates all 5 simulated lanes (`fp32, native_bf16, w8_pc, w8_pt, w8a8`), while `seeds 1, 2` evaluate `native_bf16` and `w8a8`. All closure and R3 patch runs are `seed-0` runs reusing saved Drive checkpoints (`neumann_v54_motherboard_seed0.pt` and `neumann_v60_motherboard_seed0.pt`).

### 3.2 Official DeepMind Chomsky Regular Languages (`L=5..1,024`) & Kogge–Stone BCD Addition (`8..512` Digits)

| Task Suite (SHA-256 Sealed Manifests; Actual Lengths Labeled) | `fp32` (s0) | `native_bf16` (3-seed) | `w8_pc` (s0) | `w8_pt` (s0) | `MB-W8A8 / BB-W8A16` (3-seed) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Chomsky 4 Tasks `L=5..256`** (`4,000` unique ex.; `12,000` 3-seed evals) | `100.00%` | **`100.00% ± 0.00%`** | `100.00%` | `100.00%` | **`100.00% ± 0.00%`** |
| **Chomsky Ultra-OOD** (`PARITY/EVEN/CYCLE` `512/1,024`; `MOD_ARITH_5` `511/1,023`; `400` ex.) | `100.00%` | **`100.00% ± 0.00%`** | `100.00%` | `100.00%` | **`100.00% ± 0.00%`** |
| **Aligned BCD Addition `8..128d`** (`500` unique ex.; `1,500` 3-seed evals) | `100.00%` | **`100.00% ± 0.00%`** | `100.00%` | `100.00%` | **`100.00% ± 0.00%`** |
| **Ultra-OOD Aligned BCD `256d & 512d`** (`50` unique ex.; `150` 3-seed evals) | `100.00%` | **`100.00% ± 0.00%`** | `100.00%` | `100.00%` | **`100.00% ± 0.00%`** |

- **Live Full-LLM Head-to-Head Closure (`NeumannQwen4BV5` vs `NeumannQwen4BV6`, Native BF16, L4, `F03`)**:
  - **All 4 Chomsky tasks at `L=512(511)` & `L=1,024(1,023)` (`n=20` per cell, `160` total)**: Actual `v5.4` (`T_max=300`) = **`0/20`** on every cell (`PARITY`, `EVEN_PAIRS`, `CYCLE_NAV_5`, `MOD_ARITH_5` → `0/160 = 0.00%`); `v6.0` Dyadic = **`20/20`** on every cell (`160/160 = 100.00%`).
  - **Aligned BCD `256d` & `512d` (Random vs. Worst-Case Carry Chain `999...9 + 1`)**: Both `v5.4` and `v6.0` score `25/25` on random `256d`, `5/5` on worst-carry `256d` (`256 < 300`), and `25/25` on random `512d`. On **`512d` worst-case carry chain** (`512 > T_max=300`), actual `v5.4` collapses to **`0/5` (`0.00%`)** while `v6.0` Kogge–Stone stays **`5/5` (`100.00%`)**.
- **True Full-System CUDA-Synced Latency (`F11`, `MOD_ARITH_5`, `255` expr chars / `258` prompt tokens, `10` warmups, `30` repeats, L4)**:
  - `native_bf16`: Actual `v5.4` wrapper `369.17 ± 2.90 ms` → Actual `v6.0` wrapper **`85.34 ± 1.10 ms`** (**`4.33×` faster**).
  - `MB-W8A8 / BB-W8A16` (inside `LowVRAMW8BackboneContext`): Actual `v5.4` wrapper `906.80 ± 6.26 ms` → Actual `v6.0` wrapper **`117.27 ± 0.48 ms`** (**`7.73×` faster**).
- **Zero-Retrain Causal Program Swaps (`MB-W8A8 / BB-W8A16`, Seed 0)**: `ODD_PARITY = 50/50`, `REV_CYCLE_NAV = 50/50`, unseen `COUNT_1_MOD_3 = 50/50`; ablated `PARITY = 29/50` (`58.00%`).

### 3.3 Sealed Real Wikipedia `CounterFact` Scaling (`M=500 -> 1,000 -> 2,000`) & Per-Case Audited Traces (`F01, F06, F07, F09`)

Evaluated on `cf_test_500_sealed.jsonl` (`500` unseen subjects; `ES/PS` first-token log-prob + `NS` on `2` neighbor prompts/record = `1,000` prompts). Slot 3 is compiled once from unquantized BF16 embeddings (`M9`).

| Scale `M` | Rows (`Overhead`) | `minH` (CPU Packed Verified, `0` Viol.) | Compile (`e2e` / `install-only`, s0 L4) | `native_bf16` (3-Seed `mean±sd`, L4) `ES / PS / NS / S` | `MB-W8A8 / BB-W8A16` (3-Seed, L4) `ES / PS / NS / S` | Stratified 34-Rel `SSDR (n=340, R3 Trace)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M = 500`** | `683` (`1.366×`) | **`92`** (`0`) | `786.26 / 1.763 ms` | `95.13±0.61 / 93.13±0.23 / 83.90±0.00 /` **`90.45±0.14%`** | `95.13±0.70 / 93.13±0.23 / 83.30±0.00 /` **`90.21±0.15%`** | **`4/340` (`1.18%`)** `[0.46%, 2.99%]` |
| **`M = 1,000`** | `1,370` (`1.370×`) | **`91`** (`0`) | `1,510.41 / 1.709 ms` | `95.13±0.61 / 93.13±0.23 / 83.90±0.00 /` **`90.45±0.14%`** | `95.13±0.70 / 93.13±0.23 / 83.30±0.00 /` **`90.21±0.15%`** | — |
| **`M = 2,000`** | `2,740` (`1.370×`) | **`52`** (`0`) | `2,949.36 / 2.752 ms` | `95.13±0.61 / 93.13±0.23 / 83.80±0.00 /` **`90.41±0.14%`** | `95.13±0.70 / 93.13±0.23 / 83.20±0.00 /` **`90.17±0.15%`** | **`4/340` (`1.18%`)** `[0.46%, 2.99%]` |

- **5-Precision Seed-0 Aggregate `S` (`M=500 / M=2,000`, L4)**: `fp32 = 90.61% / 90.57%`, `native_bf16 = 90.61% / 90.57%` (identical aggregate scores), `w8_pc = 90.31% / 90.27%`, `w8_pt = 87.12% / 87.09%`, `w8a8 = 90.37% / 90.33%`.
- **Baselines (`M=500`, W8A8)**: `v6.0` (`90.21% ± 0.15%`) beats `v5.4` (`87.36% ± 0.28%`, `997` rows, `minH=13`) by **`+2.85 pp`** (`PS +6.03 pp`: `87.10% -> 93.13%`), `RAG-Prepend` (`64.78%`) by **`+25.43 pp`**, and `LoRA + 50% Replay` (`53.48%`) by **`+36.73 pp`**.
- **Complete Multi-Token Key W8 Drift Audit (`F06`, `n=500` `CF-Test` subjects, `w=1..8`, L4)**: Overall mean Hamming drift = **`2.622`** bits, 95th percentile = **`6`** bits, overall max = **`12`** bits (`w=8` max = `12`), **`0/500`** exceed `k_max = 16`.
- **Per-Case Audited `NS`, Ties & `SSDR` (`F09`, 100% Independently Recomputable from Exported JSONL Traces!)**:
  - `cf_ns_per_case_trace.jsonl` (`1,000` rows, A100 R3 patch, strict `logit_true > logit_new`): `Base Qwen BF16` = **`833/1,000` (`83.30%`, `9` ties)**; `Base Qwen W8` = **`830/1,000` (`83.00%`, `5` ties)**; `v6.0 M=500 W8` = **`828/1,000` (`82.80%`, `5` ties, `2` Slot-3 triggers)**; `v6.0 M=2,000 W8` = **`827/1,000` (`82.70%`, `5` ties, `11` Slot-3 triggers)** — only `-0.20 pp` / `-0.30 pp` below Base Qwen W8. *(L4 closure recorded identical `2` / `11` Slot-3 triggers and `826` / `825` vs Base `828` with `7` ties due to minor L4 vs A100 BF16 reduction tie-flips; exact per-prompt logits and `slot3_valid` flags are persisted in `cf_ns_per_case_trace.jsonl` without speculating beyond recorded triggers.)*
  - `cf_ssdr_34rel_per_case_trace.jsonl` (`340` rows = `10` subjects × all `34` relations): **`4/340` (`1.18%`, Wilson 95% CI `[0.46%, 2.99%]`)** at both `M=500` and `M=2,000`.
  - `cf_m22_generations_trace.jsonl` (`40` rows, 12 tokens, L4 W8A8): Strict word-boundary target prefix match = **`39/40` (`97.50%`)**, unified 12-token adjacent repeat rate = **`3/40` (`7.50%`)** (`first_two_tok_repeat = 0/40 = 0.00%`), `bigram_entropy = 3.432`, `trigram_entropy = 3.322`.
- **`F01` Full-Path `M21` Surgical Deletion (`M=500`, `683` rows, L4 Closure Section 2)**: Deleting **FIRST (`rec 0`, row `[0]`)**, **MIDDLE multi-row BPE (`rec 200`, rows `[278, 279]`)**, and **FINAL (`rec 499`, row `[682]`)** records in BOTH `native_bf16` AND `MB-W8A8 / BB-W8A16` yields exact **`0.000000`** max logit diff across **ALL `499/499` surviving records** through the actual `model(...)` scan-to-core-to-logits path (`0/499` changed), exact **`0.000000`** revert to Base Qwen (matched `B=1`), and exact **`0.000000`** restoration (matched `B=1`).

### 3.4 End-to-End Strictly-Causal 0-CoT Multi-Hop `MQuAKE Cat-B` (`F02, F04, F05, F06, F08`, R3 Patch A100)

In R3 Patch Part 1, `Q_8, Q_12, Q_16` were fit on the **recursively purged `N=3,200` `CF-Train` pool** (`0` overlap across all 10 top-level and nested role sets, exported in `purged_svd_3200_entities.json`). Full edit banks were **pre-frozen BEFORE any generation or filtering** (`324` rows, `minH=96`, `0` viol. for all `240` 2-hop; `272` rows, `minH=55`, `0` viol. for all `202` 3-hop). Every candidate was scored with the **fixed tokenized negation-aware `_strict_answer_match_with_reason`** (unit-tested to reject `Londonderry`, `Parisian`, `It is not London`, `No, it is London`, `No. London`, `Neither Paris nor London`, and accept punctuation/aliases `London.`, `U.S.`, `Saint-Denis`), and ALL `442` generations + boolean decisions + reasons are persisted in `mquake_v6_per_case_trace_r3.jsonl`.

| MQuAKE Split & Denominator (Pre-Frozen Full Bank, Fixed Tokenized Negation Matcher, 0-CoT, A100) | Unmodified `Base Qwen3-4B` | **Actual Measured `NeumannQwen4BV5`** | `v6.0 OSLW` (`native_bf16`) | `v6.0 OSLW` (`MB-W8A8 / BB-W8A16` incl. W8A8 `Q`) | Paired Exact McNemar `p` (`v6 W8` vs `v5.4`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **2-Hop Full Pool Unconditional (`n = 240`)** | `4/240` (`1.67%`) `[0.65, 4.21]` | **`5/240` (`2.08%`)** `[0.89, 4.78]` | **`123/240` (`51.25%`)** `[44.96, 57.50]` | **`124/240` (`51.67%`)** `[45.37, 57.91]` | **`9.18 × 10⁻³⁵`** (`120` vs `1`) |
| **2-Hop Conditional (`n = 163`, down-hops known & base wrong)** | `0/163` (`0.00%` by constr.) | **`1/163` (`0.61%`)** `[0.11, 3.39]` | **`113/163` (`69.33%`)** `[61.87, 75.89]` | **`114/163` (`69.94%`)** `[62.51, 76.45]` | **`1.93 × 10⁻³⁴`** (`113` vs `0`) |
| **3-Hop Disjoint Full Pool Unconditional (`n = 202`, Unseen)** | `2/202` (`0.99%`) `[0.27, 3.54]` | **`2/202` (`0.99%`)** `[0.27, 3.54]` | **`38/202` (`18.81%`)** `[14.02, 24.76]` | **`40/202` (`19.80%`)** `[14.89, 25.84]` | **`7.28 × 10⁻¹²`** (`38` vs `0`) |
| **3-Hop Disjoint Conditional (`n = 64`, down-hops known & base wrong)** | `0/64` (`0.00%` by constr.) | **`0/64` (`0.00%`)** `[0.00, 5.66]` | **`34/64` (`53.12%`)** `[41.07, 64.82]` | **`35/64` (`54.69%`)** `[42.57, 66.27]` | **`5.82 × 10⁻¹¹`** (`35` vs `0`) |

- **Causality & Fluency**: L4 Closure `n=40` prefix-causality max diff = exact **`0.000000`** in BOTH `native_bf16` AND boxed `MB-W8A8 / BB-W8A16` on BOTH 2-hop and 3-hop. R3 unified 12-token adjacent repeat rate = **`0.00%`** on 2-hop (`0/240`) and `0.00%` BF16 / `0.50%` (`1/202`) W8A8 on 3-hop (`0.00%` on conditional subsets).

### 3.5 Simultaneous Base-LLM Retention (With & Without Active OSLW) & Hardware Gates (`F10`, L4)

| Configuration (Seed 0, Native BF16, Cloud L4) | `WT103` PPL (`81,920` tok) | `FineWeb` PPL (`20,480` tok) | `ARC-C` (`500`) | `BoolQ` (`500`) | `MMLU 10-Subj` (`500`) | Natural-Text OSLW Fires |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unmodified Frozen `Qwen3-4B` Base** | `15.6095` | `14.9585` | `87.60%` | `84.00%` | `68.00%` | — |
| **v6.0 Slots 2+3+4 Mounted (No OSLW)** | `15.6139` (`Δ +0.0044`) | `14.9740` (`Δ +0.0155`) | `87.60%` (`0.00 pp`) | `84.00%` (`0.00 pp`) | `68.00%` (`0.00 pp`) | `0` (unmounted) |
| **v6.0 ALL 4 Banks Mounted Incl. Active 240-Case OSLW (`F10`)** | **`15.6553` (`Δ +0.0458`)** | **`14.9807` (`Δ +0.0222`)** | **`87.40%` (`-0.20 pp`)** | **`84.00%` (`0.00 pp`)** | **`68.00%` (`0.00 pp`)** | `WT103: 51/81,920 (0.062%)`<br>`FW: 5/20,480 (0.024%)` |

- **Same-Subject Unrelated-Question OSLW Impact (`F10`, Mandatory Trade-Off Caveat)**: Despite low natural-text fire rates (`0.024%–0.062%`), asking `40` unrelated entity-identification questions (`"In 3 words, who or what is {subj}?"`) directly about mounted MQuAKE subjects triggered relation-unconditional OSLW on `40/40` prompts and altered **`39/40`** answers relative to Base Qwen.
- **Boxed Hardware Gates & Mixed-Prompt 2-Slot Crosstalk (`MB-W8A8 / BB-W8A16` inside `LowVRAMW8BackboneContext`, L4)**:
  - `n=200` suffix-length causality & batch-independence max diff = exact **`0.000000`**.
  - Mixed `Slot 2 (Arith) + Slot 4 (Chomsky)` prompts (`n=50`): BOTH `CE_ARITH` and `CE_FSM` fired in the same forward pass on `34/50` prompts; across all `50`, `r_bus` register isolation, `=`-token logits, and final-token logits were ALL exact **`0.000000`**. *(Concatenated `CounterFact + \nEval:` yielded `0/50` simultaneous Slot-3+Slot-4 trigger because appending `\nEval:` shifted relation-head context; toggling either slot showed `0.000000` crosstalk.)*
  - CUDA-synchronized full unmount (`n=10`): **`1.880 ± 0.025 ms`**, output diff vs Base Qwen = exact `0.000000`.

---

## 4. Honest Limitations & Scope Boundaries

1. **Simulated Quantization (`F06`)**: `w8_pc`, `w8_pt`, and `w8a8` evaluate numerical fake-quantization robustness (with backbone weights W8 / activations BF16); they do not establish hardware INT8 kernel speedups or compressed VRAM.
2. **Relation-Unconditional Mid-Layer OSLW (`F10`)**: Because zero-shot orthogonal-complement cosine relation gating was falsified (`0.1946` vs `0.1978`), mid-layer OSLW triggers on entity span match (`k_max = 16`, up to `8`-token truncated spans). While general-corpus impact is tiny (`ΔWT103 +0.0458`, `ARC -0.20 pp`, `BoolQ/MMLU 0.00 pp`), asking an unrelated question directly about a mounted edited subject alters **`39/40`** responses. Open-vocabulary relation conditioning for mid-layer OSLW remains open.
3. **2-Hop Development Overlap vs. Disjoint 3-Hop (`F04`)**: The `240`-case 2-hop pool includes the `60` cases inspected during Probe 3 / RSI-1–2; confirmatory unseen multi-hop generalization rests strictly on the disjoint `3-hop` split (`202` full pool / `64` conditional).
4. **Natural Unaligned Arithmetic & Single-Hop First-Token Metric**: `v6.0` solves aligned right-to-left addition up to `512` digits (`100%` random & worst-carry); natural unaligned `A+B=` prompts require a dual-cursor pointer loop (deferred). CounterFact `ES/PS/NS/S` uses first-token log-probabilities (`NS` over 2 neighbor prompts/record) plus `n=40` 12-token greedy fluency audit (`97.50%` boundary prefix, `7.50%` 12-tok adjacent repeat).
5. **AST Denylist, Structural Figure Checks & Non-Zero OSLW Buffers (`F14`)**: `full_file_ast_audit` checks a denylist of forbidden imports/string-parsing calls (`write_scan_mar` uses `.tolist()` for sparse coordinate indexing). `plot_v6_figures.py` uses `_req()` for structural JSON extraction (which does not automatically verify prose captions). `OSLW` adds `0` trainable parameters but `17.25 MB` of FP32 basis/slot buffers (`21.87 MB` primary core buffers). Cloud JSONs and ledgers are self-recorded run artifacts rather than independently authenticated provider receipts.

---

## 5. Reproducibility, Complete Release Ledger & Rollback Anchor (`F07`)

- **Permanent Rollback Anchor**: Tag `v5.4-gate2-pass-baseline` (`d9e3563`) in `wsp-arch-arena`.
- **Ledger Distinction & Post-R3 Code Hardening (`F07`)**:
  - `results/colab_v6_qwen4b/test_eval_ledger.json` is the immutable historical ledger from the original 3-seed L4 sealed run (prior to audit patches).
  - `results/colab_v6_qwen4b/closure/closure_ledger.json` and `results/colab_v6_qwen4b/r3_patch/r3_patch_ledger.json` are the **untouched historical cloud run ledgers** for the L4 Closure and A100 R3 Patch runs (`r3_patch_ledger.json` SHA-256 `c0d3f37a8013f891...`, binding all 5 R3 outputs, 9 recorded manifests—where the 4 v6 manifests were checked against `MANIFEST_SHA256.json` and the 5 v5 manifests were hashed at runtime—and the R3-executed runner SHA-256s).
  - **`results/colab_v6_qwen4b/r3_patch/release_manifest_ledger.json`** is the **post-R3 release provenance ledger** refreshed for the final F04/F07 guard & editorial hardening commits (without modifying any historical run ledger or any R3 numerical result!):
    - Locks **ALL 9 manifests fail-closed at runtime** (`MANIFEST_SHA256.json` requiring the exact 4 v6 filenames, SHA-256 digests, and integer row counts + `neumann_net/v6/manifests/V5_MANIFEST_SHA256.json` requiring the exact 5 v5 filenames, canonical LF SHA-256 digests, and integer row counts; zero mutations under `neumann_net/v5/`).
    - Enforces unique non-empty seed schedules (`_parse_unique_seeds` & `_build_run_identities`) and full `ckpt_identity` / `partial_run_identity` (including exact 9-manifest map, `model_config_sha256`, `ordered_seeds`, `expected_precision_plan`, internal `cal_meta.seed`, non-empty lanes, and mandatory first-seed sections) in `run_v6_qwen4b_suite.py` (`_validate_partial_resume_seed` & `_validate_checkpoint_payload`), and replaces all remaining substring/prefix diagnostics (`h1_leak_rate` & `M22`) with word-boundary predicates (`_strict_answer_match` & `_strict_prefix_match`).
    - Records exact final SHA-256 digests of all 7 v6 implementation/plotting sources (`core_v6.py`, `qwen_dualrail_v6.py`, `run_v6_qwen4b_suite.py`, `run_v6_gate2_closure.py`, `run_v6_gate2_r3_patch.py`, `plot_v6_figures.py`, `render_arch_v6_diagram.py`), both lockfiles, all 9 manifests, `NEUMANN_V6_REPORT.md`, all 3 figure files (`fig0` SVG/PNG & `fig15` PNG), the 3 untouched historical ledgers, and all 5 untouched R3 outputs (`30` paths total).
