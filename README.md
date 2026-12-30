# NeumannNet-WSP (`v6.0` + `v5.4`): Programmable-by-Design Dual-Rail Neural Von Neumann Architecture

[![v6.0 Audit Status](https://img.shields.io/badge/GPT--6.3--Astra%20v6.0%20Gate--2-PASS%20(14%2F14%20CLOSED)-brightgreen)](docs/INDEPENDENT_V6_FINAL_AUDIT.md)
[![v5.4 Audit Status](https://img.shields.io/badge/Opus%205.5%20v5.4%20Gate--2-PASS%20WITH%20MINOR%20NOTES-brightgreen)](docs/OPUS55_V5_FINAL_AUDIT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c.svg)](requirements.txt)

Official reproducible code, SHA-256 locked benchmark manifests, raw blind-agent trajectories, per-case evaluation traces, sealed `Qwen3-4B` results, publication figures (SVG + 300 DPI PNG), full technical reports, and independent adversarial audit archives for **NeumannNet v6.0** (and its preserved **v5.4** baseline) — a Dual-Rail Neural Von Neumann architecture built specifically for exact, quantization-invariant **Weight-Space Programming (WSP)** without backpropagation.

> **Read the Full Technical Reports & Independent Forensic Audits**:
> - **NeumannNet v6.0 Technical Report** (`v2.1`, 3 Algebraic Upgrades + Full Closure): [`docs/NEUMANN_V6_REPORT.md`](docs/NEUMANN_V6_REPORT.md)
> - **NeumannNet v6.0 Independent Forensic Audit** (`GPT-6.3-Astra`, `effort=xhigh`, Rounds 1–5, **`PASS WITH MINOR NOTES — 14/14 CLOSED`**): [`docs/INDEPENDENT_V6_FINAL_AUDIT.md`](docs/INDEPENDENT_V6_FINAL_AUDIT.md)
> - **NeumannNet v5.4 Technical Report** (Pillar A Same-Agent Blind Showdown + Pillar B Living `Qwen3-4B`): [`docs/NEUMANN_PHASE5_V5_NONTOY_REPORT.md`](docs/NEUMANN_PHASE5_V5_NONTOY_REPORT.md)
> - **NeumannNet v5.4 Independent Forensic Audits** (`Claude Opus 5.5`, `effort=high`): [`docs/OPUS55_V5_PREFLIGHT_AUDIT.md`](docs/OPUS55_V5_PREFLIGHT_AUDIT.md) · [`docs/OPUS55_V5_FINAL_AUDIT.md`](docs/OPUS55_V5_FINAL_AUDIT.md)

---

## 1. What's New in `NeumannNet v6.0` (Three Zero-Parameter Algebraic Upgrades, `-22.81%` Trainable Params)

![Fig 0: NeumannNet v6.0 Dual-Rail Architecture & Three Algebraic Upgrades](figures/fig0_neumann_v6_architecture.png)

*(Editable vector source: [`figures/fig0_neumann_v6_architecture.svg`](figures/fig0_neumann_v6_architecture.svg) · generator: [`scripts/render_arch_v6_diagram.py`](scripts/render_arch_v6_diagram.py))*

![Fig 15: NeumannNet v6.0 Three Algebraic Upgrades & Closure-Verified Scorecard](figures/fig15_neumann_v6_breakthroughs.png)

Starting from the immutable **v5.4** baseline (`5,768,681` trainable motherboard parameters), **v6.0** replaces three structural bottlenecks with mathematically derived, **zero-trainable-parameter** algebraic operators — cutting trainable motherboard parameters by **`-1,315,840` (`-22.81%`)** (`5,768,681 -> 4,452,841` total = `0.1107%` of frozen `Qwen3-4B`, `4,324,289` active calibrated; `0` trainable params added by `CanonHadamardScanBridgeV6` or `OrthogonalSubspaceWriteBackV6`, with `+17.25 MB` FP32 OSLW basis/slot buffers) and eliminating the final FP32 arithmetic island (`0` active-path float upcasts in `native_bf16`):

1. **Algebraic Upgrade 1 — `O(log₂ T)` Dyadic Semigroup Scan & Kogge-Stone Carry-Lookahead (`core_v6.py`)**: Replaces v5.4's `O(T)` fixed-horizon shift loop (`T_max = 300`, `0%` past `L=300`) with exact associative semigroup doubling (`d = 1, 2, 4, …, 512`, `10` steps for `T = 1,024`) and Kogge-Stone carry-lookahead — unlocking **100% zero-retrain exact extrapolation to `L = 1,024` (Chomsky) and `512`-digit worst-case carry (`999…9 + 1`)** in both `native_bf16` and `MB-W8A8 / BB-W8A16`, plus **`4.33×` (`BF16`) / `7.73×` (`W8A8`) full-wrapper CUDA-synced speedup** on L4 (`29.9×` core-only).
2. **Algebraic Upgrade 2 — Zero-Parameter Canonical Hadamard Multi-Width Scan (`qwen_dualrail_v6.py`)**: Deletes v5.4's learned `1.32M`-parameter `Span-MAR` pointer network and instead runs a deterministic space-canonicalized bipolar Hadamard n-gram scan (`w = 1..8`) over frozen token embeddings — scaling Wikipedia `CounterFact` from `M = 500` to **`M = 2,000` concurrent edits** with **`-31.5%` fewer slot rows** (`1.37×` vs `2.00×`), **`minH = 92` (`M=500`) / `52` (`M=2,000`)** (`0` collisions `≤ 32`), **`S = 90.21% ± 0.15%` (`M=500`) / `90.17% ± 0.15%` (`M=2,000`)** (`+2.85 pp` over v5.4, `PS +6.03 pp`), **`4/340` (`1.18%`) stratified 34-relation SSDR**, and exact **`0.000000` full-path surgical deletion** (`FIRST / MIDDLE multi-row BPE / FINAL` rows).
3. **Algebraic Upgrade 3 — Strictly-Causal Mid-Layer Orthogonal Subspace Latent Write-Back (`OSLW`, `qwen_dualrail_v6.py`)**: Projects W8-quantized target entity coordinates `c_new ∈ [-4, +4]²⁵⁶` back into frozen `Qwen3-4B` layers `(8, 12, 16)` strictly inside an orthonormal 256-d entity subspace `Q_ℓ` fit on a **recursively purged `N = 3,200` `CF-Train` pool** (`0` overlap across all 10 eval/nested-hop role sets) — pushing **strictly-causal 0-CoT multi-hop `MQuAKE Cat-B`** (pre-frozen banks, fixed tokenized negation-aware scoring) from actual measured v5.4 **`2.08%` (`5/240`)** to **`51.67%` (`124/240`, `69.94%` conditional `114/163`, McNemar `p = 9.18 × 10⁻³⁵`)** on 2-hop and **`0.99%` (`2/202`)** to **`19.80%` (`40/202`, `54.69%` conditional `35/64`, `p = 7.28 × 10⁻¹²`)** on **unseen disjoint 3-hop**, with **`0.000000` prefix causality** and tiny general-corpus retention cost (`ΔWT103 = +0.0458`, `ΔFineWeb = +0.0222`, `ARC -0.20 pp`, `BoolQ/MMLU 0.00 pp`).

### `v5.4` vs. `v6.0` Head-to-Head Scorecard (Frozen `Qwen3-4B`, `W_0` SHA-Locked Unchanged)

| Benchmark / Hardware Invariant (Exact Scope Labeled) | `NeumannNet v5.4` (Measured) | `NeumannNet v6.0` (Measured) | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **Trainable Motherboard Params** (total / active cal.) | `5,768,681` (`0.1434%`) | **`4,452,841` / `4,324,289`** (`0.1107%`) | **`-1,315,840` (`-22.81%`)** (`+17.25 MB` OSLW buffers) |
| **Active-Path `native_bf16` Float Upcasts** | `1` (`decode_mar_logits`) | **`0`** (`51` reg. / `21` exec. hooks) | Exact `1/16 = 0.0625` BF16 scaling |
| **Chomsky `L=5..256` (`4,000`, 3 seeds) & `L=512..1024` (`400`)** | `100.0%` (`L≤256`) · **`0/160`** (`L=512..1024`) | **`100.00%` (`12,000/12,000`)** · **`160/160` (`100%`)** | Zero-retrain `O(log₂ T)` extrapolation (`BF16` & `W8A8`) |
| **Aligned BCD Addition (`256d/512d` & `512d` Worst Carry)** | `100%` (`≤128d`) · **`0/5`** (`512d` `999…9+1`) | **`100%` (`25/25`)** · **`5/5` (`100%`)** | `10`-step Kogge-Stone (`0.000` error) |
| **Full-Wrapper Latency (`255` chars, CUDA-synced L4)** | `369.17 ms` (`BF16`) · `906.80 ms` (`W8A8`) | **`85.34 ms` (`4.33×`)** · **`117.27 ms` (`7.73×`)** | Core-only slot speedup: `29.9×` |
| **CounterFact `M=500` / `M=2,000` (`MB-W8A8`, 3 seeds)** | `S=87.36%` (`997` rows, `minH=13`) · `M=2k` N/A | **`90.21%`** (`683` rows, `minH=92`) · **`90.17%`** (`2,740` rows, `minH=52`) | **`+2.85 pp`** (`PS +6.03 pp`), `-31.5%` rows, `SSDR 4/340 (1.18%)` |
| **Full-Path Surgical Deletion (`FIRST/MID/LAST`, `M=500`)** | Core-level only | **`0.000000`** max diff on `499/499` survivors (`BF16` & `W8A8`) | Exact `0.000000` Base revert & restore |
| **0-CoT `MQuAKE Cat-B` 2-Hop (`n=240` full / `163` cond.)** | `2.08%` (`5/240`) / `0.61%` (`1/163`) | **`51.67%` (`124/240`) / `69.94%` (`114/163`)** (`W8A8`) | McNemar `p = 9.18 × 10⁻³⁵` (tokenized negation-aware) |
| **0-CoT `MQuAKE Cat-B` Unseen 3-Hop (`n=202` full / `64` cond.)** | `0.99%` (`2/202`) / `0.00%` (`0/64`) | **`19.80%` (`40/202`) / `54.69%` (`35/64`)** (`W8A8`) | McNemar `p = 7.28 × 10⁻¹²` (`0.000000` prefix causality) |
| **Simultaneous Base Retention (All 4 Banks Incl. Active OSLW)** | `ΔWT103 +0.0010`, `ΔQA 0.00 pp` (no OSLW) | `ΔWT103 +0.0458`, `ΔFW +0.0222`, `ARC -0.20 pp`, `BoolQ/MMLU 0.00 pp` | Unmount `1.880 ms` (`0.0` diff); **caveat:** same-subj unrelated `39/40` altered |

---

## 2. Preserved `v5.4` Foundation (Pillar A Same-Agent Blind Showdown & Pillar B Baselines)

### Pillar A — Same-Agent Controlled Direct Weight-Writing Showdown (`StdTrans-WSP` vs. `NeumannNet-WSP`, Zero Compiler)
![Fig 13: Pillar A Same-Agent Blind Direct Weight-Writing Showdown](figures/fig13_pillarA_same_agent_wsp_showdown.png)

Under SHA-256 frozen, length-matched spec cards (`3,497` vs `3,754` chars, `n = 5` blind trials × `7` tasks including anti-bias `T7: In-Context Associative Recall`), the **same frontier model (`Gemini Neon XHigh`)** writes raw weight tensors directly with **zero compiler**:

| Arm (`Gemini Neon XHigh`, `n=5`, Zero Compiler) | `FP32` OOD (`T1–T7`) | `Native BF16` OOD | **`True W8A8` OOD (`T1–T7`)** [`95%` Boot CI] | `max \|W\|` (med) | `max \|Attn β\|` | Paired McNemar vs `B1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A2`: Fixed StdTrans** *(Dual-Rail Gift)* | `100.00%` | `91.28%` | **`79.66%`** `[71.02, 88.31]` (`L=256` Cycle5 `21.6%`) | `156.0` (`4.0`) | **`1.105×10⁸`** | **`p = 4.88e-4`** (`p_adj = 9.77e-4`) |
| **`A3`: Looped StdTrans** *(Giannou+23)* | `100.00%` | `100.00%` | **`91.15%`** `[84.00, 98.29]` (`128d` Add `44.1%`) | `160.0` (`4.0`) | `359.2` | `p = 0.125` (NS at `n=5`) |
| **`B1`: `NeumannNet` Raw** *(Zero Compiler)* | **`100.00%`** | **`100.00%`** | **`100.00%`** `[100.0, 100.0]` (`175/175`, incl. `T7`) | **`12.88`** (`2.5`) | **`0` (N/A)** | Reference winner |

- **Same-GPU 60-Block Shared-Residual Graft Control**: Grafting `NeumannNet` (`B0`) into a shared 224-d residual subspace of `Qwen3-4B` Layer 24 spikes `WT103_60` PPL by **`+10.7246`** (`A1` StdTrans KV-256: `+0.0067`), strongly indicating that **Dual-Rail physical isolation** is required to host a bounded digital WSP core.
- **Pillar B `v5.4` Baselines** (see [`figures/fig14_neumann_v5_real_benchmarks_4b.png`](figures/fig14_neumann_v5_real_benchmarks_4b.png)): `Qwen3-4B` 0-shot (`33.1%`), 3-shot (`33.6%`), Thinking-16k (strict non-truncated UB `≤ 37.5%`, `653.2 s/prompt`), `RAG-Prepend` (`S = 64.78%`), and `LoRA (r=16) + 50% WT103 Replay` (`S = 53.48%`, `336 s`).

---

## 3. Environment Setup

Tested on **Python 3.10–3.13**, **PyTorch 2.6–2.8** (CUDA 12.1–12.6 or CPU), **Linux / Windows / Google Colab**:

```bash
git clone https://github.com/754717731/NeumannNet-WSP.git
cd NeumannNet-WSP
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(For GPU runs with `Qwen/Qwen3-4B`, set `HF_HOME` / `TORCH_HOME` as desired, or point `NEUMANN_V6_MODEL_ID` / `NEUMANN_V5_MODEL_ID` to a local checkpoint directory.)*

---

## 4. Step-by-Step Reproduction Guide

### Tier 1 — 15-Second One-Command CPU Verification (`v5.4` + `v6.0`, No GPU / No Downloads)
Runs **15 automated integrity, algebraic, trace-recount, and plotting checks** covering all 9 locked manifests, pure-tensor AST audits, `M2` 257/257 Hamming, `v6.0` Dyadic `MOD_ARITH_5` (`L=1,023`), Kogge-Stone `512`-digit worst-case carry, `F01` active-index surgical deletion, exact pairwise `minH` on packed 256-bit key banks (`92` / `52`), `F04` 1,768-decision MQuAKE R3 trace recount, `F05` 3,200-entity 10-way zero-overlap check, `F09` 1,000-NS & 340-SSDR trace recount, and regeneration of `fig13`, `fig14`, and `fig15`:

```bash
python scripts/verify_repro.py
```

### Tier 2 — Pillar A Blind-Agent Full Re-Evaluation (CPU or GPU, ~2–5 min)

```bash
python neumann_net/v5/eval_pillarA_complete.py
python neumann_net/v5/gate2_supplements/reeval_b1_exact.py
```

### Tier 3 — Full Living Frozen `Qwen3-4B` Cloud/GPU Suites (1× 24 GB+ GPU: L4 / A100 / RTX 4090)

```bash
# NeumannNet v6.0 3-seed sealed suite (L4/A100, fails closed on all 9 locked manifests)
NEUMANN_V6_SEEDS=0,1,2 python neumann_net/v6/run_v6_qwen4b_suite.py

# NeumannNet v6.0 Gate-2 closure suite (F01 deletion, live v5.4 vs v6.0, synced latency, active-OSLW retention)
python neumann_net/v6/run_v6_gate2_closure.py

# NeumannNet v6.0 Round-3 micro-closure patch (purged 3,200-entity SVD, 442 MQuAKE traces, 1,000 NS & 340 SSDR traces)
python neumann_net/v6/run_v6_gate2_r3_patch.py

# Preserved NeumannNet v5.4 baseline suite
NEUMANN_V5_STAGE=sealed_test NEUMANN_V5_SEEDS=0,1,2 python neumann_net/v5/run_v5_qwen4b_suite.py
```

---

## 5. Repository Structure

```text
NeumannNet-WSP/
├── README.md                                        # Quickstart, v6.0 + v5.4 summary & reproduction guide
├── requirements.txt                                 # Python / PyTorch / Transformers dependencies
├── LICENSE                                          # MIT License
├── scripts/
│   ├── verify_repro.py                              # 1-command 15-check CPU verifier (v5.4 + v6.0)
│   ├── render_arch_v6_diagram.py                    # v6.0 vector SVG + 2x PNG architecture renderer
│   └── render_arch_diagram.py                       # v5.4 vector SVG + 2x PNG architecture renderer
├── docs/
│   ├── NEUMANN_V6_REPORT.md                         # Full v6.0 technical report (v2.1, Gate-2 closed)
│   ├── INDEPENDENT_V6_FINAL_AUDIT.md                # GPT-6.3-Astra Gate-2 Rounds 1–5 audit (PASS, 14/14 closed)
│   ├── NEUMANN_PHASE5_V5_NONTOY_REPORT.md           # Full v5.4 technical report (v2.0)
│   ├── OPUS55_V5_PREFLIGHT_AUDIT.md                 # Claude Opus 5.5 v5.4 Gate-1 pre-flight audit
│   └── OPUS55_V5_FINAL_AUDIT.md                     # Claude Opus 5.5 v5.4 Gate-2 audit (PASS)
├── figures/
│   ├── fig0_neumann_v6_architecture.{png,svg}       # v6.0 dual-rail architecture & 3 algebraic upgrades
│   ├── fig15_neumann_v6_breakthroughs.png           # v6.0 4-panel closure-verified results scorecard
│   ├── fig0_neumann_v5_architecture.{png,svg}       # v5.4 dual-rail architecture diagram
│   ├── fig13_pillarA_same_agent_wsp_showdown.png    # Pillar A same-agent blind showdown
│   └── fig14_neumann_v5_real_benchmarks_4b.png      # Pillar B v5.4 living Qwen3-4B benchmarks
├── neumann_net/
│   ├── arch.py / eval_utils.py / v2/isa_compiler.py # Base quantized utils, pure-tensor AST verifier, BCD compiler
│   ├── v6/
│   │   ├── core_v6.py                               # DyadicProgramSlotV6, SlottedWSPCoreV6, Dyadic Chomsky & Kogge-Stone compilers
│   │   ├── qwen_dualrail_v6.py                      # CanonHadamardScanBridgeV6, OrthogonalSubspaceWriteBackV6, NeumannQwen4BV6
│   │   ├── run_v6_qwen4b_suite.py                   # Fail-closed 9-manifest 3-seed sealed v6.0 suite
│   │   ├── run_v6_gate2_closure.py                  # Full Gate-2 closure runner (F01/F03/F06/F10/F11)
│   │   ├── run_v6_gate2_r3_patch.py                 # R3 micro-closure runner (F02/F04/F05/F08/F09)
│   │   ├── plot_v6_figures.py                       # 100% JSON-driven Fig 15 renderer
│   │   └── manifests/                               # 4 sealed v6 JSONLs + MANIFEST_SHA256.json + V5_MANIFEST_SHA256.json
│   └── v5/                                          # Complete immutable v5.4 code, manifests, trajectories & supplements
└── results/
    ├── colab_v6_qwen4b/                             # v6.0 sealed, closure & R3 patch JSONs, ledgers & per-case JSONL traces
    ├── v6_probes/                                   # v6.0 mathematical probe & RSI iteration JSONs
    ├── colab_v5_qwen4b/                             # v5.4 sealed, dev pilot, Gate-2 supplement & M2 JSONs
    └── v5_pillarA/                                  # Pillar A master, Neon & whitelisted Qwen3.5-9B JSONs
```

---

## 6. Explicit Limitations & Scope Boundaries

In full alignment with both Gate-2 forensic audits (`docs/INDEPENDENT_V6_FINAL_AUDIT.md` and `docs/OPUS55_V5_FINAL_AUDIT.md`), we explicitly document current boundaries:
1. **Simulated Quantization**: `w8_pc`, `w8_pt`, and `w8a8` evaluate numerical fake-quantization robustness (with frozen `Qwen3-4B` backbone weights W8 / activations BF16); they do not establish hardware INT8 kernel speedups or reduced VRAM.
2. **Relation-Unconditional Mid-Layer OSLW (`F10`)**: Because zero-shot orthogonal-complement cosine relation gating was falsified (`0.1946` vs `0.1978`), mid-layer OSLW triggers on entity span match (`k_max = 16`, up to 8-token spans). General-corpus retention stays strong (`ΔWT103 = +0.0458`, `ARC -0.20 pp`, `BoolQ/MMLU 0.00 pp`), but asking an unrelated question directly about a mounted edited subject alters **`39/40`** responses. Open-vocabulary relation conditioning for mid-layer OSLW remains an open problem.
3. **2-Hop Dev Overlap vs. Confirmatory Disjoint 3-Hop (`F04`)**: The `240`-case 2-hop pool includes `60` cases inspected during Probe 3 / RSI-1–2; confirmatory unseen multi-hop generalization rests strictly on the disjoint `3-hop` split (`202` full pool / `64` conditional).
4. **Natural Unaligned Arithmetic & Single-Hop Fluency Scope**: `v6.0` solves aligned right-to-left addition up to `512` digits (`100%` random & worst-carry); natural unaligned `A+B=` prompts require a dual-cursor pointer loop (deferred). CounterFact `ES/PS/NS/S` uses first-token log-probabilities (`NS` over 2 neighbor prompts/record) plus an audited `n=40` 12-token greedy fluency trace (`97.50%` boundary prefix, `7.50%` 12-tok adjacent repeat).
5. **Deferred Baselines & Non-Zero Buffers**: `OSLW` adds `0` trainable parameters but `17.25 MB` of FP32 basis/slot buffers (`21.87 MB` primary core buffers). Safety guardrails (`BeaverTails/JBB/XSTest`), `MEMIT/GRACE/WISE`, large-`n` vLLM `Thinking-16k`, and `2048`-token `PAL` remain future work.

---

## 7. Citation

```bibtex
@misc{neumannnet_wsp_2026,
  title  = {NeumannNet-WSP: Programmable-by-Design Dual-Rail Neural Von Neumann Architecture for Quantization-Invariant Weight-Space Programming},
  author = {flyingcx},
  year   = {2026},
  url    = {https://github.com/754717731/NeumannNet-WSP}
}
```
