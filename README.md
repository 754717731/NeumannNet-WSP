# NeumannNet-WSP (`v5.4`): Programmable-by-Design Dual-Rail Neural Von Neumann Architecture

[![Audit Status](https://img.shields.io/badge/Opus%205.5%20Gate--2%20Audit-PASS%20WITH%20MINOR%20NOTES-brightgreen)](docs/OPUS55_V5_FINAL_AUDIT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c.svg)](requirements.txt)

Official reproducible code, frozen SHA-256 benchmark manifests, raw blind-agent trajectories, sealed `Qwen3-4B` evaluation artifacts, publication figures, full technical report, and independent adversarial audit logs for **NeumannNet v5.4** — a Dual-Rail Neural Von Neumann architecture designed specifically for exact, quantization-invariant **Weight-Space Programming (WSP)** without backpropagation.

> **Read the Full Technical Report**: [`docs/NEUMANN_PHASE5_V5_NONTOY_REPORT.md`](docs/NEUMANN_PHASE5_V5_NONTOY_REPORT.md)  
> **Read the Independent Adversarial Forensic Audits (Claude Opus 5.5, `effort=high`)**:
> - Gate-1 Pre-Flight Audit (`M1–M33`): [`docs/OPUS55_V5_PREFLIGHT_AUDIT.md`](docs/OPUS55_V5_PREFLIGHT_AUDIT.md)
> - Gate-2 Final & Round-2 Audit (`PASS WITH MINOR NOTES`, all 4 non-blocking notes closed): [`docs/OPUS55_V5_FINAL_AUDIT.md`](docs/OPUS55_V5_FINAL_AUDIT.md)

---

## 1. Key Findings at a Glance

### Pillar A — Same-Agent Controlled Direct Weight-Writing Showdown (`StdTrans-WSP` vs. `NeumannNet-WSP`, Zero Compiler)
![Fig 13: Pillar A Same-Agent Blind Direct Weight-Writing Showdown](figures/fig13_pillarA_same_agent_wsp_showdown.png)

Under SHA-256 frozen, length-matched spec cards (`3,497` vs `3,754` chars, identical quantization Evaluation Contract, `n = 5` blind trials × `7` tasks including anti-bias `T7: In-Context Associative Recall`), the **same frontier model (`Gemini Neon XHigh`)** writes raw weight tensors directly with **zero compiler**:

| Arm (`Gemini Neon XHigh`, `n=5`, Zero Compiler) | `FP32` OOD (`T1–T7`) | `Native BF16` OOD | **`True W8A8` OOD (`T1–T7`)** [`95%` Boot CI] | `max \|W\|` (med) | `max \|Attn β\|` | Paired McNemar vs `B1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A2`: Fixed StdTrans** *(Dual-Rail Gift)* | `100.00%` | `91.28%` | **`79.66%`** `[71.02, 88.31]` (`L=256` Cycle5 `21.6%`) | `156.0` (`4.0`) | **`1.105×10⁸`** | **`p = 4.88e-4`** (`p_adj = 9.77e-4`) |
| **`A3`: Looped StdTrans** *(Giannou+23)* | `100.00%` | `100.00%` | **`91.15%`** `[84.00, 98.29]` (`128d` Add `44.1%`) | `160.0` (`4.0`) | `359.2` | `p = 0.125` (NS at `n=5`) |
| **`B1`: `NeumannNet` Raw** *(Zero Compiler)* | **`100.00%`** | **`100.00%`** | **`100.00%`** `[100.0, 100.0]` (`175/175`, incl. `T7`) | **`12.88`** (`2.5`) | **`0` (N/A)** | Reference winner |

- **Same-GPU 60-Block Shared-Residual Graft Control (`RTX 4060 Ti`, `W_0` SHA-locked)**: Grafting `NeumannNet` (`B0`) directly into a shared 224-d residual subspace of `Qwen3-4B` Layer 24 spikes `WT103_60` PPL by **`+10.7246`** (`A1` StdTrans KV-256: `+0.0067`), strongly indicating that **Dual-Rail physical isolation** (`ΔWT103_160 = +0.0010`) is required to host a bounded-rail digital WSP core.
- **Offline `Qwen3.5-9B` Whitelisted-Import Re-Evaluation**: Allowing `import torch / math` yields `0/35` `Pass@1` and `0/35` `Success@3` across all arms (`6/105` executable valid modules, max ID `19%`).

---

### Pillar B — Living Frozen `Qwen3-4B` (`4.02B` SHA-Locked + `5.64M` Trained / `5.77M` Total Motherboard) on Sealed Real Benchmarks
![Fig 14: Pillar B Living Frozen Qwen3-4B on Sealed Real Benchmarks](figures/fig14_neumann_v5_real_benchmarks_4b.png)

With `Qwen3-4B`'s `4,022,468,096` weights **100% frozen** (full streaming SHA-256 `91e6502c7b75f2011e35650e5c275b3b3be9743edae1acf8e295d64007760f57`) and the `5.64M`-trained motherboard calibrated strictly under the `M20` zero-leakage firewall (`L <= 20` random symbols + uniform random readout targets):

| Real Sealed Benchmark | Strong Baselines | **`Neumann-Qwen4B v5.4` (3-Seed Mean ± Std)** | Key Causal & Speedup Proof |
| :--- | :--- | :--- | :--- |
| **DeepMind ICLR 2023 Chomsky-4000**<br>(`PARITY`, `EVEN_PAIRS`, `CYCLE_NAV_5`, official `*`-precedence `MOD_ARITH_5`, `L <= 256`) | `Qwen3` 0-Shot: `33.1%`<br>`Qwen3` 3-Shot: `33.6%`<br>`Qwen3` Thinking-16k (L4, `n=8`): **strict non-trunc. UB `≤ 37.5%`** (raw fallback `62.5%`, `653.2 s/prompt`) | **`100.00% ± 0.00%`**<br>(`12,000/12,000` in both `Native BF16` and `MB-W8A8 / BB-W8A16`) | Same-L4 latency speedup **`8,507×`** (`BF16`, `76.8 ms`) / **`5,659×`** (`MB-W8A8`, `115.4 ms`); zero-retrain slot swaps `3×50 = 100%` vs Slot-4 ablation `28/50 = 56%` (`p = 4.77e-7`). |
| **OOD Decimal Addition (`n=500`, `L=8..128d`)** | `Qwen3` Thinking-16k: `0/4` (`75%` trunc., `650.2 s`) | **Aligned `128d`**: **`100.0% ± 0.0%`** (`1,500/1,500`)<br>**Natural Unaligned (`A+B=`)**: `Slot not engaged (CE 0/20)` | Honestly documents fixed-dilation `Conv1d` alignment requirement. |
| **Subject-Deduped Wikipedia `CounterFact-500`**<br>(`M = 500` concurrent edits, MQuAKE-disjoint) | `RAG-Prepend` (`top_k=3`): `S = 64.78%` (`PS 43.4%`)<br>`LoRA (r=16) + 50% WT103 Replay` (`336 s`): `S = 53.48%` (`NS 38.9%`) | **`1.535 ms`** compile (`997` rows, `0` backprop):<br>`BF16`: **`S = 87.65 ± 0.31%`**<br>**`MB-W8A8 / BB-W8A16`**: **`S = 87.36 ± 0.28%`** (`ES 92.0 / PS 87.1 / NS 83.4%`, `-0.38 pp` vs FP32) | `+22.6 pp` over RAG-Prepend, `+33.9 pp` & `218,892×` faster than LoRA; row-swap follows `95–97.5%`; core single-row delete (`500` rows) leaves `499/499` diff `0.000000`. |
| **Base-LLM Retention (All 3 Slots Mounted)** | Frozen `Qwen3-4B` (same A100): `WT103 15.6150`, `ARC 87.4%`, `BoolQ 84.0%`, `MMLU 68.0%` | `WT103 15.6160` (**`Δ = +0.0010`**, per-tok CE UB `≤ 0.114%`); `ARC/BoolQ/MMLU` (`n=500`): **empirical `Δ = 0.00 pp`** | Full zero-residue unmount **`1.141 ms`** (`max diff = 0.000000`); `n=200` core causality & simultaneous 2-slot active crosstalk `0.000000`. |

---

## 2. Architecture Overview: `NeumannNet v5.4` vs. Standard Transformer

![Fig 0: NeumannNet v5.4 Dual-Rail Neural Von Neumann Architecture](figures/fig0_neumann_v5_architecture.png)

*(Editable vector source: [`figures/fig0_neumann_v5_architecture.svg`](figures/fig0_neumann_v5_architecture.svg) · generator: [`scripts/render_arch_diagram.py`](scripts/render_arch_diagram.py))*

`NeumannNet` does **not** discard Transformer attention—`99.86%` of its weights remain a frozen `Qwen3-4B` semantic backbone. Instead, it attaches a physically decoupled digital motherboard (`core_v5.py`, `qwen_dualrail_v5.py`) introducing seven hardware-inspired primitives absent in standard Decoder Transformers:

| Dimension | Standard Decoder Transformer (`Qwen3-4B`) | `NeumannNet v5.4` Dual-Rail Motherboard |
| :--- | :--- | :--- |
| **1. State Topology** | Single shared residual stream (`2560-d`) | Orthogonal dual-rail: frozen `h_soft (2560-d)` + bounded digital bus `r_bus ∈ [-4,+4]^352` (4 disjoint address bands; Slots 1 & 3 share `R[80..340]`) |
| **2. Sequence Routing** | Global Softmax self-attention only | **3 non-attention causal primitives**: 3-tap dilated depthwise causal `Conv1d` register shift + 5-tap depthwise causal lexical `Conv1d` on raw `h_emb0` (zero RoPE drift) + `O(T)` bounded sigmoid `cummax` prefix latch *(Stream 2 retains 4-head local ALiBi attention for contextual relation parsing)* |
| **3. Associative Lookup** | Continuous Softmax (`max|β| = 1.105×10⁸` in `A2`) | **Exact Integer-Hamming Bipolar Gate (`M2/M3/M4`)**: `q ∈ {±1}^256`, `K_half ∈ {±0.5}` -> exact BF16 integer dot `128 - k`, half-integer threshold, `257/257` exact `{0,1}` across all 5 modes, multiplicative mask & `n_hits == 1` abstention |
| **4. MLP / Nonlinearity** | Unbounded continuous SwiGLU / ReLU (`max|W| = 160`) | **3-stage cascaded Schmitt-Trigger digital ALU** (`hard_step(x) = clamp(4x, 0, 1)`) + `torch.where` masked register writes; compiled weights `max|W| <= 4.0` |
| **5. Execution Depth** | Fixed layer depth (`36` layers) or slow CoT tokens | In-weights looped execution (`T_max = 300/512`, `0` CoT tokens) with per-row shift freeze *(DFAs verified up to `L <= 256`)* |
| **6. Addressing** | Dense embedding / gradient-edited MLPs | Zero-memorization order-aware **`Span-MAR`** (2-head causal span pointer + `roll(z_i, 7*i)` + XOR relation binding + 2-variant BPE compile aliasing) |
| **7. Idle Safety & Readout** | Always active on every token | Hardware Chip-Enable (`CE`) bypass (`torch.where` returns `h_soft` bit-for-bit when `CE < 0.5`; replaces `h_soft` via `17→160→2560` readout MLP on CE-active symbolic tokens; Slot 3 uses `+240*(sim-0.55)` vocab logit bias) |

---

## 3. Environment Setup

Tested on **Python 3.10–3.12**, **PyTorch 2.6–2.8** (CUDA 12.1–12.6 or CPU), **Linux / Windows / Google Colab**:

```bash
git clone https://github.com/754717731/NeumannNet-WSP.git
cd NeumannNet-WSP
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Optional: for Pillar B GPU runs with `Qwen/Qwen3-4B`, set `HF_HOME` / `TORCH_HOME` if you prefer a custom cache directory, or set `NEUMANN_V5_MODEL_ID=/path/to/local/Qwen3-4B` to use a local mirror.)*

---

## 4. Step-by-Step Reproduction Guide

### Tier 1 — 10-Second One-Command CPU Verification (No GPU / No Downloads)
Verifies all 7 frozen manifest SHA-256 hashes, pure-tensor AST audits, the exhaustive `257/257` `M2` Integer-Hamming unit test across all 5 precisions, core-level `F9d` single-row deletion (`500` rows), core-level `F12` simultaneous two-slot crosstalk, exact McNemar p-values & Wilson CIs, and regenerates `fig13` and `fig14`:

```bash
python scripts/verify_repro.py
```

### Tier 2 — Pillar A Blind-Agent Full Re-Evaluation (CPU or GPU, ~2–5 min)
Re-evaluate all `105` archived blind `Gemini Neon XHigh` programs across all 5 precisions (`FP32`, `Native BF16`, `W8-pc`, `W8-pt`, `True W8A8`) and the whitelisted-import `Qwen3.5-9B` audit:

```bash
# Re-evaluate all 105 Gemini Neon XHigh blind programs + partial references (A4, B2)
python neumann_net/v5/eval_pillarA_complete.py

# Re-evaluate all 105 archived Qwen3.5-9B blind trajectories with import torch/math whitelisted (B1)
python neumann_net/v5/gate2_supplements/reeval_b1_exact.py
```

### Tier 3 — Full Living Frozen `Qwen3-4B` Pillar B Suite & Matched Graft Control (1× 24 GB+ GPU: L4 / A100 / RTX 4090)

```bash
# 1. Regenerate frozen manifests from scratch (optional — exact SHA-256 files already included!)
python neumann_net/v5/data_manifests.py

# 2. Run Dev Pilot (Seed 0, ~14 min calibration + dev verification)
NEUMANN_V5_STAGE=dev_pilot NEUMANN_V5_SEEDS=0 python neumann_net/v5/run_v5_qwen4b_suite.py

# 3. Run Sealed Test Suite (3 seeds + baselines; ~2.5–3.5 hours total on A100/L4)
NEUMANN_V5_STAGE=sealed_test NEUMANN_V5_SEEDS=0,1,2 python neumann_net/v5/run_v5_qwen4b_suite.py

# 4. Run Exact Same-GPU 60-Block Shared-Residual Graft Control (B2) + n=200 Core Gates (F9d/F12)
python neumann_net/v5/gate2_supplements/prep_b2_data.py
python neumann_net/v5/gate2_supplements/run_local_b2_graft_and_gates.py
```

---

## 5. Repository Structure

```text
NeumannNet-WSP/
├── README.md                                  # Quickstart, architecture summary & reproduction guide
├── requirements.txt                           # Python / PyTorch / Transformers dependencies
├── LICENSE                                    # MIT License
├── scripts/
│   ├── verify_repro.py                        # 1-command 10-second CPU integrity & figure verifier
│   └── render_arch_diagram.py                 # Publication-grade vector SVG + 2x PNG architecture renderer
├── docs/
│   ├── NEUMANN_PHASE5_V5_NONTOY_REPORT.md     # Full technical report (v2.0, post-Gate-2 revision)
│   ├── V5_MASTER_EXPERIMENTAL_BLUEPRINT.md    # Pre-registered Night-1 experimental blueprint
│   ├── OPUS55_V5_PREFLIGHT_AUDIT.md           # Claude Opus 5.5 Gate-1 pre-flight audit (M1–M33)
│   └── OPUS55_V5_FINAL_AUDIT.md               # Claude Opus 5.5 Gate-2 Round-1 & Round-2 audit (PASS)
├── figures/
│   ├── fig0_neumann_v5_architecture.png       # Overall dual-rail architecture & micro-module diagram (PNG + SVG)
│   ├── fig13_pillarA_same_agent_wsp_showdown.png
│   └── fig14_neumann_v5_real_benchmarks_4b.png
├── neumann_net/
│   ├── arch.py                                # Base quantized helper utilities
│   ├── eval_utils.py                          # Pure-tensor AST verifier
│   ├── v2/isa_compiler.py                     # Schmitt-trigger 4-bit BCD ripple-carry compiler
│   └── v5/
│       ├── core_v5.py                         # QuantSafeProgramSlotV5, SlottedWSPCoreV5, M2 Integer-Hamming, DFA & MOD_ARITH_5 compilers
│       ├── stdtrans_wsp_core.py               # Zero-strawman Standard Transformer WSP core (Fixed A2 & Looped A3)
│       ├── qwen_dualrail_v5.py                # NeumannQwen4BV5 dual-rail motherboard, Span-MAR, readout bridge & SharedResidualGraftWrapper
│       ├── baselines_v5.py                    # Chat 0/3-shot, Thinking-16k, RAG-Prepend, LoRA+Replay baselines
│       ├── data_manifests.py                  # Deterministic SHA-256 manifest builder (seed=20261229)
│       ├── pillarA_harness.py                 # Frozen spec cards, 7 tasks (T1–T7), AST sandbox & 5-precision evaluator
│       ├── eval_pillarA_complete.py           # Pillar A full evaluator & bootstrap/McNemar aggregator
│       ├── run_pillarA_qwen9b_blind.py        # Offline Ollama Qwen3.5-9B blind-agent runner
│       ├── run_v5_qwen4b_suite.py             # End-to-end Pillar B living Qwen3-4B calibration & sealed eval suite
│       ├── generate_v5_figures.py             # Reproducible figure generator (reads raw JSONs only)
│       ├── pillarA_spec_cards_frozen.json     # SHA-256 frozen spec cards for StdTrans & NeumannNet
│       ├── pillarA_neon_raw_programs.json     # All 105 blind Gemini Neon XHigh programs & evals
│       ├── pillarA_qwen9b_raw_and_eval.json   # All 105 blind Qwen3.5-9B trajectories
│       ├── manifests/                         # All 7 frozen benchmark JSONLs + MANIFEST_SHA256.json
│       └── gate2_supplements/                 # M2 unit test, B1 whitelist re-eval, B2/F9d/F12 supplement & exact p-value scripts
└── results/
    ├── v5_pillarA/                            # Pillar A master JSON, Neon evals & B1 whitelist re-eval JSON
    └── colab_v5_qwen4b/                       # Dev pilot, 3-seed sealed test, Gate-2 supplement, M2 unit test & ledger JSONs
```

---

## 6. Explicit Limitations & Night-2 Scope

In full alignment with our Gate-2 audit (`docs/OPUS55_V5_FINAL_AUDIT.md`), we explicitly document current boundaries:
1. **Readout Path & Multi-Hop Latent Composition**: On CE-active symbolic tokens, `ZeroInitReadoutBridgeV5` replaces `h_soft` (`torch.where(g_any > 0.5, delta, h_soft)`), and Slot 3 reads out via `+240*(sim - 0.55)` vocabulary logit bias (`decode_mar_logits`, FP32). Injecting retrieved entities back into `h_soft` for latent multi-hop `MQuAKE` Categories B/C (`60.4%`) is deferred to Night-2.
2. **Natural Unaligned Arithmetic & DFA Halting**: Fixed-dilation `Conv1d` solves aligned 128-digit carry (`100%`) but does not trigger on natural unaligned `A+B=` (`CE_ARITH = 0/20`). Compiled DFAs run fixed `T_max = 300` without writing `halt_reg_idx` (exactness verified up to `L <= 256`).
3. **Precision & Statistical Scope**: Pillar B `w8a8` quantizes the motherboard to True W8A8 while keeping the frozen `4.02B` `Qwen3-4B` backbone weight-only (`MB-W8A8 / BB-W8A16`); Pillar A standalone cores run True W8A8. `B1 vs A3` (`+8.85 pp`, `4` discordant cells at `n=5`) has `p = 0.125` (not statistically significant).
4. **Deferred Night-2 Baselines & Safety**: `MQuAKE B/C`, `TOFU`, `BeaverTails/JBB/XSTest` safety guardrails (`Llama-Guard-3`/`Qwen3Guard`), `MEMIT/GRACE/WISE`, large-`n` vLLM `Thinking-16k`, and `2048`-token `PAL` are deferred to Night-2.

---

## 7. Citation

If you find this architecture, benchmark suite, or forensic evaluation protocol useful, please cite this repository:

```bibtex
@misc{neumannnet_wsp_2026,
  title  = {NeumannNet-WSP: Programmable-by-Design Dual-Rail Neural Von Neumann Architecture for Quantization-Invariant Weight-Space Programming},
  author = {flyingcx},
  year   = {2026},
  url    = {https://github.com/754717731/NeumannNet-WSP}
}
```
