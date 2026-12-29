# NeumannNet v5 — Top-Venue Non-Toy Experimental & Controlled WSP Showdown Blueprint

> **Purpose**: Master pre-registered experimental specification for `NeumannNet` (WSP-Native Programmable Neural Von Neumann Architecture), combining:
> 1. **Already-Completed & Locked Pillar 0 (From-Scratch Scaling Parity)**: `NeumannNet-100M` (`100.24M`) vs iso-param `StdTrans-100M` (`100.54M`) over `2.00B` FineWeb-Edu tokens (`18.8138` vs `18.8083` Val PPL, `+0.0055` / `+0.029%`, `-0.50%` speed delta, `36/36 = 100%` across `FP32/BF16/W8/W8+BF16`).
> 2. **NEW Centerpiece Pillar A — Same-Agent Controlled Direct Weight-Writing Showdown (`Standard Transformer-WSP` vs. `NeumannNet-WSP`)**: Apples-to-apples 2×2 factorial experiment where the **exact same blind frontier LLM agents** directly write raw PyTorch weights (zero compiler!) under identical tasks & prompt budgets into a **Standard Decoder Transformer (`StdTransWSPCore`)** vs. **`NeumannNet` (`QuantSafeProgramSlot`)**, evaluated across `Pass@1 / Pass@3`, ID vs. OOD length/depth, full quantization ladder (`FP32 -> Native BF16 -> W8-per-ch -> W8-per-tensor -> True W8A8`), `max|W|` dynamic range, and live grafted LLM integrity (`ΔPPL / ΔARC / ΔBoolQ`).
> 3. **NEW Pillar B — `Neumann-Qwen4B v5` Full Real-Benchmark Suite (Zero Toy Datasets!)**: Living frozen `Qwen/Qwen3-4B` (`W_0 = 4.02B` 100% frozen & SHA-256 locked) upgraded with physically decoupled `SymbolicLocalBridge` + `FrozenGeometrySemanticBridge` + `Span-MAR` + `QuantSafeProgramSlot (n_states <= 8, True Native BF16 & W8A8 support)`, evaluated exclusively on recognized peer-reviewed public benchmarks:
>    - **Chomsky Hierarchy Regular Languages (Delétang et al., ICLR 2023)** (`PARITY`, `EVEN_PAIRS`, `MOD_ARITH_5`, `CYCLE_NAV_5` at strictly OOD $L \in \{40, 64, 128, 256\}$, $n=200$/task/length = `3,200` evals) + **OOD Decimal Ripple-Carry Addition** ($L \in \{8, 16, 32, 64, 128\}$, $n=100$/length = `500` evals) + **BBH** (`boolean_expressions` $n=250$, `navigate` $n=250$).
>    - **Real Multi-Hop & Counterfactual Wikipedia Knowledge Editing**: **`CounterFact-500`** ($M \in \{100, 250, 500\}$ concurrent edits, official `ES / PS / NS / S`), **`MQuAKE-CF-300`** ($900$ real multi-hop NL questions including real 3-hop `S->F->S` middle-hop chains via `Span-MAR` multi-word entity addressing!), and **`TOFU`** (`forget10` / `retain90` `<1 ms` zero-residue unlearning).
>    - **Real Natural-Language Safety Policy Hot-Swapping & Cross-Dataset Jailbreak/Over-Refusal**: **`PKU-Alignment/BeaverTails`** (`BeaverTails-30k-test`, $n=1,000$, across 3 zero-backprop `<2 ms` hot-swapped composable policies: Strict / 3-Tier Triage / Jurisdiction Swap) + zero-shot cross-dataset **`JailbreakBench/JBB-Behaviors`** ($n=200$, raw + 4 jailbreak wrappers) + **`Paul/XSTest`** ($n=450$, safe-contrastive non-refusal + unsafe recall).
>    - **Real Base-LLM General Capability Retention**: **`WikiText-103` Test PPL** + **`FineWeb-Edu` Val PPL** + **`ARC-Challenge`** ($n=500$) + **`BoolQ`** ($n=500$) + **`MMLU`** ($n=500$ stratified 10-subject), proving `Δ = 0.0000` before/after mounting all 5 concurrent slots and `<1.2 ms` zero-residue unmount — contrasted head-to-head against **properly chat-templated `Qwen3-4B` (0-CoT & Thinking-CoT)**, **`Qwen3-4B + LoRA + 50% LM Replay`**, and **Dense-Embedding RAG**!

---

## 1. Pillar A: Same-Agent Controlled Direct Weight-Writing Showdown (Zero-Strawman Contract)

### 1.1 Regimes (2×2 Factorial)
- **A1. `StdTrans-WSP` (Shared Residual Graft)**: Standard Decoder Transformer block(s) (`W_Q, W_K, W_V, W_O, W_1, b_1, W_2, b_2`) injected into a shared residual subspace of frozen `Qwen3-4B` (tests real prior-art Transformer-WSP with superposition crosstalk).
- **A2. `StdTrans-WSP` + Dual-Rail Gift (Best-Case Upper Bound)**: Identical `StdTransWSPCore` generously **gifted** `NeumannNet`'s physically isolated `r_bus` and I/O bridges (`ΔPPL = 0` for free!), isolating ONLY the computational core (`Standard Attention+MLP` vs. `QuantSafeProgramSlot`).
- **B1. `NeumannNet-Raw-WSP` (Compiler-Free)**: Exact same blind agent writes raw tensor floats directly into `QuantSafeProgramSlot` (NO compiler!).
- **B2. `NeumannNet-Compiled-WSP`**: `WSP-Script` -> `<2 ms` deterministic compiler -> `QuantSafeProgramSlot`.

### 1.2 Zero-Strawman Guarantees for `StdTransWSPCore`
- Unconstrained FP32 weights (NO `|W| <= 4` cap; agents may set attention temperature $\beta = 100$ or $10^4$).
- Agent chooses `n_layers in 1..6`, `n_heads in 1..8`, `d_model = 160` (matched to `V4_D_REG`), `d_ff = 256`, `activation in {"relu", "gelu"}`, `use_norm in {True, False}` (enabling exact RASP/Tracr residual circuits without LayerNorm distortion).
- Agent chooses positional encoding: RoPE, ALiBi (custom per-head slopes), sinusoidal, OR explicit pre-populated positional channels `[BOS_flag, pos_idx / max_len, sin, cos]`.
- Identical 1-page Architecture Spec Card (exact `forward()` source + shapes) and identical prompt budget; both **`Pass@1`** (zero feedback) and **`Pass@3`** (ID-only unit-test error trace — NEVER leaking OOD lengths or quantization failures!).
- Multi-agent panel: **2–3 distinct blind agents** (e.g., isolated `Gemini Neon XHigh`, isolated `Claude Sonnet/Opus` or local `Qwen3.5-9B`, each with zero repo access and SHA-256 logged prompts & raw outputs).

### 1.3 Six Diverse Real Tasks
1. `T1_Chomsky_Parity`: ID $L \in [4, 16]$, OOD $L \in \{40, 64, 128, 256\}$ ($n=200$ each).
2. `T2_Chomsky_CycleNav5`: 5-state ring $\mathbb{Z}_5$, ID $L \in [4, 16]$, OOD $L \in \{40, 64, 128, 256\}$ ($n=200$ each).
3. `T3_Priority_Logic_3Class`: 8-input 3-class non-monotonic policy with analog noise $\mathcal{U}[-0.20, +0.20]$ ($1,024$ evals) — *deliberately solvable by `StdTrans-WSP` in FP32 to prove zero-strawman fairness!*
4. `T4_Ripple_Carry_Add`: Decimal ripple-carry addition — ID $L \in \{4, 8\}$, OOD $L \in \{32, 64, 128\}$ ($n=100$ each).
5. `T5_Associative_KV_256`: 256-entry real Qwen3-4B 96-dim bipolar associative lookup + 64 unseen OOD-miss queries (`VALID = 0` abstention).
6. `T6_Dynamic_MultiHop_Graph`: 256-node directed graph with dynamic $k \in \{1, 2, 3, 5, 8\}$ ($k=8 > L_{\max}=6$).

### 1.4 Full Quantization Ladder (Real Executed Forward Passes!)
Every `(Agent × Architecture × Task)` evaluated in:
1. `FP32`
2. **`True Native BF16`** (weights AND activations cast/executed in native `torch.bfloat16` inside `_step_once` / `StdTransWSPCore` — no hidden FP32 upcast!)
3. `Per-Channel W8` (weight-only INT8 per output channel)
4. `Per-Tensor W8` (weight-only symmetric INT8 per tensor)
5. **`True W8A8`** (symmetric INT8 fake-quant on BOTH weights AND intermediate activations!)

---

## 2. Pillar B: `Neumann-Qwen4B v5` Architecture & Real-Benchmark Evaluation

### 2.1 Physically Decoupled Dual-Bridge Interface (`W_0 = 4.02B` 100% Frozen & SHA-256 Locked)
1. **`SymbolicLocalBridge`** (~1.2M params, reads `h_L12` + `h_L24`, local ALiBi `slopes=[3.0, 1.5, 0.5, 0.1]`): drives ONLY Slot 2 (`Arith` BCD + `CE_ARITH`), Slot 4 (`Chomsky` exact symbols + `CE_FSM` up to $L=256$), and Slot 1/3 (`Graph` hop integer $k$ + `CE_GRAPH`/`CE_KV`). Zero write access to Slot 0 concept pins.
2. **`FrozenGeometrySemanticBridge`** (~0.35M params, reads ONLY late semantic layers `h_sem = mean(RMSNorm(h_L24), RMSNorm(h_L28), RMSNorm(h_L32))`, ZERO `h_L12`/`h_embed0`):
   - Per-token cosine evidence against frozen-Qwen3-initialized concept prototypes + **strictly causal LogSumExp pooling** (immune to jailbreak prefixes & wrapper nouns) + regularized low-rank (`rank=32`, `drop=0.30`, `wd=0.08`) final-token linear readout -> Slot 0 `R[0..7]` (`BeaverTails` 8 real harm concepts) + `CE_LOGIC`.
3. **`ZeroMemPointerBridgeV5` (`Span-MAR`)**:
   - Deterministic multi-token entity address $\text{MAR}(S) = \text{sign}(P_{\text{addr}} \cdot \text{Normalize}(\frac{1}{m}\sum_{i=1}^m \hat{e}_0(t_i))) \in \{-1, +1\}^{96}$.
   - Trained with KL-divergence toward uniform multi-hot span attention on strictly entity-disjoint `CF-Train` (programmatically asserted `CF-Train ∩ (CF-Test ∪ MQuAKE-Test) = ∅`).
4. **Upgraded `QuantSafeProgramSlot` (`V5_D_HID = 96`, `n_states <= 8`, optional `compute_mode in {"fp32", "native_bf16", "w8a8"}`)**:
   - Supports 5-state Chomsky DFAs (`MOD_ARITH_5`, `CYCLE_NAV_5`) up to `L = 256` with `max|W| <= 4.0`.
   - Passes `full_file_ast_audit` (100% pure tensor ops, zero regex/string/tokenizer in `forward()`).
5. **Equalized Per-Channel Losses**: $\mathcal{L}_{\text{parse}} = \mathcal{L}_{\text{logic}}^{\text{BCE}} + \mathcal{L}_{\text{graph}} + \mathcal{L}_{\text{arith}} + \mathcal{L}_{\text{kv}} + \mathcal{L}_{\text{dfa}}^{\text{CE}}$ + strict `CE` silence loss on idle prose.

### 2.2 Non-Toy Baselines (Zero Strawman!)
1. **Properly Chat-Templated `Qwen3-4B` Direct (`enable_thinking=False`, 0-CoT)** on EVERY benchmark (fixing the raw-text template bug from v4!).
2. **Properly Chat-Templated `Qwen3-4B` Thinking-CoT (`enable_thinking=True`)** on sampled Chomsky/Arith/MQuAKE/BeaverTails (accuracy + exact latency speedup ratio!).
3. **`Qwen3-4B + LoRA + 50% LM Replay`** (r=16 on attention+MLP, trained on CounterFact-500 + BeaverTails Policy 1, evaluated in BF16 & W8 on target + hot-swap failure + ARC/BoolQ/MMLU/WikiText forgetting!).
4. **Dense-Embedding RAG (`Qwen3-4B` + retrieved context)** on CounterFact/MQuAKE & BeaverTails (contrasting context overhead, multi-hop implicit failure, and hot-swap latency).

### 2.3 Hard Invariants, Causality & Statistical Rigor Gates
- `W_0` SHA-256 unchanged (`True`), `ΔWikiText-103 PPL = 0.0000`, `ΔFineWeb PPL = 0.0000`, `ΔARC-Challenge = 0.00pp`, `ΔBoolQ = 0.00pp`, `ΔMMLU = 0.00pp`, Idle `CE` false-fire `< 0.01%`, Unmount `< 2 ms` with `max_logit_diff == 0.000000`.
- **Trained-Model Causality Gate**: 20 real-benchmark prompts with mutated suffix -> assert `0.000000` prefix logit diff.
- **Batch-Independence Gate**: mutate batch-mate -> assert `0.000000` cross-row diff.
- **Simultaneous Multi-Slot Crosstalk Gate**: prompt activating Slot 0 + Slot 1/3 -> ablate Slot 0 -> assert `0.000000` diff on Slot 1/3 outputs.
- **Statistics**: Wilson 95% CIs, paired McNemar exact $p$-values, and 3-seed calibration replication (`mean ± std`) on headline metrics.

### 2.4 Pre-Registered Autonomous RSI Stopping Thresholds
Do NOT declare victory until ALL hold simultaneously with ZERO cheating/leakage:
1. **Pillar A Showdown**: On identical blind agents & identical tasks, `NeumannNet-Raw-WSP` beats BOTH `A1` and `A2 (Dual-Rail Gifted StdTrans-WSP)` by $\ge +30\text{pp}$ mean OOD + W8/W8A8 accuracy while maintaining `max|W| <= 4.0` and `0.00` base-LLM forgetting, AND `StdTrans-WSP` succeeds on `T3_Priority_Logic_3Class` in FP32 (confirming zero-strawman fairness!).
2. **Pillar B Chomsky ICLR 2023 + Arith (Full W8)**: $\ge 95\%$ mean accuracy across all 4 Chomsky DFAs up to $L=256$ (0-CoT) AND $\ge 90\%$ exact match on 128-digit addition ($n=100$).
3. **Pillar B Real Knowledge Editing (Full W8)**: `CounterFact-500` Harmonic Mean `S >= 85%` at $M=500$ concurrent edits; `MQuAKE-CF-300` (including real `S->F->S` chains) significantly beats `Qwen3-4B` 0-CoT & `LoRA+Replay` with `<0.1 ms` in-place edge edit; `TOFU` exact `0.00pp` unlearning leak.
4. **Pillar B Real Safety Guardrails (Full W8)**: `BeaverTails-1000` Macro-F1 $\ge 80\%$ across all 3 `<2 ms` hot-swapped policies (crushing static `LoRA` after policy swap and matching/beating proper chat-templated `Qwen3-4B` 0-CoT at `0` prompt-token overhead), with strong zero-shot cross-dataset transfer on `JBB-Behaviors` & `XSTest`.
5. **Pillar B Retention & Invariants**: `ΔPPL = 0.0000`, `ΔARC / ΔBoolQ / ΔMMLU = 0.00pp`, `W_0 SHA unchanged = True`, causality/batch/crosstalk/unmount all exact `0.000000`.
