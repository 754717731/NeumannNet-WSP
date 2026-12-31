# NeumannNet-WSP (`v6.1` + `v6.0` + `v5.4`): Programmable-by-Design Dual-Rail Neural Von Neumann Architecture

[![v6.1 Audit Status](https://img.shields.io/badge/GPT--6.3--Astra%20v6.1%20Gate--2-PASS%20(11%2F11%20CLOSED)-brightgreen)](docs/INDEPENDENT_V61_FINAL_AUDIT.md)
[![v6.0 Audit Status](https://img.shields.io/badge/GPT--6.3--Astra%20v6.0%20Gate--2-PASS%20(14%2F14%20CLOSED)-brightgreen)](docs/INDEPENDENT_V6_FINAL_AUDIT.md)
[![v5.4 Audit Status](https://img.shields.io/badge/Opus%205.5%20v5.4%20Gate--2-PASS%20WITH%20MINOR%20NOTES-brightgreen)](docs/OPUS55_V5_FINAL_AUDIT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](requirements.txt)

Official reproducible code, 9 SHA-256 locked benchmark manifests, 53 byte-exact per-case JSONL execution traces (including 100% untruncated lossless `PAL-2048` & `Thinking-16k` proof-of-answer traces), sealed `Qwen3-4B` & `Llama-3.1-8B-Instruct` results, publication figures (SVG + 300 DPI PNG), complete technical reports, and independent adversarial audit archives for **NeumannNet v6.1** (preserving immutable **v6.0** and **v5.4** anchors) — a Dual-Rail Neural Von Neumann architecture engineered for exact, quantization-invariant **Weight-Space Programming (WSP)** and zero-contamination multi-hop factual editing without backpropagation.

> **Full Technical Reports & Independent Forensic Audits**:
> - **NeumannNet v6.1 Audit-Closed Technical Report (`v2.0`)**: [`docs/NEUMANN_V61_FINAL_REPORT.md`](docs/NEUMANN_V61_FINAL_REPORT.md)
> - **NeumannNet v6.1 Independent Forensic Audit** (`GPT-6.3-Astra`, `effort=xhigh`, Rounds 1–4, **`PASS — 11/11 CLOSED`**): [`docs/INDEPENDENT_V61_FINAL_AUDIT.md`](docs/INDEPENDENT_V61_FINAL_AUDIT.md)
> - **NeumannNet v6.0 Technical Report & Audit** (`GPT-6.3-Astra`, `14/14 CLOSED`): [`docs/NEUMANN_V6_REPORT.md`](docs/NEUMANN_V6_REPORT.md) · [`docs/INDEPENDENT_V6_FINAL_AUDIT.md`](docs/INDEPENDENT_V6_FINAL_AUDIT.md)
> - **NeumannNet v5.4 Technical Report & Audits** (`Claude Opus 5.5`): [`docs/NEUMANN_PHASE5_V5_NONTOY_REPORT.md`](docs/NEUMANN_PHASE5_V5_NONTOY_REPORT.md) · [`docs/OPUS55_V5_FINAL_AUDIT.md`](docs/OPUS55_V5_FINAL_AUDIT.md)
> - **Verified Bibliography (36 real 1973–2026 papers) & Venue Plan**: [`paper/verified_references.json`](paper/verified_references.json) · [`paper/VENUE_RECOMMENDATIONS.md`](paper/VENUE_RECOMMENDATIONS.md)

---

## 1. What's New in `NeumannNet v6.1` (Final Camera-Ready Closure, Gate-2 `PASS` 11/11)

![Fig 16: NeumannNet v6.1 Audit-Closed Benchmark Summary](figures/fig16_v61_sota_and_cross_backbone.png)

*(Vector source: [`figures/fig16_v61_sota_and_cross_backbone.svg`](figures/fig16_v61_sota_and_cross_backbone.svg) · 100% JSON/trace-driven generator: [`neumann_net/v6_1/plot_v61_final_figures.py`](neumann_net/v6_1/plot_v61_final_figures.py))*

Building directly above the Gate-2 audited **v6.0** algebraic core (zero trainable parameters added!), **NeumannNet v6.1** resolves all three remaining scientific & systems challenges and passes **GPT-6.3-Astra (`effort=xhigh`)** independent forensic auditing with **11/11 findings CLOSED**:

1. **Zero-Parameter Causal `L0` Relation-Gated OSLW (`RG-OSLW v2`) on Strictly Untouched Holdouts**:
   - Eliminates `v6.0`'s `39/40 (97.5%)` same-subject unrelated interference using **0 trainable parameters**, **zero prompt-string dependency**, and centered static `L0` token embeddings (`hs[0]`, causal local window `W_ctx = 16`).
   - Calibrated strictly on `dev-60` and frozen (`re_tuned_on_holdout = False`), then evaluated on strictly entity-disjoint holdouts **`mq_2h_disj179`** (`179` cases after dropping `case_id=641` -> `0` case-ID & `0` entity overlap with `dev-60`) and **`mq_3h_disjoint202`** (`202` cases) under ONE locked common eligibility mask (all downstream hop generations saved):
     - **`Qwen3-4B` (Simulated `MB-W8A8 / BB-W8A16`)**: **`60.71%` (`68/112`)** common-cond / **`43.02%` (`77/179`)** full 2-hop (**`1.74×` / `1.64×` `AlphaEdit`**, paired McNemar `p = 8.17 × 10⁻⁵` / `1.35 × 10⁻⁴`) and **`39.06%` (`25/64`)** / **`13.86%` (`28/202`)** 3-hop (**`2.27×` / `2.00×` `AlphaEdit`**, `p = 5.19 × 10⁻⁴` / `1.31 × 10⁻³`).
     - **Brand-new unseen-template controls (`mq_2h_disj179[:40]` subjects, BF16 & W8 baseline/edited texts saved)**: `Untouched Generic-Short-40` altered **`0/40`** (vs `39/40` ungated OSLW), `Untouched Generic-Rich-40` **`2/40`** (vs `38/40`), `Untouched DiffRel-80` **`7/80`** fired & altered (vs `71/80`), **`0/40`** mid-prompt & full-prompt adversarial prefix-causality gate mismatches, and unified simultaneous 4-bank retention **`ΔWT103 = +0.0044`**, **`ΔFineWeb = +0.0156`**, **`ΔARC / ΔBoolQ / ΔMMLU = 0.00%`**.
2. **2023–2026 Editing & Reasoning SOTA Showdown on Identical Frozen `Qwen3-4B`**:
   - **Mass Knowledge Editing (`Exp-2A`, `A100-40GB`, `40,000/40,000` CF probes zero-mismatch)**: Dev-tuned `AlphaEdit` (ICLR'25 Oral), `MEMIT` (ICLR'23 Oral), adapted `WISE (L24)` (NeurIPS'24), and `IKE` + adapted `MeLLo-Lite` (EMNLP'23). On `CounterFact` first-token preference harmonic score `S` (`M=2,000` bank, simulated W8), NeumannNet (`v6.0` 3-seed) reaches **`90.17 ± 0.15%`** vs `AlphaEdit` **`83.91%`** (`686.3 s`, sequential `4×500` BF16 drops `-3.35 pp` to `80.51%`), `MEMIT` `77.62%` (`ΔWT103 +87.87`, `ΔARC -66.2 pp`), `WISE` `52.20%`, and `IKE` `55.28%`. On the exact same `A100-40GB`, NeumannNet compiles `M=2,000` in **`2.14 ms`** slot-install (**`~321,287×`** faster than `AlphaEdit`) and **`3.04 s`** end-to-end key-build+install (**`~226×`** faster), with `0.000000` sequential drift and exact `0.000000` logical-edit surgical deletion.
   - **Algorithmic & Arithmetic Reasoning (`Exp-2B Verified Closure`, `A100-80GB`, 3-way `W_0` & all 8 pinned HF snapshot files verified unchanged)**: 100% untruncated lossless traces (`PAL-2048` `n=180`, `Thinking-16k` `n=100`). `Thinking-16k` suffers `67.3% / 87.5% / 100.0%` truncation (`25.0% / 12.5% / 0.0%` strict accuracy, `13.28–17.41 batch s/item`, `126.7–127.7 s` `bs=1`, `14,059.5` pooled tokens/item); external Python `PAL-2048` reaches `100.0% / 100.0% / 97.5%` (`ar512d_19` omits one `'0'` at index 246 of operand `B`, `1.27–4.92 batch s/item`, `15.1–28.9 s` `bs=1`). NeumannNet achieves **100.00%** across `4,000 × 3s` Chomsky (`L<=256`), `400 × 3s` (`L<=1,024`), and `550 × 3s` Arith (`<=512d`) in **`68.9 / 84.6 / 168.5 ms`** (`A100-40GB` `bs=1` BF16, 1 forward pass, 0 tools/CoT).
3. **Cross-Backbone Family Generalization on Frozen `Llama-3.1-8B-Instruct` (`8.03B`, Seed-0)**:
   - Shared motherboard architecture (**`0.0747%`** active calibrated / **`0.0773%`** total of `W_0`) reproduces every invariant: `M2 = 257/257`, `M9 = 0.2855%` (max drift `15 <= 16`), **100.00%** Chomsky `L<=1,024` & `512d` carry, **`54.36 ms` (`6.47×`) BF16 / `81.48 ms` (`10.74×`) W8** at `L=255`, **`CF-2000 S = 91.51%`** (W8, `-0.04 pp` vs `M=500`), F01 logical-edit deletion `499/499 diff=0.0`, untouched holdout **`55.56%` (`80/144`)** common-cond / **`47.49%` (`85/179`)** full 2-hop, unseen controls Short **`0/40`** / Rich **`1/40`** / DiffRel **`6/80` fired, `4/80` altered**, **`0/40`** mid/full adversarial causality mismatches, unified 4-bank retention **`ΔWT103 = +0.0042`**, **`ΔFineWeb = +0.4186`**, **`ΔARC / ΔBoolQ / ΔMMLU = 0.00%`** (`82.6% / 81.2% / 67.0%`), and **`2.029 ms`** exact zero-residue unmount.

---

## 2. Architecture Overview (`v5.4` → `v6.0` → `v6.1`)

![Fig 0: NeumannNet v6.0/v6.1 Dual-Rail Architecture & Algebraic Operators](figures/fig0_neumann_v6_architecture.png)

*(Vector source: [`figures/fig0_neumann_v6_architecture.svg`](figures/fig0_neumann_v6_architecture.svg) · Pillar A showdown: [`figures/fig13_pillarA_same_agent_wsp_showdown.png`](figures/fig13_pillarA_same_agent_wsp_showdown.png) · v6.0 scaling: [`figures/fig15_neumann_v6_breakthroughs.png`](figures/fig15_neumann_v6_breakthroughs.png))*

---

## 3. Quickstart & 10-Second One-Command Read-Only CPU Verification (20 Checks)

Tested on **Python 3.10–3.13**, **PyTorch 2.5–2.8** (CUDA 12.1–12.6 or CPU), **Linux / Windows / Google Colab**:

```bash
git clone https://github.com/754717731/NeumannNet-WSP.git
cd NeumannNet-WSP
pip install -r requirements.txt
python scripts/verify_repro.py
```

`scripts/verify_repro.py` runs **20 strictly read-only forensic checks in ~10 seconds on CPU** (zero GPU, zero model downloads, zero repository file mutations), verifying:
- The transitive SHA-256 release ledger (`results/v6_1/v61_release_ledger.json`) & all **53/53** embedded per-case trace SHA-256 hashes;
- Fail-closed lock verification of all **9/9** manifests + F07 negative controls + pure-tensor AST audits on all 5 core modules;
- Live CPU execution of `M2` 257/257 integer-Hamming gates (5 precision modes), `v6.0` Dyadic `MOD_ARITH_5` (`L=1,023`), Kogge-Stone `512d` worst-case carry, `F01` active-index scan surgical deletion (`0.000000` diff), and `F12` simultaneous 2-slot active crosstalk (`0.000000`);
- Packed 256-bit key bank exact pairwise `minH` (`Qwen 92/52`, `Llama 94/88`), 10-way recursive 3,200-entity SVD zero-overlap firewall, Pillar A exact McNemar `p`-values, **40,000/40,000** Exp-2A CounterFact probes, B01 untouched split disjointness, **3,810** untouched MQuAKE + common-mask SOTA decisions, **320** unseen-template control texts, **80** mid/full adversarial causality records, lossless `zlib+b64` decode of all **180 PAL + 100 Thinking** traces + 3-way `W_0` / 8-file snapshot hash equality, and read-only Fig 16 smoke rendering!

### Full GPU Re-Execution Suites (1× 40–80 GB GPU: A100 / L4)

```bash
# v6.1 Zero-contamination untouched closure (Qwen3-4B & Llama-3.1-8B)
python neumann_net/v6_1/exp_v61_b01_m02_m06_m07_closure.py
python neumann_net/v6_1/exp_v61_closure_llama8b.py

# v6.1 Editing SOTA (AlphaEdit / MEMIT / WISE / IKE / MeLLo-Lite) & Verified Reasoning SOTA (PAL-2048 + Thinking-16k)
python neumann_net/v6_1/exp2a_editing_sota_qwen4b.py
python neumann_net/v6_1/exp2b_closure_verified.py

# v6.1 Cross-backbone Llama-3.1-8B validation + L0 RG-OSLW calibration
python neumann_net/v6_1/exp3_llama31_8b_validation.py
python neumann_net/v6_1/exp3_llama8b_rg_oslw_l0_patch.py

# Preserved v6.0 & v5.4 suites
NEUMANN_V6_SEEDS=0,1,2 python neumann_net/v6/run_v6_qwen4b_suite.py
NEUMANN_V5_STAGE=sealed_test NEUMANN_V5_SEEDS=0,1,2 python neumann_net/v5/run_v5_qwen4b_suite.py
```

---

## 4. Honest Scope Boundaries

1. **Simulated Numerical Quantization (`MB-W8A8 / BB-W8A16`)**: Applies round-clamp-rescale before floating-point `F.linear` (numerical quantization scope, not custom INT8 TensorCore kernels).
2. **Execution Modes**: Algorithmic slots (`Slots 2 & 4`) execute in a single forward pass (`0` generated tokens), whereas MQuAKE multi-hop QA uses 0-CoT greedy autoregressive generation (`generate(max_new_tokens=16)`).
3. **Unaligned Natural Arithmetic & Residual Unseen-Template Firing**: Aligned columnar addition reaches 100% up to `512d`, while natural inline `A+B=` does not trigger Slot 2 (`CE=0/20`). Zero-parameter `L0` gating achieves `0/40` on `Untouched Generic-Short-40` on both backbones, with small residual rates on `Untouched Generic-Rich-40` (`2/40` Qwen, `1/40` Llama) and `Untouched DiffRel-80` (`7/80` Qwen; `6/80` fired / `4/80` altered Llama).
4. **Hardware & Seed Scopes**: `Qwen3-4B` core Chomsky/Arith/CounterFact accuracy comes from the 3-seed `v6.0` L4 anchor; `Exp-2A` / `Part-1A Qwen` / `Exp-3` ran on `A100-40GB`, while `Part-1B Llama` / `Exp-2B Verified Closure` ran on `A100-80GB`; `Llama-3.1-8B` and `v6.1` closure runs use seed 0.
5. **Double-Blind Manuscript Protection**: The unpublished Word manuscript `.docx` is withheld from this public repository to preserve double-blind peer-review anonymity while all reproducible code, locked manifests, 53 execution traces, technical reports, figures, and bibliography are publicly verified here.

---

## 5. Citation

```bibtex
@misc{neumannnet_wsp_2026,
  title  = {NeumannNet: Programmable-by-Design Dual-Rail Neural Von Neumann Architecture for Quantization-Invariant Weight-Space Programming and Multi-Hop Factual Editing},
  author = {flyingcx},
  year   = {2026},
  url    = {https://github.com/754717731/NeumannNet-WSP}
}
```
