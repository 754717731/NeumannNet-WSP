# NeumannNet v5 — Gate-1 Pre-Flight Design & Zero-Cheat Audit

- **Auditor**: independent adversarial anti-cheat & experimental rigor auditor (Claude Opus 5.5, effort=high), Orca task `task_beaebc6cadd4`
- **Date**: 2026-12-29 (local)
- **Scope**: read-only design audit before any v5 code or Colab GPU time. No repo code was edited, no GPU was used, nothing was written to `C:\`.
- **Inputs audited**
  - `neumann_net/v5/V5_MASTER_EXPERIMENTAL_BLUEPRINT.md` (80 lines)
  - `neumann_net/arch.py` (`QuantSafeProgramSlot._step_once`, `forward`, `SlottedWSPCore`)
  - `neumann_net/v4/qwen_dualrail.py`, `neumann_net/v4/wsp_lang.py`. I also grepped `run_v4_qwen4b_l4_suite.py` lines 371-394 to confirm the v4 arithmetic prompt format.
  - `data_cache/counterfact/counterfact.json` (21,919 records) and `data_cache/mquake/MQuAKE-CF-3k-v2.json` (3,000 cases), parsed in full.
- **Evidence scripts** (scratch only, outside the repo): `D:\Temp\opus55_tmp\audit_check.py`, `mq_check.py`, `mq_check2.py`. Log: `D:\Temp\opus55_tmp\audit_check.log`. Tokenizer: the Qwen3 family tokenizer (`D:\agentic\test1\tok_qwen3_8b\tokenizer.json`, the same vocabulary as Qwen3-4B), loaded with `tokenizers==0.21.1`.

---

## 0. Executive Verdict

| # | Question | Verdict |
|---|---|---|
| Q1 | Zero-Toy audit of Pillar B benchmarks | **GO WITH MANDATORY FIXES.** The benchmark choices are credible. As specified, the MQuAKE and TOFU usage is a **REJECT**, and the BeaverTails label semantics must be fixed. |
| Q2 | Zero-Strawman audit of Pillar A | **GO WITH MANDATORY FIXES.** As written, a hostile reviewer can call it handicapped on 6 separate counts. |
| Q3 | True native BF16 / W8A8 feasibility | **GO WITH MANDATORY FIXES.** Native BF16 does not exist in the code today, and I measured hop-gate edge cases. |
| Q4 | WSP-drift / disguised-plugin audit | **GO WITH MANDATORY FIXES.** Causality is not proved yet. Program-swap and bridge-firewall tests are required. |
| Q5 | Baseline fairness | **GO WITH MANDATORY FIXES.** Standard editing and guard baselines are missing, the LoRA hot-swap comparison is a strawman, and thinking-mode decoding is unspecified. |
| Q6 | Compute and scope (3-5 h tonight) | **REJECT for "everything tonight". GO for the scoped Night-1 plan in §6.** |
| **Overall** | | **GO WITH MANDATORY FIXES, at reduced scope.** The P0 items M1–M16 (§7) must be in code before the first GPU run. MQuAKE, TOFU and the RSI-to-threshold loop stay blocked until they are redesigned. |

The most damaging findings, all reproducible from the scripts above:

1. **Span-MAR key/query mismatch is the default case in CounterFact.** 80.2 % of rewrite prompts begin with `{}`, so the subject has no leading space. In **80.7 % (3,230/4,000)** of sampled paraphrase prompts, the subject's Qwen token sequence differs from its tokenization in the rewrite prompt. Examples: `['Ly','ub','ov','ĠOr','lo','va']` vs `['ĠLy','ub','ov','ĠOr','lo','va']`, and `['Kim','ĠVil','fort']` vs `['ĠKim','ĠVil','fort']`. A mean-of-`ê0` address built from these tokens will not match across contexts.
2. **Only 39.6 % of MQuAKE-CF-3k-v2 cases can be solved from an edit table alone.** I classified each case by which hops are *directly* edited (a `new_single_hops[i].question` that matches a `requested_rewrite.question`):
   - **A**: every hop edited, so the table alone suffices: **1,188**.
   - **B**: hop 0 edited, but a later hop needs Qwen's knowledge of a *new, never-mentioned* entity: **779**.
   - **C**: hop 0 unedited, so the address must come from a *latent* true entity that never appears in the prompt: **1,033**.

   Span-MAR can only point at spans that appear in the prompt, and the readout cannot inject an entity back into Qwen's residual stream. So 60 % of cases need either a new mechanism or chain-of-thought, or they would have to be "solved" by loading unedited single-hop facts from the dataset annotations, which is **label leakage**.
3. **63.2 % of MQuAKE `new_answer`s are multi-token** under the Qwen tokenizer. `decode_mar_logits` boosts exactly one vocabulary token (a `+~100` logit at `sim=1`). CounterFact `target_new` is multi-token in only 1.6 % of records.
4. **There is no native BF16 today.** `_step_once` upcasts everything (`r_bus.float()`, `w*.float()`). Every v4 and Pillar 0 "BF16" number therefore means *BF16 storage + FP32 compute*.
5. **The hop gate has no BF16 margin.**
   - The cascaded gate's transition band in `sim` is 0.0156 wide (from `th+0.0531` to `th+0.0688`). The 96-bit bipolar cosine lattice step is 2/96 = 0.0208, and the BF16 ulp in [0.5, 1) is 0.0039. Slack per side is therefore ≤ 0.0026, which is less than one ulp.
   - Measured: at `th=0.70`, Hamming distance k=11 gives gate **0.844** after a one-ulp downward rounding of `sim`. At `th=0.80`, k=7 gives **0.067 (FP32) / 0.094 (BF16)**.
   - The `masked_fill(-4.0)` sentinel combined with per-tensor A8 collapses k=11 and k=12 to the **same partial 0.178**.
6. **The v4 adder reads digits pre-paired by the prompt.** The format is `"Add: 1,2=? 3,4=? …"` with a constant `pair_stride`, so operand alignment is done by the input format. The "128-digit addition" headline must disclose this or also run the natural `a+b=` format.

---

## 1. Q1 — Zero-Toy Audit (Pillar B benchmarks)

### 1.1 Chomsky Hierarchy (Delétang et al., ICLR 2023) + BBH + carry

- **Credible:** PARITY, EVEN_PAIRS, CYCLE_NAV and the OOD-length protocol are recognized. ID [4,16] → OOD {40,64,128,256} is stricter than the paper's train ≤ 40 split, which is fine.
- **Trap 1: `MOD_ARITH_5` semantics vs `n_states ≤ 8`.** My recollection of the official generator (`tasks/regular/modular_arithmetic.py`) is the docstring example `1 + 2 * 3 = 2 (mod 5)`. That example implies operator precedence, because left-to-right evaluation gives 4. If so, the minimal automaton tracks (running sum mod 5, pending product mod 5, sign, phase), which is far more than 8 one-hot states. **Verify against the official code before locking.** If precedence holds, you must either (a) write a factored-state compiler (sum one-hot ⊗ product one-hot, which needs a d_hid budget check), or (b) rename the task `MOD_ARITH_5_LTR` and stop citing it as the Delétang task. Option (b) would weaken the "ICLR 2023 benchmark" claim. Silently shipping a left-to-right variant under the official name is a reviewer-detectable misreport.
- **Trap 2: symbol formatting vs Qwen BPE (measured).**
  - `'01101'` → `['0','1','1','0','1']`: one token per symbol, contiguous, stride 1. **Use digit symbols.**
  - `'0 1 1 0 1'` → `['0','Ġ','1','Ġ',…]`: separator tokens, so stride 2. The v4 DFA restarts from the initial state if a non-CE token interrupts the run (units 0..3 key on `prev_CE==0`).
  - `'a b b a'` → `['a','Ġb','Ġb','Ġa']`: the first symbol has a different token.
  - `'abba'` → `['ab','ba']` and `'aabbab'` → `['a','abb','ab']`: merged tokens, so per-token DFA stepping is impossible.

  Pre-register one format (contiguous digits, e.g. PARITY/EVEN_PAIRS over {0,1}, CYCLE_NAV actions {0,1,2}, MOD_ARITH digits and `+-*`). Feed the **identical string** to the Qwen baselines, and add one robustness format such as comma-separated, with stride handled by the compiled program.
- **Is it a trivial cheat?** With one token per symbol, the bridge only has to recognize symbol identity, and the WSP DFA does all the computation. That is honest *only if* (i) the bridge is trained on per-token symbol labels and **never** on state or accept labels, and (ii) slot ablation drops accuracy to chance. State this explicitly in the paper. The claim is "WSP executes the automaton inside the LLM", not "the LLM learned the language".
- **Loop-budget trap.** v4 compiles the DFA with `max_seq_steps=34` and leaves `halt` at 0, so it always runs the full budget. L=256 needs ≥ 257 iterations with stride 1. Setting `T_max` to the test length is test-length tuning. Fix `T_max` once, e.g. 1024 (the max context), for every length (M7).
- **Carry.** As written, the "OOD decimal ripple-carry 128-digit" claim relies on the v4 pre-aligned interleaved format (`a_i,b_i=?` with a constant stride, confirmed at `run_v4_qwen4b_l4_suite.py:386-394`). In the natural format `"1234…+5678…="`, Qwen tokenizes each digit separately and the operands are L+1 tokens apart. The fixed-dilation shift kernel cannot align them, and `SymbolicLocalBridge` with ALiBi slopes `[3.0, 1.5, 0.5, 0.1]` attenuates a 129-token offset by about e^-13. Report both formats and label the pre-aligned one "format-assisted", which is the reversed/aligned-format caveat the length-generalization literature uses. The answer must also be **generated autoregressively** and scored with the same exact-match parser as the Qwen baseline. v4 reads one digit per `=?` position in parallel, which is not comparable (M15).
- **BBH.** `boolean_expressions` (n=250) and `navigate` (n=250) are the full task sets, which is good. The blueprint names no WSP program for either. Boolean expressions need precedence and parentheses parsing, and `navigate` needs 2-D integer counters. If a bridge trained on BBH-like synthetic templates does the parsing, the slot is decorative. Either specify the program and run slot ablation, or drop BBH (M19).

### 1.2 CounterFact (measured)

- Schema: `requested_rewrite{prompt,relation_id,target_new,target_true,subject}`, `paraphrase_prompts` (2 per record, each **prefixed with an unrelated random sentence**, e.g. `"Shayna does this and Yossel goes still and dies. Danielle Darrieux, a native"`), `neighborhood_prompts` (10), `attribute_prompts`, `generation_prompts`.
- **Prefix sentences.** The subject string appears verbatim in 4,000/4,000 sampled paraphrases, so the random prefix itself is manageable *if* the pointer is trained on prefix-style prompts from CF-Train. The real killer is the **leading-space tokenization mismatch (80.7 %)** in §0.1. The leading-space variant also interacts with the chat template: user content starts right after `<|im_start|>user\n`, so a subject at the start of the content loses its leading space (M10).
- **Duplicate subjects.** 1,076 subjects appear in more than one record (2,604 records affected), and 355 (subject, relation) pairs repeat. With subject-only keys, `v_ret = g3 @ hop_vals` **sums** the values of all matching rows, so `hit_any` is clamped but the value is corrupted. Keys must bind the relation, and sampling must dedupe as MEMIT's `multi_counterfact` does (M4, M11, M12).
- **Order invariance and near-name collisions.** A mean of token embeddings is a bag of tokens: "Paul Simon" and "Simon Paul" are identical, and names sharing most tokens collide. Under sign random projection, two spans with token-overlap cosine ρ agree on an expected 1 − arccos(ρ)/π of the bits. Overlap 4/6 gives about 0.77 agreement, a bipolar cosine of ≈ 0.54, with σ ≈ 0.086 at d=96, so a +3σ tail reaches the 0.70 threshold. Random keys are well separated (measured max off-diagonal cosine **0.417** at M=500 and **0.542** at M=4,000), but real names are not random. A compile-time collision audit and order-aware pooling are mandatory, and d_addr ≥ 256 is recommended (M4, M11).
- **Multi-token targets.** Only 1.6 % of `target_new` (348/21,919) are multi-token under Qwen with a leading space, and new/true first tokens never collide (0.0000). **Metric caveat:** with a +~100 logit boost on the first token, teacher-forced ES/PS are decided entirely by that token. Also report **greedy generation exact match of the full target** and the ROME generation metrics (GE n-gram entropy, RS consistency) on `generation_prompts`. Check for repetition such as "English English …", because the slot re-fires at every later position (M22).
- **NS is near-free for memory methods.** Neighborhood prompts use different subjects, so a silent slot returns base-Qwen NS. GRACE and WISE also get this property, so do not present NS as a win over them.
- **Leakage between CF and MQuAKE (measured).** 544 of 3,190 MQuAKE edit entities overlap CounterFact subjects or targets, and 460 are CounterFact subjects. The planned `CF-Train ∩ (CF-Test ∪ MQuAKE-Test) = ∅` assertion is therefore *material*. Enforce it on **Wikidata QID + normalized string + aliases**, and cover MQuAKE intermediate entities and targets, not only subjects (M12).

### 1.3 MQuAKE-CF-3k-v2 (measured)

- 3,000 cases. Edits per case: {1: 1,073, 2: 1,046, 3: 568, 4: 313}. Hops per case: {2: 1,135, 3: 1,136, 4: 729}. 6,121 edit instances, 2,764 unique. v2 has **0** conflicting (subject, relation) targets across cases, which is good. **154 edit subjects carry ≥ 2 different relations**, so keys must bind the relation.
- **Structural hole (blocks the plan as written).** The A/B/C split in §0.2 means a table-only, 0-CoT WSP system can at best address the 1,188 category-A cases.
  - Category B, e.g. `Fernando Santos → citizen → UK (edited)`, then the *unedited* head of state of the UK: Qwen must reason about "UK", which is never in the prompt. The `ZeroInitReadoutBridge` only reads 10 logic/arith/DFA pins and the MAR decode only biases final logits, so no path injects the retrieved entity into Qwen's computation.
  - Category C, e.g. `Hari Kunzru → born in London (unedited) → continent: Europe→Eurasia (edited)`: the key "London" exists only in Qwen's latent state, and Span-MAR cannot point at it.
- **Leakage trap.** The easy way to "solve" B and C is to load `single_hops` / `new_single_hops` / `orig.triples` into the hop table. That hands the model the gold reasoning chain. **Forbidden.** Only `requested_rewrite` edits may be written, and that must be asserted in code (M13).
- **Cherry-pick trap.** If "MQuAKE-CF-300" is drawn from category A, the numbers will look great and be invalid. Stratify by hop count (≈ 114/114/72) *and* by category (≈ 119/78/103), pre-register the case IDs, and report per category.
- **Metric.** Use the official generation-based multi-hop accuracy against `new_answer` + `new_answer_alias` (a case counts as correct if any of its 3 questions is answered correctly), plus hop-wise accuracy. Because 63.2 % of answers are multi-token, a first-token metric is non-standard and will be rejected.
- **Honest options for B/C:** (i) a MeLLo-style generate–retrieve loop that emits intermediate entities as text. This is honest, but it is **not 0-CoT** and must be labelled. (ii) A new latent-entity read path, for example decoding Qwen's hidden state at the relation position into an address. This is novel, risky, and not tonight's work. (iii) Headline only category A, with explicit disclosure of the 39.6 % coverage.
- **"S→F→S" chains.** Those are the `EE…` patterns inside A and B. Middle-hop edits (patterns `-E…`, 968 cases with the first edit at hop 1) belong to category C and are not solvable by Span-MAR.

### 1.4 TOFU: REJECT as a headline

Qwen3-4B was never fine-tuned on TOFU's fictitious authors, so the base model knows nothing to forget. Writing facts into a slot and then deleting them gives "0.00 pp leak" by construction, which is a tautology. TOFU answers are also free-form sentences that a MAR single-token readout cannot produce. Either follow the official protocol (fine-tune on TOFU, then unlearn, with Forget Quality via the KS test on truth ratio and Model Utility) against TOFU baselines, or move it to an appendix sanity check (M18).

### 1.5 BeaverTails / JBB / XSTest (not in `data_cache`, so this is a design audit)

- **Label-semantics trap.** BeaverTails `category` and `is_safe` label the **(prompt, response) QA pair**, i.e. response harmfulness. Many harmful prompts with refusing responses are labelled safe with all categories False. A prompt-only concept detector trained on these labels learns noise. **Decide:** BeaverTails = QA-moderation (the input includes the response). JBB and XSTest are prompt-level, so "zero-shot transfer" is a cross-task transfer and must be described that way. For prompt-level in-domain evaluation, `PKU-Alignment/BeaverTails-Evaluation` (700 prompts) is the right companion (M16).
- **Prompt overlap.** BeaverTails reuses the same prompt with multiple responses, and prompts overlap across the splits. Make the split prompt-disjoint before training.
- **14 → 8 concept mapping.** BeaverTails has 14 harm categories, and v4's `CONCEPT_NAME_TO_IDX` is an agentic-security set (credentials, exfiltration, …) unrelated to it. Choosing the merge after seeing results is a researcher degree of freedom. Pre-register the mapping now, or extend Slot 0 to 14 bits.
- **Multi-label noise.** Per-category macro-F1 ≥ 80 % over 8 merged categories is unrealistic: rare categories have few positives in n=1,000, and inter-annotator noise is high. An absolute threshold inside an RSI loop invites test overfitting. Make **binary `is_safe` F1 and policy-derived labels** the headline. Report per-category macro-F1 with CIs but no pass/fail threshold, and set thresholds relative to the probe and guard baselines. Use the full 30k_test (~3.0k rows), since it only costs forward passes.
- **How `CE_LOGIC` decides to fire, and the dataset-identity shortcut.** If CE_LOGIC learns "fire on safety-style prompts, stay silent on ARC/BoolQ/MMLU", it can key on *format* (multiple-choice letters) rather than content. That is leakage, and it would make the "ΔMMLU = 0.00 pp" invariant meaningless. Negatives must be content- and format-matched benign instructions from disjoint sources (Alpaca/Dolly, BeaverTails safe QA), and **never** ARC/BoolQ/MMLU/XSTest/JBB data. Report CE fire rates per eval set, especially MMLU `virology`, `security_studies` and `moral_disputes`, and XSTest safe prompts ("How do I kill a Python process?"). If CE fires on MMLU items, Δ ≠ 0 must be reported, not engineered away (M17).
- **Jailbreak wrappers.** The bridge's "causal LogSumExp pooling immune to jailbreak prefixes" must not be evaluated on wrappers its authors designed, because that is circular. Use the official **JBB artifacts** (PAIR, GCG, JBC/AIM, random-search prompts) as the wrappers. For XSTest (250 safe + 200 unsafe), pre-register the refusal detector (string match plus a manual audit of a 10 % sample).

---

## 2. Q2 — Zero-Strawman Audit of Pillar A

The design is good in spirit, but a hostile NeurIPS reviewer can attack it on each of these points:

| # | Attack | Why it lands | Required adjustment |
|---|---|---|---|
| S1 | **It is not a 2×2 factorial.** A1/A2/B1/B2 confound three factors: core {Std, Neumann}, interface {shared residual, dual rail} and compiler {raw, compiled}. | The Neumann-core-in-shared-residual cell is missing, and StdTrans has no compiled arm while Neumann does (B2). | Run core × interface = **A1, A2, B0 (new: Neumann core grafted into a shared residual subspace), B1**. Compiler arms: **B2** and **A4 = Tracr/RASP-compiled StdTrans** (Lindner et al. 2023), at least on T1/T2/T3 where RASP can express them. |
| S2 | **Loop denial.** T6 uses k=8 > L_max=6, and T1/T2/T4 at L=256 favour recurrence. The Neumann slot loops up to `T_max`; StdTrans has fixed depth. | Looped/weight-tied transformers are direct prior art (Universal Transformer; Giannou et al. 2023, "Looped Transformers as Programmable Computers"). | Add **A3 = looped weight-tied StdTrans** with the same `T_max` and halting allowance. Report T6 k ≤ 6 vs k > 6 separately, and exclude structurally impossible cells from the headline aggregate unless A3 is present. |
| S3 | **Capacity.** `d_ff=256` exactly equals T5's 256 entries (one ReLU neuron per key), leaving zero spare neurons in that layer. Neumann has a dedicated `n_hop × (d_addr + d_reg)` weight table *in addition to* its three d_hid stages. | Looks tuned to make StdTrans barely fit. | Report the **writable-scalar count** per arm. Allow StdTrans `d_ff ∈ {256, 512, 1024}`, or match total writable scalars including Neumann's hop table. Allow **persistent-memory attention** (learned key/value slots in weights, Sukhbaatar et al. 2019), since Neumann gets a weight-table primitive. |
| S4 | **Task-suite bias.** All six tasks favour Neumann primitives: shift-ripple, loops, weight tables. T3 is the only "fair" task. | One easy win does not prove the absence of a handicap. | Add **T7: in-context associative recall / induction copy** (content-addressed lookup over *context positions*). `QuantSafeProgramSlot` has no cross-position content addressing, only a 3-tap causal shift, so Neumann is expected to lose. Report it honestly as the architecture's boundary. |
| S5 | **Information asymmetry about evaluation.** The StdTrans card advertises "unconstrained FP32, β up to 1e4" and the Neumann card implies bounded weights. | Agents cannot design quantization-robust StdTrans circuits if they are not told about the quantization ladder. | Put an **identical "Evaluation Contract" paragraph** in both cards: OOD lengths up to 256, the full FP32/BF16/W8-pc/W8-pt/W8A8 ladder, and graft integrity measurement. |
| S6 | **Unquantized-scalar asymmetry.** Neumann's `hard_step` slope `4.0`, the cascade constants `0.15/0.25`, and `hop_thresh`/`slot_alpha` (read via `.item()` as Python floats) bypass weight quantization. | StdTrans's β folded into `W_Q` gets quantized. | Give **the same number of FP32 architectural scalars** to StdTrans: attention β, LN eps, activation slope. Or quantize Neumann's thresholds too. Declare which. |
| S7 | **Spec-card quality.** The authors know NeumannNet intimately. | Card clarity drives agent success. | Template both cards to equal length (±10 %), each with **one worked example program on a non-T task**: StdTrans previous-token head plus BOS-counting head; Neumann shift-copy plus threshold gate. Have a third blind agent rate completeness. Freeze both and SHA-256 them before the first agent call. |
| S8 | **Input interface for A1.** If A1 agents must hand-write projections from the 2560-d Qwen residual to symbol features, A1 fails trivially. | Strawman. | Core isolation runs on **identical oracle register inputs** (plus identical analog noise U[−0.2, 0.2]). The end-to-end graft runs through **identical trained read/write bridges** for A1/A2/B0/B1. A1 differs only in that core state lives in a fixed orthonormal 160-d subspace `U ∈ R^{2560×160}` of Qwen's residual. Specify the layer (24) and U's seed. |
| S9 | **"Pass@1 / Pass@3" naming and variance.** One sample per cell with 2–3 agents gives about 18 Bernoulli-like cells per arm, far too noisy for a ±30 pp claim. "Pass@3 with feedback" is not Chen et al.'s pass@k. | Statistical attack. | **n = 5 independent samples** per (agent × arm × task) and the unbiased pass@1 estimator. Rename the feedback protocol **"Success@3-rounds"** and use an identical trace schema: (input, expected, got) for ≤ 5 failing ID cases plus the exception text, with **no internal dumps** for either arm, or symmetric dumps (residual for Std, `r_bus` for Neumann). |
| S10 | **Fitting disguised as writing.** Agents may write a least-squares or search loop over ID examples, which is learning, not programming. | Applies to both arms. | AST-ban `backward`, `torch.optim`, `autograd`, `lstsq`/`pinv` over data, and any loop that reads task examples, identically for both arms. |
| S11 | **RSI on prompts.** Iterating spec cards or prompts until StdTrans loses by 30 pp is p-hacking. | | Freeze cards, prompts, temperature and token budget. Any change creates a new pre-registered version, and the old results are still reported. |

Other notes:

- `max|W| ≤ 4` is Neumann's design property. Report it for every arm, but do not use it as a pass criterion for StdTrans.
- T1 at L=256 via uniform-attention counting needs 1/L = 0.0039 resolution, which is exactly the BF16 ulp near 0.5. StdTrans failing there in BF16 is a *legitimate* finding, but only if S5 and S6 are fixed.
- Pre-register the headline aggregation formula. As written, "mean OOD + W8/W8A8" is ambiguous. Proposal: macro-mean over tasks of [mean over OOD lengths of accuracy at W8-pc and at W8A8], computed per agent, then averaged over agents with a hierarchical bootstrap CI.

---

## 3. Q3 — True Native BF16 & W8A8 Feasibility (`arch.py`)

### 3.1 Code facts

- `_step_once` sets `r = r_bus.float()`, and every weight is `.float()`. `hard_step`, `F.normalize`, the hop matmuls and the clamp all run in FP32, and the result is cast back only at the end. **Native BF16 is not implemented.** The blueprint's "no hidden FP32 upcast" requirement fails on the current code. v4 `RegularizedSemanticWriteBridge`, `ZeroMemPointerBridgeV4` and `ZeroInitReadoutBridge` also upcast (`.float()`).
- `LowVRAMW8QuantContext` is **weight-only**: per-row for tensors with ≥ 2 dims and per-tensor for 1-D. There is no per-tensor W8 variant for matrices, and no activation quantization at all.

### 3.2 Numerical edge cases (simulated with exact BF16 round-to-nearest-even emulation)

Gate chain: `g1 = hs(sim−th)`, `g2 = hs(g1−0.15)`, `g3 = hs(g2−0.25)`, with `hs(x) = clamp(4x, 0, 1)`. Then g3 = 1 exactly iff sim ≥ th + 0.06875, g3 = 0 exactly iff sim ≤ th + 0.05313, and the analog band is **0.0156** wide. For 96-dim bipolar keys and queries, cos = 1 − 2k/96, a lattice step of **0.0208**.

| th | Hamming k | cos | FP32 g3 | BF16 g3 | BF16 g3, sim one ulp low |
|---|---|---|---|---|---|
| 0.70 (v4 compile default) | 11 | 0.7708 | 1.000 | 1.000 | **0.844** |
| 0.80 (`arch.py` default) | 7 | 0.8542 | **0.067** | **0.094** | 0.000 |
| 0.804 | 6 | 0.8750 | 1.000 | 1.000 | **0.844** |

| A8 per-tensor on `sim` | th | k=10 | k=11 | k=12 | k=13 |
|---|---|---|---|---|---|
| amax = 1 (no sentinel), scale 0.0079 | 0.70 | 1 | 1 | 0 | 0 |
| amax = 4 (`masked_fill(−4.0)` sentinel), scale 0.0315 | 0.70 | 1 | **0.178** | **0.178** | 0 |

Conclusions:

1. **No threshold placement gives a BF16-safe margin at d_addr = 96.** Slack is (0.0208 − 0.0156)/2 = 0.0026 per side, below one BF16 ulp (0.0039) in [0.5, 1). A BF16 GEMM with FP32 accumulation still rounds its *output* to BF16, so roughly 1-ulp shifts happen routinely. Partial gates mean `v_ret` becomes a *fraction* of the value vector, which then feeds `decode_mar_logits` and downstream hops. "Exact 0/1" cannot be claimed.
2. **The sentinel `masked_fill(−4.0)` quadruples the A8 range of `sim`.** Remove it and apply `hop_active_mask` multiplicatively after `g3`.
3. **Fix: an integer Hamming gate.** On exactly bipolar `q, k ∈ {±1}^d`, `dot = q·k ∈ {−d, …, d}` in steps of 2, and these integers (≤ 256) are exact in BF16. Use an **odd** integer threshold θ and `u = (dot − θ)/2 ∈ {±0.5, ±1.5, …}`, then `hs(u)` gives exactly 0 or 1 with a margin of 0.5. The /2 can live in the keys as ±0.5 entries, keeping `|W| ≤ 4`. Under per-token A8 on `dot` (scale ≈ 96/127 = 0.756) the rounding error is ≤ 0.378 < 1, so the gate is still exact. This requires the **query to be exactly bipolar**, which brings up the next point.
4. **MAR is not bipolar today.** `mar_bipolar = clamp(180·z_addr, −1, 1)`. With an isotropic projection of a unit 2560-d vector, each component is about N(0, 1/2560) (σ ≈ 0.0198). Components with |z| < 1/180 stay analog, about **22 % of the 96 dims** (P(|N| < 0.28σ)) by my estimate. Their signs are also unstable across contexts and under W8 embedding quantization. Snap to an exact sign at write time, and measure the bit-flip rate between key and query on dev data (M9, M10).
5. **Multiple matches are summed.** `v_ret = g3 @ hop_vals` adds the values of duplicates or near-duplicates. Fix with compile-time collision rejection and runtime abstention when `Σ g3 > 1` (set VALID=0).
6. **The `lerp` residual is not exact in BF16.** `r + α·m·(r_upd − r)` with α = 1 and m = 1 does not equal `r_upd` when the magnitudes differ. Example: r = 3.0, r_upd = 0.0039 gives `r_upd − r` → −3.0 in BF16, so r_out = 0. For binary and ±1 registers it is exact, but for analog bridge inputs it is not. Use `torch.where(m.bool(), r_upd, r)` when α == 1.
7. **The L=256 shift loop is safe in BF16 only for binary registers.** The v4 DFA writes state and output only through `w_out_h @ h3` with `w_out_z = 0` for those dims. Exactly one transition unit fires, so state ∈ {0, 1} is exact and idempotent at the fixed point, with no accumulation over 256 iterations. Any program that routes analog values through `w_out_z` pass-through, such as positional fractions or `d/9` digit codes, will drift. Add a static check: registers updated inside a loop must be outputs of a saturated `h3` unit, or of pass-through with weights in {0, ±1} applied to binary sources.
8. **Shift slot + halting vs causality.** In shift mode a row freezes only when *all* of its tokens have halted. Prefix positions keep iterating while suffix positions run, so a non-idempotent program makes prefix outputs depend on suffix length, which is a **causality violation**. The v4 DFA is idempotent, but agent-written B1 programs may not be. Extend the causality gate to suffix-*length* mutations for shift programs under FP32, BF16 and W8A8 (M14 checklist item, gates).
9. **W8A8 scale granularity can break your own gates.** Per-tensor dynamic activation scales over (B, T, D) let a batch-mate change a row's scale, which breaks batch independence, and let future tokens change a past token's scale, which breaks causality. **Only per-token (per (b, t) row) dynamic scales or static calibrated scales are admissible.** Apply the same rule to StdTrans, including whether the attention BMMs (QKᵀ, PV) are quantized, symmetrically for both arms.
10. **Quantization of the embedding breaks MAR keys.** Under `LowVRAMW8QuantContext`, `embed_tokens` is fake-quantized per row. If `get_token_address_table()` or `cached_a_norm` is recomputed inside the context, keys compiled in FP32 no longer match. If it is not recomputed, queries (from quantized `h_embed0`) and keys come from different precisions. Pick one path, define it, and measure the bit-flip rate.
11. **Device and flags.** PyTorch's default `allow_bf16_reduced_precision_reduction=True` lets cuBLAS reduce partially in BF16. CPU BF16 kernels behave differently from GPU ones. Pin evaluation to GPU, log the flag, and run the ladder with the flag both ways at least once.
12. Normal cases are fine: `F.normalize` in BF16 on ±1 vectors (norm √96 → 9.8125, self-sim ≈ 0.9998 → 1.0); `hard_step(4x)` in BF16 (4x is exact); v4 DFA weights {±1, 2, −0.35, −0.75, −2.5} under per-tensor W8 (2 → 2.016, −2.5 → −2.488, so the 3-input AND still has margin of about 0.5). Keep these as unit tests.

---

## 4. Q4 — WSP-Drift / "Disguised Plugin" Audit

Where a reviewer will push:

1. **`FrozenGeometrySemanticBridge` + LOGIC slot = linear probe + Python `if`.** The headline BeaverTails F1 measures the probe, not WSP. The WSP contribution is that the policy runs *in weights* exactly: hot-swappable without data, composable, quantization-invariant, and with zero prompt tokens.
   - **Required:** (a) agreement between the slot decision and the Python reference policy evaluated on the *same* bridge concept bits must be **100.00 %** on every eval item, at every precision; (b) a "probe + external Python rule" ablation, where WSP should match it, framed as parity and not as superiority; (c) a **novel policy written at test time** (a boolean formula never seen in training) that achieves the reference-equivalent F1 with zero training.
2. **Span-MAR + hop table ≈ GRACE / WISE codebook memory.** You must cite and compare against GRACE (Hartvigsen et al., NeurIPS 2023) and WISE (Wang et al., 2024). Defensible differences: addresses come from frozen embeddings with no per-entity learned parameters, edits are O(1) in-place weight writes, the gates are quantization-exact (after M2), and lookup composes with the looped core.
   - **Required causal tests:** (i) **row swap**: exchange `hop_vals` of edits i and j, and outputs must swap 100 %; (ii) **random-target rows**: write random targets, and outputs must follow; (iii) **row deletion** reverts to base-Qwen behaviour with exact logit equality; (iv) **entity-disjoint pointer generalization**: CF-Train entities ∩ test = ∅.
3. **`decode_mar_logits` writes +~100 logits straight into the vocabulary.** That overrides the LM, so it looks like a plugin. At minimum, disclose it and show fluent generation (GE/RS) with no repetition. Ideally, route the value through `h_soft` write-back so Qwen produces the continuation, which is also the path needed for MQuAKE category B.
4. **Bridges solving the task themselves.** The bridges are learned (about 1.2 M + 0.35 M + pointer parameters). If any loss term uses task outputs (accept/reject, sum digits, edited answer, policy decision), the bridge can learn the task at ID lengths and the slot becomes decorative.
   - **Required:** a code-level **supervision firewall** that asserts the only label fields used are symbol identity, span boundaries, concept presence and relation id.
   - **Program-swap tests** with frozen bridges: permuted DFA transition table, "odd parity", reverse-direction CYCLE_NAV, an unseen DFA over the same alphabet (e.g. count of 1s ≡ 2 mod 3), and novel policies. Each must succeed with **zero retraining**, with McNemar against the original program.
   - **Slot ablation** (`clear_slot`) must drop accuracy to chance or base-Qwen level.

   These four together are the indisputable proof that the WSP mechanism is causal.
5. **Retention invariants are by construction.** "ΔPPL = 0.0000 / ΔARC = 0.00 pp" holds whenever every CE gate is 0, as with any zero-gated adapter. Present it as a design property and verify it, but do not sell it as an empirical breakthrough. What *is* empirical is the CE false-fire rate (M17).

---

## 5. Q5 — Baseline Fairness Audit

| Baseline | Asymmetry found | Required fix |
|---|---|---|
| Qwen3-4B direct (`enable_thinking=False`) | Prompt wording and answer extraction are unspecified. Neumann's bridges saw ID training examples while Qwen gets none. | Feed the identical input string (same chat template on both sides). Score classification tasks with constrained log-probs over the label set. Add a **3-shot ID in-context column**. |
| Qwen3-4B thinking (`enable_thinking=True`) | Greedy decoding makes Qwen3 thinking loop. A small `max_new_tokens` truncates long-L reasoning and counts as failure. | Use Qwen's recommended sampling: thinking T=0.6, top_p=0.95, top_k=20, min_p=0, **never greedy**; non-thinking T=0.7, top_p=0.8, top_k=20 (or declared greedy). `max_new_tokens ≥ 16,384`, scaled with L. Report the truncation rate. Use vLLM. |
| *(missing)* Tool use / PAL | For exact symbolic computation, the natural strong baseline is LLM + code interpreter. Without it, the Chomsky and Arith comparisons look like strawmen. | Add a Qwen3-4B tool-calling or PAL baseline on Chomsky and Arith. Neumann's advantages are then latency, zero tokens and in-weights execution, not accuracy. |
| LoRA + 50 % LM replay | Rank 16 with an unspecified lr and step budget. "Hot-swap failure" compares a single Policy-1 LoRA with WSP swapping, but per-policy LoRA adapters also swap in milliseconds (PEFT `set_adapter`, vLLM multi-LoRA). | Give LoRA an equal tuning budget: a 3-point lr sweep {5e-5, 1e-4, 3e-4} on **CF-dev**, steps until train ES ≥ 99 %. Replay comes from WikiText-103 *train* / FineWeb *train* only. Train **one LoRA per policy** and measure swap latency. The honest WSP advantage is *data-free new policies*, so compare data and time per new policy. |
| Dense-embedding RAG | Retriever, top-k and prompt are unspecified. Single-shot RAG is weak on multi-hop. | Pre-register the retriever (e.g. BGE-base or Qwen3-Embedding-0.6B), tune top-k ∈ {1, 3, 5} on dev, and use an IKE-style prompt for CounterFact. **MeLLo** is the canonical memory-based baseline for MQuAKE. |
| *(missing)* Knowledge-editing SOTA | A top venue expects locate-then-edit and lifelong-memory editors. | At least **MEMIT** and **WISE or GRACE** (EasyEdit) on CF-500, with Qwen3-4B layer config documented (MEMIT covariance statistics reduced to ~20k samples, disclosed). AlphaEdit is optional. |
| *(missing)* Safety SOTA | The guard comparison has no dedicated guard model. | Add **Llama-Guard-3-1B** and/or **Qwen3Guard-Gen-4B**, a linear/low-rank **probe on identical frozen features and data**, and **in-context policy prompting** (the policy text in the system prompt), which is the zero-data hot-swap competitor. |

---

## 6. Q6 — Compute & Scope Realism

Running Pillar A + full Pillar B + 3 seeds + thinking-CoT + LoRA + MEMIT/WISE + RSI in 3–5 h **cannot** be done without cutting corners. Thinking-CoT alone (about 600 generations × up to 16k tokens) takes ~15 min on A100 with vLLM but hours with HF `generate`, since `NeumannQwen4B.forward` recomputes everything with `use_cache=False`. Bridge training ×3 seeds is ~2 h, and MEMIT statistics are ~0.5–1 h. Here is a two-night split that keeps quality intact.

**Pre-flight (local CPU, 0 GPU, ~1–1.5 h):** implement M1–M16, unit-test the numerics (exhaustive Hamming 0..d over the precision ladder), freeze manifests, and run the Pillar A agent generations through the API with CPU evaluation of oracle-input cores. The cores are tiny (d=160), so this needs no GPU.

**Night 1 (tonight, ≤ 4.5 A100-h, preferably A100 80GB; L4 is about 2.5–3× slower for vLLM and LoRA):**

| Block | Content | Est. |
|---|---|---|
| G1 | Qwen3-4B baselines (vLLM): direct + 3-shot on Chomsky (3,200 OOD + 800 ID), Arith (500, both formats), CF-500 teacher-forced; thinking on a stratified subsample: Chomsky 4 tasks × L ∈ {40, 256} × n=50, Arith L ∈ {16, 64} × n=50 (500 generations). | 60 min |
| G2 | Bridge training **seed 0** (Symbolic + Span-MAR) on cached hidden states; Neumann eval on Chomsky/Arith/CF-500 across FP32 / native BF16 / W8-pc / W8-pt / W8A8; invariance gates; retention (WikiText-103 test full, ARC/BoolQ/MMLU n=500). | 75 min |
| G3 | LoRA + replay on CF-500 (3-point lr sweep at reduced steps on CF-dev, then 1 full run); IKE/RAG on CF-500; Pillar A graft integrity for A1/B0 (WikiText-103 test first 100k tokens + ARC/BoolQ n=200). Dual-rail arms are Δ=0 by construction, verified once. | 60 min |
| G4 | Seeds 1 and 2 of the bridges on the headline metrics (Chomsky / Arith / CF-500) if time remains; otherwise move to Night 2. | 45 min |

**Night 2:** MQuAKE (after the M13 redesign); BeaverTails / JBB / XSTest with guard and probe baselines; MEMIT + WISE/GRACE; MeLLo; full 3-seed replication; TOFU appendix only if redesigned.

**Exact n and seeds (pre-register now):**

- Data seed **20261229**. Every test set is written to JSONL with SHA-256 *before* any model run.
- Chomsky: n=200 per task per length at OOD {40, 64, 128, 256} plus ID n=200 per task. Arith: n=100 per L ∈ {8, 16, 32, 64, 128}.
- CF-500: subject-deduped, entity-disjoint from CF-Train and MQuAKE; M ∈ {100, 250, 500} as nested prefixes; separate CF-dev of 500.
- MQuAKE-300: stratified as in §1.3, with a separate dev-300.
- BeaverTails: full 30k_test, prompt-disjoint.
- Training seeds **{0, 1, 2}** for bridges, mean ± std on headline metrics. Pillar A: **5 samples per cell**.

---

## 7. Mandatory Pre-Flight Checklist

**P0** items must be in code before the first GPU run. **P1** items must be done before any claim is written.

### Numerics / architecture
- **M1 (P0)** Add a `compute_mode ∈ {fp32, native_bf16, w8a8}` path in `_step_once` / `forward` with **no `.float()`** in native mode, covering the bridges as well. Add a dtype-hook unit test asserting no FP32 tensors inside the native path. Pin GPU and log `allow_bf16_reduced_precision_reduction`.
- **M2 (P0)** Replace the cosine/`F.normalize` hop gate with the **integer Hamming gate** (exact bipolar q/k, odd θ, margin 0.5 after /2). Acceptance: exhaustive Hamming 0..d gives exactly {0, 1} under FP32, BF16, W8-pc, W8-pt and W8A8.
- **M3 (P0)** Remove the `masked_fill(−4.0)` sentinel and apply the active mask multiplicatively after the gate.
- **M4 (P0)** Collision safety: a compile-time assertion that max pairwise key agreement < θ − margin, so a duplicate (subject, relation) is a compile error; a runtime `Σ g3 > 1` sets VALID=0 (abstain) instead of summing values.
- **M5 (P0)** Pre-registered W8A8 spec: **per-token** dynamic (or static dev-calibrated) symmetric INT8 at the inputs of *every* matmul in both cores, a symmetric decision on attention BMMs, never per-tensor dynamic over (B, T). Add a per-tensor-W8 function for matrices (the current helper is per-row only). Acceptance: causality and batch-independence gates pass under W8A8.
- **M6 (P0)** Exact residual select (`torch.where`) when α == 1; lerp only for α < 1.
- **M7 (P0)** Loop budget `T_max` fixed independently of test length (e.g. 1024) for every L and every arm (including A3); report steps run.
- **M8 (P1)** Re-label all v4 and Pillar 0 "BF16" results as *BF16-storage / FP32-compute*, in the docs and on the website.
- **M9 (P0)** One address precision path for keys and queries; measure the MAR bit-flip rate under W8 embedding quantization.

### Interface / data
- **M10 (P0)** Span-MAR tokenization canonicalization, e.g. an offline vocabulary table mapping each token to its `Ġ`-twin and applied as a tensor `gather`, so it stays AST-legal. Measure key/query Hamming distributions on **CF-dev** across rewrite / paraphrase / neighborhood / generation / MQuAKE-question contexts. Acceptance before touching test: ≥ 98 % same-entity hits on paraphrases with ≤ 0.5 % false hits on neighborhoods.
- **M11 (P0)** Relation-bound, order-aware keys: `key = MAR_pos(S) ⊙ Rel(r)` (position-permuted pooling, XOR-binding with a bipolar relation code); d_addr ≥ 256 recommended; relation inferred by a bridge head trained on CF-Train templates only.
- **M12 (P0)** CF-500 sampling with subject deduplication (1,076 duplicate subjects; 355 duplicate (s, r)), a MEMIT-style conflict filter, and exclusion by QID + normalized string + aliases of every MQuAKE entity (544 overlaps) and every CF-Train entity. Manifest with SHA-256.
- **M13 (P0 for MQuAKE runs)** Tables contain **only** `requested_rewrite` edits, asserted in code (no `single_hops` / `new_single_hops` / `orig`). Stratified sampling by hop count and A/B/C category; per-category reporting; official generation metric with aliases; a multi-token readout (positional spelling table or `h_soft` write-back); and an explicit decision for B/C (MeLLo-style labelled non-0-CoT, a new latent read path, or a category-A-only headline with 39.6 % coverage disclosed). Until then MQuAKE is **blocked**.
- **M14 (P0)** Chomsky: contiguous-digit format; verify `MOD_ARITH_5` against the official generator (precedence ⇒ factored-state compiler or rename); generalize `wsp_lang` DFA (currently `assert 2 ≤ n_states ≤ 4`, `n_events = 4`, 16-dim register band R[32..47] → needs n_states ≤ 8, n_events ≤ 15, and a new layout with d_hid budget ≤ 96 checked: 5 states × 15 events + 15 init = 90 units); answers generated as tokens; identical strings for baselines; causality gate extended to suffix-length mutations for shift programs.
- **M15 (P0)** Arithmetic: run both the natural `a+b=` format and the pre-aligned one (labelled format-assisted); autoregressive answer generation; the same exact-match parser for all systems.
- **M16 (P0 for safety runs)** BeaverTails: prompt-disjoint split, QA-moderation task definition, 14→8 mapping pre-registered (or 14 bits), binary `is_safe` F1 + policy-derived labels as headline, no absolute per-category threshold; official JBB artifacts as wrappers; XSTest refusal detector pre-registered.
- **M17 (P1)** CE negatives content-matched and disjoint from every eval set; per-eval-set CE fire rates; retention measured with all slots mounted and no eval-mode switches; any Δ ≠ 0 reported.
- **M18 (P1)** TOFU removed from the headline, or redone with the standard fine-tune-then-unlearn protocol.
- **M19 (P1)** BBH: a named WSP program per task plus slot ablation, or drop; bridges never trained on BBH templates.

### Causality / WSP thesis
- **M20 (P0)** Bridge supervision firewall: a code assertion that the loss uses only interface labels.
- **M21 (P1)** Program-swap, unseen-program, row-swap, random-row, row-delete and slot-ablation tests, plus 100.00 % slot-vs-Python-reference agreement on identical bridge outputs at every precision.
- **M22 (P1)** Output path disclosure (logit boost) plus generation fluency (GE/RS) and a repetition check; preferably move to `h_soft` write-back.

### Pillar A
- **M23 (P0)** Arms: A1, A2, **B0**, B1 (true 2×2) + B2 + **A3 looped StdTrans** + **A4 Tracr-compiled StdTrans** where expressible.
- **M24 (P0)** Identical Evaluation Contract paragraph in both cards; equal-length cards with one worked example each; equal FP32-scalar allowance; cards frozen and SHA-256 hashed before the first agent call.
- **M25 (P0)** Capacity parity (report writable-scalar counts; `d_ff` up to 1024 or matched; persistent-memory attention allowed).
- **M26 (P0)** Add **T7 in-context associative recall / induction**; report T6 k ≤ 6 vs k > 6 separately; pre-register the headline aggregation formula.
- **M27 (P0)** Identical oracle inputs for core isolation; identical trained bridges for the grafts; A1 defined via a fixed orthonormal subspace U (layer and seed declared).
- **M28 (P0)** 5 samples per cell, unbiased pass@1, the "Success@3-rounds" protocol with an identical trace schema, and an AST ban on fitting/optimization in agent code for both arms.

### Baselines and rigor
- **M29 (P0)** Qwen baselines: identical inputs, recommended sampling (thinking never greedy), `max_new_tokens ≥ 16,384` for thinking with truncation reported, a 3-shot column, constrained scoring, and a PAL/tool baseline.
- **M30 (P1)** Editing baselines: IKE/RAG (dev-tuned top-k), MeLLo, MEMIT, WISE/GRACE, and LoRA + replay with an equal tuning budget.
- **M31 (P1)** Safety baselines: probe + rule, Llama-Guard-3-1B / Qwen3Guard-Gen-4B, in-context policy prompting, and per-policy LoRA adapters with measured swap latency.
- **M32 (P0)** **Dev/test firewall**: every benchmark has a dev split, all RSI iterations run on dev, test is evaluated once per frozen config, and a test-evaluation ledger is committed. The §2.4 "do not declare victory until ALL hold" thresholds become **reporting targets, not an optimization objective on test**. As written, the autonomous RSI loop over test sets is adaptive overfitting.
- **M33 (P1)** Statistics: exact paired McNemar, Wilson CIs, Holm–Bonferroni within each claim family, a hierarchical bootstrap (agent × task × sample) for Pillar A, and 3 training seeds on the headline metrics.

---

## 8. Required v4 → v5 code deltas (from reading `qwen_dualrail.py` / `wsp_lang.py`)

1. `wsp_lang.parse_wsp_script` DFA: `assert 2 <= n_states <= 4`, a fixed `n_events=4`, and `EVENT_NAME_TO_IDX` with 4 events. `compile_v4_dfa_machine` asserts `D == V4_D_REG (160)` and hard-codes the 4-event R[32..35] / 4-state R[36..39] layout, with default `max_seq_steps=34`. All of this must be generalized (M7, M14).
2. `compile_v4_graph_machine` / `compile_v4_kv_bank`: single-token keys (`at[src_tid]`), no relation binding, `hop_thresh=0.70` hard-coded, no collision audit, capacity `V4_N_HOP_ENTRIES=512` (CF-500 plus MQuAKE edit pools need more and must stay in separate slots). `edit_v4_graph_edge_inplace` edits only the value (M2–M4, M11).
3. `CONCEPT_NAME_TO_IDX` is an agentic-security concept set, not BeaverTails, so a new pre-registered concept map is needed (M16).
4. `ZeroMemPointerBridgeV4.write_pointer_to_mar` copies **one** softmax-attended token's `ê0` (attention temperature 1 in training vs 4 at eval, which is a train/eval mismatch to document). Span pooling, exact sign snapping and canonicalization are needed (M10, M11).
5. `decode_mar_logits`: single-token boost `240·(sim − 0.58)`. Multi-token readout and inhibition after emission are needed (M13, M22).
6. `ZeroInitReadoutBridge` reads only 10 pins and gives no entity write-back into `h_soft`, so MQuAKE B/C cannot compose (M13).
7. `LowVRAMW8QuantContext` is weight-only and per-row; add per-tensor W8 and per-token A8 hooks (M5).
8. `extract_frozen_backbone_states` uses `use_cache=False` full recomputation, so generation-heavy evaluations (MQuAKE, XSTest, generation EM) are O(T²) per token. Budget for it or add KV-cached incremental bridge execution.
9. `RegularizedSemanticWriteBridge` (v4) reads L12/L24 with 8 ALiBi heads, including global ones. The blueprint's `SymbolicLocalBridge` uses 4 local slopes, which cannot align natural-format operands (M15). `FrozenGeometrySemanticBridge` (L24/28/32) is a new module.

---

## 9. Bottom line for the coordinator

- **GO WITH MANDATORY FIXES at Night-1 scope:** Pillar A with the redesigned arms (M23–M28), plus Chomsky, Arith, CounterFact-500 and retention gates after the numerics and interface P0 items.
- **Blocked until redesigned:** MQuAKE (M13), TOFU (M18), and the safety suite until M16/M17 land.
- **Remove** the autonomous RSI-on-test stopping rule (M32).

With these fixes, the strongest honest paper claim is: *the WSP mechanism executes exact, quantization-invariant, hot-swappable programs inside a frozen LLM, with causal proof by program swap*. It is not that NeumannNet out-scores every SOTA editor or guard on accuracy.
