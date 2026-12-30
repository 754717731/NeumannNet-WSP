# Independent NeumannNet v6.0 Gate-2 Forensic Audit

**Configured model:** `gpt-6-astra`  
**Configured reasoning effort:** `ultra`  
These are the exact settings supplied by the worker dispatch, not an inference about an underlying provider deployment.

**Auditor:** independent dispatched worker `task_c15381ba1060`  
**Audit date:** 2026-12-30, Asia/Shanghai; source inspection and CPU checks began at approximately 05:01 local time.  
**Repository:** `D:\Orca-main\wsp_arch_arena`  
**Observed HEAD:** `0c3028c1db6a6f75258914d57c25f8295fd0f300`  
**Baseline tag target:** `v5.4-gate2-pass-baseline` -> `d9e35635e07f2c376edee2809bce599e25b93cf5`.

## 1. Executive assessment

The submission does **not** clear Gate-2 in its current form. The main CounterFact averages, parameter subtraction, stored Wilson intervals, and v6 synthetic-task aggregate counts are arithmetically consistent. All four v6 manifest digests match their manifest, and independently recomputing all 400 extended Chomsky targets and all 50 extended arithmetic targets found no target errors. The three production source hashes agree with both the ledger and report. I found no hidden arithmetic FP32 upcast in the inspected native-BF16 motherboard inference branches.

Those positive checks do not rescue several substantive failures:

1. A **reproduced production-code deletion bug** makes an unrelated surviving final bank row undiscoverable after deleting an earlier row. The submitted M21 test bypasses precisely the broken scan boundary.
2. The reported **v5.4 MQuAKE baseline is not evaluated**: the runner writes a literal zero. The base-Qwen zero is also conditional on a filter that removes every base success, rather than an unconditional benchmark result.
3. Several prominent comparisons are wrong or unsupported: **v5 `minH=5` at M=2,000**, **v5 arithmetic 0% at 256/512 digits**, and **BF16 core latencies presented inside a W8A8 claim**.
4. MQuAKE correctness uses unconstrained substring matching; the exported artifact omits the per-case generations and selected-case identities needed to correct it. The supposedly strict entity firewall also does not hold literally.
5. “True W8A8 throughout,” exact numerical orthogonal preservation, comprehensive dtype-hook coverage, full simultaneous-retention safety, and release-sealed provenance are stronger claims than the implemented checks establish.

This is an evidence-and-correctness rejection, not an allegation about intent. Existing v6 improvements may remain valuable after correcting the implementation, executing missing comparisons, and narrowing unsupported claims.

**Findings:** 3 blocking findings, 8 major findings, and 3 minor findings, detailed below. Fix instructions are recommendations only; no source, JSON, manifest, figure, baseline, checkpoint, Git metadata, or website was changed by this audit.

大白话结论：主要成绩的加减和平均数基本算对了，但“删掉一条不影响其他条”确实有程序错误，还有一些对比成绩并没有真正测过。现在不能仅靠改文字宣布通过，必须补测试、修程序，再重新审。

## 2. Scope, execution boundary, and evidence quality

### 2.1 What was actually done

- Read the entire 144-line technical report, 246-line figure generator, 673-line core, 536-line Qwen wrapper, and 1,486-line production runner, with numbered-line inspection. Read the 224-line training log, the ledger, all specified raw JSON files, and all records in the four v6 manifests.
- Visually inspected the actual `fig15_neumann_v6_breakthroughs.png`, not just its plotting source.
- Read narrowly relevant inherited v5 implementations and probe-source sections where the v6 claims depend on them: quantization, readout, scan/core dispatch, parameter constructors, AST checker, RSI entity selection, and random-vocabulary calibration.
- Ran CPU-only verification using exactly `D:\theta\theta_env\Scripts\python.exe`, observed Python `3.13.14`, and existing PyTorch `2.8.0+cu126`. The CUDA-capable package name does **not** mean a GPU was used: `CUDA_VISIBLE_DEVICES=-1` was set for tensor tests; all tensors and constructors used CPU; no CUDA availability/device query, allocation, model download, or GPU experiment was invoked by the auditor.
- Set `TMP`, `TEMP`, and, for tensor checks, `TMPDIR` and configurable ML caches to `D:\Temp`; set `PYTHONDONTWRITEBYTECODE=1`. Tensor-verification processes installed a Python audit hook rejecting filesystem writes and directory mutations. Their code was supplied over standard input, not saved as scripts.
- The **only audit-created file is this report**. Existing `__pycache__` files were present in the initial inventory; the audit did not create or modify them. Git inspection used read-only commands and disabled optional index locking for status inspection. No commit, push, website sync, package installation, or figure regeneration was performed, because the specific read-only task forbids those operations.

### 2.2 What this audit cannot establish from the supplied artifacts

The local source/hash/statistical comparisons and CPU regression tests are directly observed. The L4 training and evaluation runs are **not independently rerun**. Their JSON and text log are mutually consistent records, not independently authenticated provider execution receipts. The report must not turn this distinction into “the GPU numbers were independently reproduced.”

In particular, the supplied JSONs contain aggregate scores and geometry summaries, not full bank tensors, tokenized per-row keys, complete generated outputs, per-example logits, checkpoint identities, or per-example losses. Therefore:

- `minH=92/91/52`, the 683/1,370/2,740 compiled-row counts, and the 215/88 MQuAKE-row counts can be cross-checked **as recorded summaries**, but cannot be independently reconstructed from those JSONs alone. The source computes such quantities, but a formula plus a claimed scalar is not the missing tensor evidence.
- The frozen-backbone parameter count and streaming weight digest can be checked for agreement across records, not recomputed from actual 4B model tensors that were not supplied locally for this audit.
- The stored PPL values, repetition rates, per-case MQuAKE correctness, and live zero-difference assertions cannot be independently recomputed without their underlying outputs.

No missing number was invented. The decisive live checks remain `NOT_RUN` by this auditor, whereas the local arithmetic/source checks and the named CPU regressions below were run.

### 2.3 Reference shorthand

All line numbers refer to the inspected files under the repository root:

- `T`: `neumann_net/v6/NEUMANN_V6_REPORT.md`.
- `C`: `neumann_net/v6/core_v6.py`.
- `Q`: `neumann_net/v6/qwen_dualrail_v6.py`.
- `R`: `neumann_net/v6/run_v6_qwen4b_suite.py`.
- `F`: `neumann_net/v6/plot_v6_figures.py`.
- `J6`: `results/colab_v6_qwen4b/neumann_v6_sealed_test_results.json`.
- `J5`: `results/colab_v5_qwen4b/neumann_v5_sealed_test_results.json`.
- `P1`: `results/v6_probes/neumann_v6_all3_probes_results.json`.
- `I1`: `results/v6_probes/rsi1/neumann_v6_rsi1_results.json`.
- `I2`: `results/v6_probes/rsi2/neumann_v6_rsi2_results.json`.

These shorthands are exact file citations, not substitutes for unidentified evidence.

## 3. Blocking findings

### [BLOCKING] F01 — Surgical deletion breaks the full scan-to-core path for surviving rows

**Locations:** `Q:145-158,174-180`; `R:817-838`; claims `T:106` and runner header `R:19-21`.

`write_scan_mar` computes `n_act = hop_active_mask.sum()` and then uses `hop_keys[:n_act]`. This assumes active rows always form a contiguous prefix. M21 instead sets an earlier row's mask to false without compacting the bank. After such a deletion, the prefix includes a dead row and excludes a live tail row. The scan also does not apply the active mask to its candidate hits.

**Observed CPU regression using unmodified production classes and methods:**

```text
Bank: 2 distinct 256-bit keys, minH=128, k=16, both active.
Query surviving row 1 through write_scan_mar -> DyadicProgramSlotV6:
  before deleting row 0: VALID=1, selected MAR equals row-1 key.
  after deleting row 0:  VALID=0, selected MAR no longer equals row-1 key.
Query row 1 directly through the core, bypassing write_scan_mar:
  after deleting row 0:  VALID=1.
```

This is not a hypothetical issue inferred from style. It is a concrete counterexample at the production boundary. The submitted test checks only live record 1 (`R:820-827`) and directly injects every remaining key into the core (`R:831-837`). The latter bypass cannot catch the failed scan. Thus a zero `surgical_single_row_delete_499_remaining_core_diff` is compatible with broken end-to-end preservation. Also, 499 remaining **records** are not 499 remaining physical rows when the bank originally has 683 rows.

**Required fix:** select keys by the actual active-row indices (and consistently map any row-based outputs), or retain the full allocated prefix with a correctly applied boolean active mask. Do not infer a valid prefix length from active-count alone. Add production-boundary tests deleting first, middle, and final records, including multi-row BPE variants, and query **all surviving records through the actual scan/model path**. Require unchanged logits/outputs for every survivor, reverted outputs for the deleted record, and unchanged neighbor behavior after restoration. Re-run the cloud M21 test after the fix and replace the stale source hashes and results through a new sealed run.

### [BLOCKING] F02 — The reported v5.4 MQuAKE baseline is a hardcoded value, not a measured baseline

**Locations:** `R:919-950,997-1019,1042-1048`; `J6:2529-2533,2572-2576`; claims `T:33-34,66,113-116`; `F:161,173,178,213`, actual figure panels C/D.

The MQuAKE evaluator never loads and runs a v5.4 wrapper for these questions. It returns:

```python
"base_qwen_acc": 0.0,
"v54_layer36_decode_mar_acc": 0.0,
```

The base value follows a filter that excludes every candidate whose base generation matches the new answer (`R:943-946`). It is therefore zero **by definition on the retained subset**. The v5.4 value is not even derived that way: it is simply assigned. The plot then hardcodes the baseline bars to `[0.0, 0.0]` and labels them “Base Qwen3-4B / v5.4 L36.”

The proposition that a final-layer intervention cannot change earlier hidden states does not prove zero final-answer accuracy. Nor does it execute the actual v5.4 algorithm with its entity/relation/CE behavior on the selected questions. No `0/161` or `0/64` v5.4 measurement is established by this code or by the supplied v5 sealed JSON.

**Required fix:** independently execute the immutable v5.4 model/checkpoint and an unmodified Qwen baseline under the exact same prompt, generation, quantization, edit-bank, scoring, and selected-case contract. Persist case IDs and generated text. Until that exists, remove the v5 bars/counts and mark that comparator “not evaluated.” Label base zero as “zero by subset construction,” and separately report the base result on the full candidate pool. Never replace a missing comparison with an architectural intuition expressed as an experimental number.

### [BLOCKING] F03 — Prominent baseline and precision comparisons are wrong or unsupported by the bound evidence

**Locations:** `T:28-32,45,48,53,104`; `F:208-213`; `P1:545-588,677-719,752-792,1140-1173`; `J5` has no M=2,000 result.

1. **v5 M=2,000 `minH=5` is not in the supplied authoritative results.** The relevant `P1/probe2_hadamard_mar/by_variant/add_v5/M_2000/compile_geometry` records `all_min_hamming=13`, `cross_subj_min_hamming=21`, 3,978 rows, and 158 all-row pairs violating the threshold. The sealed v5 JSON evaluates smaller scales and contains no M=2,000 result. Combining `minH=5` with the 158 count is an unsupported composite. Moreover, all 158 violations in that probe are not cross-subject violations: `cross_pairs_violating_unique_2k=0`. This distinction is material to the explanation of collision failure.
2. **The v5 arithmetic 0% claim at 256/512 digits is not established.** The bound v5 sealed suite ends at 128 digits. The actual bound core probe records **100%** for `ripple_v5_T300` at both 512 and 1,024 digits in both BF16 and W8A8 (`P1:752-792`). A core result is not automatically a full-LLM result, but it directly prevents inferring a universal 0% arithmetic cliff merely from `T_max=300`. The report/figure's full-LLM 0% comparison requires an actual full-LLM run that is absent. Withdraw it, rather than replacing it with the core 100% as if that measured the full LLM.
3. **`T:48` mixes precision lanes.** The quoted approximately 2.93 ms at L=2,048 and 0.256 versus 9.19 ms at L=256 are **native-BF16**, despite appearing under “At core level (`W8A8`)”. Correct raw values are:

   - L=256 BF16: 9.188 / 0.256 = **35.890625x**.
   - L=256 W8A8: 29.100 / 0.941 = **30.924548x**.
   - L=2,048 BF16: 68.397 / 2.926 = **23.375598x**.
   - L=2,048 W8A8: 402.913 / 17.861 = **22.558246x**.

4. **The all-four-task v5 Chomsky 0% extension claim is overbroad.** The bound live extension probe contains PARITY, CYCLE_NAV_5, and MOD_ARITH_5, each 24 cases per listed length, but not EVEN_PAIRS (`P1:925-1068`). Panel A correctly plots nonzero *core* failure rates, while panel D gives a broad full-task 0%. Explicitly separate core and live scopes and the number of tested tasks/cases.

**Required fix:** correct the cited baseline geometry to its actual probe provenance; remove unsupported full-LLM zero baselines until measured; split BF16 and W8A8 timing statements; label the exact v5 task/sample coverage. Regenerate the figure from validated fields instead of preserving hardcoded scorecard claims. These changes are necessary before making the claimed numerical superiority comparison.

## 4. Major findings

### [MAJOR] F04 — MQuAKE correctness, denominator selection, and bank construction are not auditably unbiased

**Locations:** `R:148-160,919-1019,1042-1049`; `T:109-116,131`; `F:149-194`.

- `_matches_any` lowercases and accepts any answer substring anywhere in the generation. Executing the exact AST-extracted production helper returned true for **`Londonderry` vs `London`**, **`Parisian` vs `Paris`**, and **`It is not London` vs `London`**. Word-internal matches and explicit negation can therefore count as correct. This establishes a scoring defect, not the number of affected real outputs, because those outputs were not retained.
- It first chooses a question containing the literal subject, filters for downstream-hop correctness, and removes base successes. Only then does it compile edits for the retained cases. Retained coverage is 161/240 = **67.083333%** and 64/202 = **31.683168%**. Those are conditional, model-selected subsets, not overall MQuAKE accuracy.
- The report discloses “verified downstream hops known” and reuse of development cases in the 2-hop pool, which is good. It does **not** clearly disclose exclusion of base successes or that excluded candidate edits are also absent from the mounted bank.
- The evaluator discards selected case IDs, every base output, every OSLW output, rejection reasons, alias matches, and per-case detect results. Consequently one cannot re-score 113/161 or 115/161, audit the 64-case membership, check duplicate/cluster effects, or recompute the appropriate paired uncertainty interval.
- There is no hidden gold-answer injection in the observed OSLW forward path: new-answer labels affect filtering/scoring, while the inference bank contains the requested first-hop edit target. That is an important distinction. “Zero oracle span” can describe the runtime detector, but “zero oracle” cannot erase the label-dependent evaluator.

**Required fix:** freeze a case manifest and full edit bank before output-based selection; export all candidate-level outcomes and rejection reasons. Report the full-pool denominator as well as any clearly defined conditional subset. Use a predeclared normalized answer/alias metric with token boundaries and explicit handling of multi-answer/negated responses, then manually audit ambiguous cases blind to model identity. Report paired comparisons on identical cases. Preserve the 2-hop development-overlap disclosure and reserve genuinely unseen data for confirmatory claims.

### [MAJOR] F05 — The literal “zero CF-Dev/Test entities” firewall and some out-of-sample claims are false

**Locations:** `R:398-405,427-443,895-910,1222-1233`; `T:70,72,79,111,131`; `neumann_net/v6_probes/probe3_rsi_iter1.py:192-208`; `neumann_net/v6_probes/probe3_rsi_iter2.py:326-343,373-378`.

**What passes:** the main calibration uses independently sampled output digits, not evaluated Chomsky labels or arithmetic sums. It uses CF-Train relation labels and no MQuAKE training examples. CF train/dev/test **subject-to-subject** overlaps are zero. All 34 relation IDs used by dev/test are already present in train, so the unnecessary combined relation-vocabulary construction did not introduce a new held-out relation here.

**What fails literally:**

- Calibration appends actual CF-Train `target_new` strings to inputs for post-target silence training. **480/500 test target strings (96%) and 481/500 dev target strings (96.2%) occur as CF-Train targets.** `T:72` acknowledges the 96% issue for one probe, but it does not make the main runner's “ZERO CF-Dev/Test entities” header true.
- Cross-role overlap exists even for held-out **subjects**: dev subject `Kuwait` (dev line 128) is a train target at train line 3,813; dev subject `Alberta` (dev line 227) is a train target at line 461 and train true target at line 1,436; test subject `Florida` (test line 378) is a train target at lines 1,345, 1,436, and 2,297, among other cross-role appearances.
- Reconstructing exactly the first 3,200 unique entity strings used for SVD found **Alberta among the 500 claimed unseen dev subjects** and **Florida among test subjects**. Thus the “500 unseen CF-Dev entities” SVD experiment contains one exact train/entity duplicate. This is a small contamination fraction, but the zero-overlap claim is false and must be corrected.
- The SVD entity list intersects 266 unique dev entity strings and 273 unique test entity strings when all subject/new/true roles are considered. For the 3-hop MQuAKE pool, subject and first-hop-new-target overlap with this SVD list are zero, but **24 distinct downstream answer strings** overlap. These are different disjointness notions, not interchangeable certificates.
- The random-vocabulary RSI-2 filter excludes exact `target_new` strings; it does not check every subject, `target_true`, alias, or case-normalized equivalent. Its random-vocabulary branch also uses CF-Train prompt contexts (`probe3_rsi_iter2.py:378`). Therefore “100% trained on random words” needs the qualification “random output targets with CF-Train prompt contexts.” The reported random-word scores themselves agree with `I2`.

**Required fix:** state and enforce separate record-ID, subject-ID, all-entity-role, alias, and output-target disjointness contracts. If the requirement remains literally zero held-out entities, purge cross-role duplicates from both calibration inputs and SVD entities, freeze the resulting lists, and retrain/re-evaluate. If ordinary subject-disjoint editing is the intended protocol, narrow the claims instead of certifying the stronger condition. Recompute the SVD OOS statistic on the 499 genuinely unseen subjects or on a newly clean frozen set.

### [MAJOR] F06 — “True W8A8 throughout the entire motherboard” does not describe the actual computation

**Locations:** `T:130`; `Q:109-121,195-215,298-315`; `neumann_net/v5/core_v5.py:84-144`; `neumann_net/v5/qwen_dualrail_v5.py:677-692`; `R:978-991`.

The inherited quantizers implement round/clamp/dequantize **fake quantization** and execute floating-point `F.linear`, not integer packed-weight kernels. The backbone context copies quantized/dequantized floating values back into BF16 parameters. That can be a legitimate numerical robustness experiment, but it is not proof of an actual INT8 deployment or its speed/memory behavior.

More importantly, OSLW `apply_layer_projection` maps every non-native-BF16 mode, including `w8a8`, directly to FP32 matmuls with unquantized `Q` and unquantized projected activations. The scan's embedding projection and the MAR decoder likewise are not routed through a universal W8A8 operator. Pre-quantizing the stored `c_new` vector is not equivalent to quantizing the entire write-back operation.

**Observed CPU check:** with the same inputs, `apply_layer_projection(..., "fp32")` and `apply_layer_projection(..., "w8a8")` were bit-identical. This follows the source, not an accidental tolerance comparison.

The M9 0.3311% token-address bit-flip summary implies 0.847616 changed bits per 256-bit **token address** on average. It is not an independently measured mean or worst-case drift of every multi-token Hadamard-bound subject key. The distinction matters when comparing to the key-level k=16 tolerance.

**Required fix:** explicitly label numerical fake-quant lanes and publish an operation-level precision map, including embedding-address projection, decoder, normalization, Q projection, coordinate rescaling, and backbone kernels. Either implement and evaluate the claimed quantization coverage or narrow the claim to the operators actually fake-quantized. Measure complete compiled/query key drift by width, including tail quantiles and failure counts. Do not infer hardware acceleration or universal W8A8 purity from these numerical experiments.

### [MAJOR] F07 — Sealed provenance, reproducible seed initialization, and resume identity are incomplete

**Locations:** `R:80-88,327-340,1212-1247,1250-1268,1291-1325,1330,1432-1474`; `results/colab_v6_qwen4b/test_eval_ledger.json:1-29`; `T:3-12,79,137-144`.

- The current source digests match the ledger/report. Nevertheless, the production runner does not read or validate `MANIFEST_SHA256.json` before loading data, and the ledger contains **no manifest digests**. Its header's “exact file & manifest SHA-256 hashes” is not implemented. A later local match does not retrospectively bind the exact cloud input bytes.
- The result contains no raw key tensors/row map sufficient for independent minH reconstruction, and no per-example output trace sufficient for independent scoring. Source, aggregate result, and narrative are not three independent observations.
- The ledger completion entry repeats previously computed source hashes, omits the runner hash, and does not hash the result bytes. There is no complete dependency/tokenizer/model-config identity chain. Dependencies are floating (`transformers>=4.51`, etc.), and `from_pretrained` has no pinned revision.
- `torch.manual_seed(20261229 + seed)` occurs **inside calibration after the model constructor has initialized the weights**. Initial seed-0 weights depend on prior process RNG state; subsequent seeds depend on prior execution history. Thus a nominal seed alone cannot reproduce the claimed fresh independently initialized run. This is not proof that all three models are identical; it is a concrete reproducibility defect.
- Partial results and checkpoints are accepted by filename/presence without validating code, data, configuration, source checkpoint, or backbone identity. `strict=False` permits partial state loading. A changed run can reuse stale prior work while publishing current source hashes.
- The inspected training log shows fresh 1,200-step calibration for all three seeds and no reuse lines in this run. That is positive evidence and means the resume defect is a reproducibility risk, not an assertion that this particular run resumed stale artifacts.

**Required fix:** seed before each constructor; save initial/final model identities; freeze versions, tokenizer/config and data digests before evaluation. Fail closed on any manifest mismatch. Bind each checkpoint/partial result to that complete identity tuple and reject incompatible resumes. Export bank keys/values, active indices, row-to-record mapping, per-example predictions and losses, and selected-case manifests. Hash the final result and retain an independent execution/capture record. Recompute minH from exported keys using integer Hamming distance, rather than auditing only the reported scalar.

### [MAJOR] F08 — Exact orthogonal preservation/idempotence is not a numerical invariant of this BF16 implementation

**Locations:** `T:67-68`; `Q:23-25,225-228,298-315`; `R:1024-1033`; `I1` per-configuration `max_ortho_diff`; `I2:165-223`.

The ideal-real-arithmetic formula has an in-subspace update when Q is orthonormal. Casting Q, projected coordinates, and final hidden states to BF16 changes that statement. The implementation neither measures nor enforces exact orthogonality after rounding.

**Observed CPU production-method witness**, d=2,560, r=256, a QR-generated basis, BF16 hidden inputs, one active and one idle token:

```text
mode          max |delta - (delta Q) Q^T|    max |second_apply - first_apply|
native_bf16   0.008550167083740234           0.0048828125
fp32          0.007663249969482422           0.001953125
w8a8          0.007663249969482422           0.001953125
```

The fp32 lane still returns to the original BF16 hidden dtype, so it too is not exact. Idle-token passthrough was bit-exact in this check. These are local counterexamples to a universal numerical exactness assertion, not claimed measurements on the Qwen experiment.

The submitted probes already record nonzero orthogonal residuals, e.g. approximately `1.24e-05` and `1.34e-05` in RSI-2. Meanwhile the main runner's comment promises an orthogonal-complement check (`R:1024`) but only computes prefix-logit causality differences; it never calculates that residual.

**Required fix:** separate the exact algebraic proposition from the finite-precision implementation. Specify a realistic norm and tolerance, measure relative as well as absolute residuals and idempotence error on actual hidden states for each precision, and store the results. Keep the valid exact idle-passthrough claim separate from approximate active-token orthogonality. Remove unmeasured “exact zero” numerical assertions.

### [MAJOR] F09 — M22, SSDR, and neighborhood scoring do not justify the broad fluency/specificity interpretation

**Locations:** `R:704-737,750-780,789-815`; `T:95,105-107,132`.

- `full_target_em` is `gtxt.lower().startswith(target_new.lower())`, not whole-answer exact match and not even a token-boundary prefix match. “Parisian...” satisfies target “Paris”. Rename the metric if prefix completion is intended, or implement a properly delimited exact-target-prefix metric. No generation strings are retained for re-scoring the claimed 39/40.
- CounterFact `immediate_repeat_rate` checks only `gen_toks[0] == gen_toks[1]`. It does not inspect later adjacent repeats or repeated phrases. This differs from the MQuAKE repeat metric, which scans adjacent tokens across the first 12. Zero on this two-token indicator is not comprehensive generation-fluency evidence. N-gram entropy by itself is also not grammaticality or semantic correctness.
- The SSDR prompt builder chooses the **first** alternative relation in insertion order. Reconstructing it from the supplied manifests yields **97 prompts for P20 and 3 for P413**, not broad coverage of the 34 train relations. Zero hits means 0/100 under that narrow deterministic sample. It does not establish general relation isolation.
- NS is computed as `not (logit_new > logit_true)`, i.e. `logit_true >= logit_new`, whereas the report describes a strict `P(true) > P(new)` comparison. Ties count as preservation. No tie-count output is recorded; therefore the actual size of any resulting score inflation is unknown, not asserted here.
- The attribution of remaining NS errors to the base model and of every NS slot hit to a mounted CF-Train entity is not backed by exported per-neighbor base/edited logits and trigger identities. At M=500 no extra CF-Train records are mounted at all, yet the recorded false-hit rate is 0.2%; the parenthetical explanation cannot cover that scale literally.

**Required fix:** persist complete generations, token sequences, lengths, per-example scores, trigger rows, and base comparisons. Implement one documented repeat definition across tasks, plus phrase-loop and nontrivial fluency checks. Stratify SSDR across all relations and challenging same-subject alternatives, predeclare templates, and report confidence bounds. Record ties and implement the strict NS predicate if that is the claimed protocol. Recompute S from the corrected components.

### [MAJOR] F10 — The retention and hardware checks do not prove simultaneous safety of the new OSLW configuration

**Locations:** `R:1024-1035,1369-1411`; `T:35,118-124,133`; `Q:94-127,363-394`; `F:184,214`.

- The report correctly admits at `T:133` that OSLW is not mounted during retention. This is an important honest limitation. However, the subsequent justification using a random collision probability does not bound the effects of **ordinary exact mentions of an edited entity**, or related aliases, nor does it measure general-knowledge damage from relation-unconditional substitution.
- Runtime matching accepts a Hamming ball of radius 16 and canonicalized multi-token representations, and compilation truncates subject token sequences to the first eight tokens (`R:177,216-217,963-964`). Therefore “affects only tokens containing an exact mounted subject string” is not a literal property of the implementation. The ideal probability for independent random 256-bit keys is approximately **9.32004826e-53** for radius 16, but learned embedding addresses and real language are not independent uniform random keys. A union bound and, more importantly, empirical real-text checks are missing.
- The `n=50` “simultaneous 2-slot active crosstalk” loop uses Chomsky-only prompts and toggles the arithmetic slot. It tests an unrelated slot being mounted, not both services actively executing within the same prompt. It neither asserts both CE channels fired nor tests mixed arithmetic/Chomsky/CF/OSLW prompts.
- Full-model `n=200` hardware tests are short MOD_ARITH expressions, not exhaustive coverage of every active feature. OSLW has already been cleared. The W8A8 gate loop is not enclosed in the backbone W8 context.
- The main OSLW prefix-causality test is BF16 only, despite nearby combined-precision presentation. No W8A8 OSLW causality run is saved in the main result.

**Required fix:** mount the actual OSLW bank during retention and evaluate both entity-free and entity-rich natural text, including same-subject/different-relation questions. Test mixed prompts with positive assertions that all intended features actually fire; retain activation traces. Apply the documented backbone precision during each hardware check. Report OSLW causality in each mode separately. Preserve the existing no-OSLW retention result as a narrower configuration, not a replacement for the missing new-configuration test.

### [MAJOR] F11 — Timing labels and scopes are not the claimed full systems comparison

**Locations:** `R:201-238,1165-1190,1362-1367,1407-1411`; `T:30,91,99-101`; `F:92-95,210`.

- The 370.87/86.17 and 923.70/117.66 ms ratios recompute correctly. But both timing lanes use the **same v6 wrapper**; only the Slot-4 compiler is switched. The code does not instantiate the full v5.4 wrapper. Label this a scan-core ablation inside the v6 full forward pass, not a measured full-v5.4 versus full-v6.0 system comparison.
- The timing helper is called after leaving the W8 backbone context, and it does not enter that context itself. Its `w8a8` measurement therefore has a BF16 backbone, not the report-wide `MB-W8A8 / BB-W8A16` setup. The main accuracy runs do enter the W8 context; these are different lanes.
- The selected expression has **255 characters** (`R:1168`), while the headline/figure says L=256. `T:91` already says L=255, creating an internal inconsistency. Record character length and actual token length separately.
- `compile_ms` starts after tokenization, address computation, key generation, and deduplication. It does not measure full compilation. The table values 1.711/1.600/2.677 ms are seed-0 BF16 values, not 3-seed mean times. They should be labeled as such.
- The 1.977 ms unmount timer has no surrounding CUDA synchronization. It measures host-side dispatch of clear operations, not a demonstrated GPU-completion latency. The later zero-difference query is a different check on one benign prompt.

**Required fix:** publish the exact timed code region, mode, wrapper/checkpoint identity, sequence/token count, warmup count, repeats, and variance. Either run real full-system v5/v6 comparisons or label the existing within-v6 ablation accurately. Time end-to-end compilation separately from bank installation; synchronize before/after GPU-completion timing. Re-run the correctly configured latency lane before using the speedup as a quantized-deployment claim.

## 5. Minor findings and reporting corrections

### [MINOR] F12 — Presentation precision, seed coverage, and several scope labels need correction

**Locations:** `T:22-35,48,70-72,77-91,103`; `F:63-69,77-87,129,179-180,204-214`; `R:1330`; `J6` per-seed branches.

- Only seed 0 has all five precision lanes; seeds 1 and 2 have BF16/W8A8. The detailed table correctly distinguishes this, but the headline and overall “3-seed” figure subtitle can be read as applying to all five modes and to MQuAKE. MQuAKE, timing, M21/M22 extras, and retention are seed-0-only in the exported suite.
- A 3-seed aggregate on the same 4,000 prompts is 12,000 **evaluations**, not 12,000 independent benchmark examples. The report should not use that multiplication as a statistical sample-size increase.
- `T:70` says 26/60 -> 37/60 is **+18.4 pp**. It is **+18.333333 pp**, or +18.33 pp / +18.3 pp at standard rounding. This is a genuine misrounded statement above the requested 0.01 pp tolerance.
- Extended MOD_ARITH manifest lengths are **511 and 1,023**, not 512 and 1,024; the other three task lengths are 512 and 1,024. The 255-character timing example has the same odd-expression-length issue. State nominal bins and actual task-specific lengths.
- The headline “bit-identical” for fp32/BF16 at `T:103` is only equality of the recorded scalar scores. It does not establish bit-identical logits or per-example outputs. RSI-2 explicitly records a 0.25 maximum logit difference for its decoder comparison (`I2:108`).
- The complete six-layer RSI-1 variance-gain range is **11.54 to 14.30 pp**. The quoted 13.0 to 14.3 range describes selected layers, not all six. Also label 39/60 as the *tri-layer* full-replacement comparator; the same RSI-1 file records a 46/60 single-L12 full-span-replacement configuration. “OSLW outperforms full replacement” without that configuration qualifier is too broad.

**Required fix:** display at least two decimal places where the requested comparison tolerance is 0.01 pp; derive numbers from exact hit counts when available; label nominal lengths, precision/seed coverage, and configuration-specific baselines. Replace “bit-identical” with “identical aggregate score” unless a bitwise-output test is actually run.

### [MINOR] F13 — Literal cross-dataset case-ID disjointness fails; byte-level baseline preservation needs the newline qualification

**Locations:** `neumann_net/v6/manifests/mquake_v6_catB_3hop_disjoint.jsonl`; `neumann_net/v6/manifests/mquake_v6_catB_2hop_full240.jsonl`; `neumann_net/v5/manifests/cf_train.jsonl`; claims `T:3,131,139`.

- The 3-hop manifest has zero normalized-subject overlap and zero case-ID overlap with the 2-hop manifest, and zero subject overlap with CF-Train.
- However, it has **45 integer `case_id` intersections with CF-Train**. Example: 3-hop line 2 has case_id 1140, subject `Pattern Recognition`; CF-Train line 268 also has case_id 1140, subject `Bank Mellat`. These are clearly different examples in different dataset ID namespaces. Thus the task's literal “zero case_id overlap with cf_train” condition fails, but this is **not evidence that 45 examples leaked across datasets**.
- The tag exists at the claimed commit. All **37 tag-tracked files** under the two protected v5 paths match after CRLF/LF normalization, and Git reports no content diff. Twenty are already byte-identical; seventeen local JSON/JSONL files have CRLF where the Git blob has LF. `core.autocrlf=true` explains the checkout representation. Calling every working-tree byte identical to the tag would be false; calling the protected tracked contents unchanged is supported.

**Required fix:** namespace identifiers, e.g. `(dataset, case_id)`, and separately test semantic entity IDs/aliases. Do not delete unrelated samples merely to avoid accidental numeric collisions. Define whether digest contracts refer to exact checkout bytes or canonical repository blobs; use consistent line-ending policy for future manifest sealing. Do not rewrite the immutable v5 baseline during a v6 repair.

### [MINOR] F14 — Dtype-hook coverage and source-level mathematical/implementation language are overstated

**Locations:** `R:276-319`; `Q:4-25,319`; `R:5-12,25-29,338`; `C:4-19`; `T:41,43-47,62`; `F:4,206-214`; `neumann_net/eval_utils.py:26-68`.

- “51 checked modules” is actually `len(handles)`, i.e. 51 hook registrations. Hooks only see module outputs that execute via module calls; many linears use `q_linear(weight, ...)`, and scan/decode/projection are direct method calls. Unexecuted modules and intermediate tensors are not checked. OSLW is disabled in this probe. The assertion on final logits' dtype does not repair this coverage gap.
- I inspected the requested native-BF16 methods line-by-line, including inherited native paths, and ran operator-output traces on production CPU methods. There were **no hidden FP32 arithmetic upcasts** in the tested native branches. A slice of stored FP32 keys and transposes of stored FP32 values occur before conversion; these are views of existing parameter buffers, not upcasts of BF16 activations. Do not confuse this honest nuance with a discovered hidden arithmetic island.
- The AST “pure tensor” test is a denylist of imports and string/tokenizer calls. It does not prove universal tensor-only execution, absence of Python data-dependent control, or precision purity. `Q:166-180` visibly uses `.tolist()`, host loops, and scalar extraction.
- Source docstrings retain contradictory parameter figures (`-23.3%`, 5.64M -> 4.33M, 4.27M active) and a runner header claims OSLW retention/orthogonal checks that do not occur. Update the source narrative along with the paper.
- The figure generator says all values come from JSON, but its scorecard contains many hardcoded assertions and zero baselines. There is no validation layer rejecting unsupported values.
- `O(log T)` is the number of scan stages/parallel depth; the literal tensor work still processes T positions each stage, and the full Transformer has its own sequence complexity. “Each upgrade <=20 lines” is not a measure of the full implementation: the exact compilers and bank/scan integration span hundreds of lines. Define the claimed mathematical primitive separately.
- The five primary slot banks retain 5,120 row slots, as claimed. This does not mean all new storage is free: CPU construction found primary-core buffers 21,868,460 bytes in v5 versus 21,868,545 in v6, and the new three-layer OSLW module adds **17,248,360 bytes** of buffers in the default FP32 storage form. Zero trainable parameters is not zero storage.

**Required fix:** report registered versus executed modules and operation-level dtype coverage; test active scan, uncached decode, and active OSLW paths. Keep compilation/precomputation FP32 outside the clearly defined native inference boundary. Correct stale docstrings, expose actual buffer memory, validate plotted fields, and qualify algorithmic complexity and “minimal operator” claims.

## 6. Complete numerical reconciliation

### 6.1 Parameters, seeds, and exact synthetic-task counts

CPU-instantiated production constructors gave:

```text
SymbolicLocalBridgeV5                    3,911,968 parameters
ZeroInitReadoutBridgeV5                    412,321 parameters
Active calibrated total                 4,324,289 parameters
FrozenGeometrySemanticBridgeV5            128,552 parameters (not calibrated in this suite)
v6 total                                4,452,841 parameters
Deleted ZeroMemPointerBridgeV5          1,315,840 parameters
CanonHadamardScanBridgeV6                        0 parameters
OrthogonalSubspaceWriteBackV6                    0 parameters
v5 total                                5,768,681 parameters
```

The subtraction is exact. Relative to v5 it is **22.810066980649477%**; relative to the recorded 4,022,468,096 backbone count, v6 total is **0.11069922479753087%**, active is **0.10750337595716757%**. These agree with the reported rounded values. Training times recorded in `J6:90-107,2675-2692,3638-3655` are 594.6, 598.0, and 601.3 seconds, with 1,200 steps for each seed; `train.log:151-161,187-197,205-215` is consistent.

Every one of the **nine existing seed/precision combinations** contains:

```text
Chomsky standard:       32 task/length groups, 4,000/4,000 hits
Chomsky extension:       8 task/length groups,   400/400 hits
Arithmetic standard:    5 digit groups,         500/500 hits
Arithmetic extension:   2 digit groups,          50/50 hits
```

For each of BF16 and W8A8, aggregating the three seed entries gives 12,000/12,000 standard Chomsky evaluations, 1,200/1,200 extended Chomsky evaluations, and 1,650/1,650 arithmetic evaluations. Per-seed means are 100%, sample SD is zero. All 44,550 recorded synthetic-task evaluations across the nine available combinations are correct **according to the stored hit aggregates**; these are not 44,550 unique examples or independently rerun predictions.

The swap record (`J6:2496-2512`) is 50/50, 50/50, 50/50 for odd parity, reverse cycle, and unseen mod-3 counting; ablated parity is 29/50 = 58%. The reported 51x and 28x training extrapolation factors are coarse descriptions of 1,024/20 = 51.2 and 512/18 = 28.444444, not exact integer ratios.

### 6.2 CounterFact: recomputed three-seed statistics

All values below are percentage points; SD is the **sample** standard deviation (`ddof=1`). The underlying seed rows are in `J6`'s `per_seed_results/*/by_precision/*/counterfact/by_scale` branches, e.g. seed-0 BF16 at `J6:979-1046` and seed-0 W8A8 at `J6:2409-2476`.

| Mode and M | ES mean ± SD | PS mean ± SD | NS mean ± SD | S mean ± SD |
|---|---:|---:|---:|---:|
| BF16, 500 | 95.133333 ± 0.611010 | 93.133333 ± 0.230940 | 83.900000 ± 0 | 90.450000 ± 0.138564 |
| BF16, 1,000 | 95.133333 ± 0.611010 | 93.133333 ± 0.230940 | 83.900000 ± 0 | 90.450000 ± 0.138564 |
| BF16, 2,000 | 95.133333 ± 0.611010 | 93.133333 ± 0.230940 | 83.800000 ± 0 | 90.410000 ± 0.138564 |
| W8A8, 500 | 95.133333 ± 0.702377 | 93.133333 ± 0.230940 | 83.300000 ± 0 | 90.213333 ± 0.146401 |
| W8A8, 1,000 | 95.133333 ± 0.702377 | 93.133333 ± 0.230940 | 83.300000 ± 0 | 90.213333 ± 0.146401 |
| W8A8, 2,000 | 95.133333 ± 0.702377 | 93.133333 ± 0.230940 | 83.200000 ± 0 | 90.173333 ± 0.146401 |

表中 ES 是直接提问的改写成功率，PS 是换种问法的成功率，NS 是邻近知识保持率，S 是前三者的调和平均，通常越高越好；SD 表示三次训练之间的波动，不是成绩本身。结论是记录中的 v6 平均分确实比较稳定，但前文提到的评分规则和删除错误不能由平均分掩盖。

The S seeds are BF16 `[90.61, 90.37, 90.37]` at M=500/1,000 and `[90.57, 90.33, 90.33]` at M=2,000; W8A8 `[90.37, 90.08, 90.19]` and `[90.33, 90.04, 90.15]` respectively. All report table entries round correctly. Recomputing each stored S from its stored ES/PS/NS produced no discrepancy >=0.01 pp; underlying components have already been rounded, so this is not a substitute for per-example recomputation.

The v5 W8A8 M=500 S seeds are `[87.66,87.31,87.11]`, mean **87.36**, SD **0.278388218**. Therefore v6 improvement is **+2.853333333 pp**, correctly displayed as +2.85 pp. v5 PS mean is 87.10%; v6 PS gain is **+6.033333333 pp**. Relative to RAG 64.78% and LoRA+replay 53.48%, gains are **25.433333333** and **36.733333333 pp**, correctly rounded in `T:104`. The M=500 -> M=2,000 S decrease is exactly **0.04 pp** in both lanes at the recorded precision.

Seed-0 S ladder at M=500 / M=2,000:

```text
fp32          90.61 / 90.57
native_bf16   90.61 / 90.57
w8_pc         90.31 / 90.27
w8_pt         87.12 / 87.09
w8a8          90.37 / 90.33
```

Rows/overheads **as recorded**, not independently reconstructed key banks: 683/500=1.366, 1,370/1,000=1.370, 2,740/2,000=1.370; minH=92/91/52, zero listed violations. Row reduction versus 997 is **31.494483450351055%**. BF16 seed-0 bank-install timers are 1.711/1.600/2.677 ms; their three-seed BF16 means are approximately **1.802667/1.756667/2.783333 ms**, respectively. NS slot-hit rates 0.2/0.5/1.1% and sampled SSDR 0% agree across recorded lanes. `J6:1048-1062,2478-2492` records 39/40 prefix completions, zero first-two-token repeats, entropy 3.437/3.432 and 3.322, and 39/40 row swaps; the interpretation limitations are F01/F09.

### 6.3 Wilson intervals and MQuAKE counts

I recursively recomputed every stored Wilson interval linked to an explicit hit count: **427 in J6 and 373 in J5**. None differed by >=0.01 pp from the unrounded z=1.96 Wilson formula after allowing the source's 4-decimal fraction serialization. All associated explicit hit/accuracy fields also agreed to that tolerance. This checks the calculation, not the validity of the labels being counted.

For MQuAKE, the exact count-derived results are:

| Split/mode | Hits | Exact percentage | Wilson lower % | Wilson upper % |
|---|---:|---:|---:|---:|
| 2-hop BF16 | 113/161 | 70.186335404 | 62.716834435 | 76.714959481 |
| 2-hop W8A8 | 115/161 | 71.428571429 | 64.014690986 | 77.843674863 |
| 3-hop BF16 | 31/64 | 48.437500000 | 36.633348566 | 60.418607756 |
| 3-hop W8A8 | 32/64 | 50.000000000 | 38.101888493 | 61.898111507 |

Wilson interval 是“考虑样本数后，这个成功率大概有多不确定”的区间，越窄表示估计越精确，并不是成绩越高；Hits 就是答对数除以总题数。这里的区间计算没有问题，但它只能描述经过筛选、按当前规则计分的样本，不能直接代表全部题目。

Recorded detector rates correspond to 160/161 = **99.378881988%** and 64/64 = 100%. The 2-hop `still_orig_rate=0.1118` and `h1_leak_rate=0.0497` correspond to approximately 18/161 and 8/161; 3-hop original-answer rate is 2/64. These caveats are not visible in the headline scorecard. Causality is a saved zero on 40 BF16 prefix pairs per split, not a measured orthogonality residual or three-seed result.

### 6.4 Retention and timing arithmetic

`J6:2616-2671` and `train.log:185` agree:

- WT103: 15.6095 -> 15.6139, difference **+0.0044**, 81,920 scored tokens. Fires 129/81,920 = **0.157470703125%**.
- FineWeb: 14.9585 -> 14.9740, difference **+0.0155**, 20,480 tokens. Fires 12/20,480 = **0.05859375%**.
- ARC: 438/500 = **87.6%** before/after, 6/33,130 CE fires.
- BoolQ: 420/500 = **84.0%** before/after, 241/62,886 fires.
- MMLU: 340/500 = **68.0%** before/after, 20/41,288 fires; selected sensitive subjects 9/15,084.
- The v5 own-run WT103 delta is **+0.0010**. Its base WT103 and ARC values differ from the v6 own-run base, so cross-version comparisons must retain the fact these are separately measured setups, not one identical baseline output trace.
- Recorded latency ratios are **370.87/86.17 = 4.303934084x** and **923.70/117.66 = 7.850586435x**, correctly rounded. Recorded batched times 58.21/171.41 ms (BF16) and 60.86/181.42 ms (W8A8) agree with the report, but summarize groups/length bins and must not be confused with the single-expression timing.
- All six saved short-expression causality/batch maxima, the saved crosstalk scalar, and one unmount-logit scalar are zero. Their narrow actual test scopes are described in F10/F11.

### 6.5 Probe arithmetic and the requested 0.01 pp reporting tolerance

- RSI-1 variance percentages at L12: **47.11 -> 61.41** (+14.30 pp); L16: **57.72 -> 71.07** (+13.35 pp); L20: **63.13 -> 76.16** (+13.03 pp from the already rounded rates). The stored L20 gain is **13.02 pp**, computed before rounding those rates. This 0.01 pp difference is a serialization/rounding boundary, not evidence of a false underlying calculation. Preserve more precision to close it.
- RSI-1 L8 and L10 gains are 11.54 and 14.11 pp; L14 is 13.86 pp. The old/new L12 1-token hit counts are 26/60 and 37/60. The incorrect +18.4 pp statement is F12.
- RSI-2 45/60=75%, 44/60=73.333333%, and tri-layer full-replacement 39/60=65% establish +10 pp only for that named BF16 versus tri-layer comparator. The random-vocabulary r=256 Top-1 is 99/100; unseen-target dev Top-1 is 18/19=94.736842%; r=352 random Top-1 is 100/100. Transport count 256*256+256+1 = **65,793** is correct. Recorded orthogonal-complement cosines 0.1946 versus 0.1978 indeed do not separate the positive and negative sets in the claimed direction.
- The linear-scan trajectory stores selected steps 1,2,3,5,9,10,11,16,32,64,128,255 at 18.75%, then 256/300 at 100%; it does not record every integer step 1..255. The dyadic trace reaches 100% at step 9. Qualify “stayed flat across 1..255” as “at all sampled steps.”

The following **correctly rounded display values nevertheless exceed a strict 0.01 pp difference from the underlying value**. They are flagged because the task expressly requested that tolerance; they should not be confused with the substantive misquotes in F03/F12:

```text
Figure parameter reduction: 22.8% vs 22.810066981% (difference 0.010066981 pp).
Figure core rates: 18.8% vs 18.75% (0.05 pp); 9.4% vs stored 9.38% (0.02 pp).
Figure baseline bars: 53.5% vs 53.48% (0.02 pp); 64.8% vs 64.78% (0.02 pp);
                      87.4% vs 87.36% (0.04 pp).
Figure v6 S bars: 90.2% vs 90.213333% at M=500/1000 (0.013333 pp);
                  90.2% vs 90.173333% at M=2000 (0.026667 pp).
Figure MQuAKE labels: 70.2 vs 70.186335 (0.013665 pp);
                      71.4 vs 71.428571 (0.028571 pp);
                      48.4 vs 48.4375 (0.0375 pp).
Report rounded 2-hop CIs: [62.7,76.7] vs [62.716834,76.714959];
                         [64.0,77.8] vs [64.014691,77.843675].
Report rounded 3-hop BF16 CI: [36.6,60.4] vs [36.633349,60.418608].
Report PS shorthand 93.1 vs 93.133333 (0.033333 pp).
Report RSI-1 shorthand pairs lose up to 0.04 pp (e.g. 76.2 vs 76.16).
Report RSI-2 W8 shorthand 73.3 vs 73.333333 (0.033333 pp).
Report row-reduction shorthand 31.5% vs 31.494483% is within 0.01 pp.
```

The actual plotted bars/error bars otherwise agree with the plotting source's numerical inputs. The problem is the unsupported baseline/scoping text and reduced display precision, not a discovered independent PNG/data mismatch.

## 7. Manifest and source provenance results

### 7.1 Production identity

Exact local SHA-256 values, each matching ledger start and report:

```text
neumann_net/v6/core_v6.py
ee8cf4a059ea37373654d86237582260ead197785140dc4d9b9a0c4dcfdc90dc

neumann_net/v6/qwen_dualrail_v6.py
735fd2499b3623b31e2ded47850901c4ebef19edca257a48dd42ea4a927f2c00

neumann_net/v6/run_v6_qwen4b_suite.py
59657fc88635d23c296b985f00f56cadce23eb0ab71c3342c8ee7265051ede3a
```

The production source and technical-report identities were re-read immediately before this report was written and were unchanged from initial inspection.

### 7.2 All four v6 manifests

```text
chomsky_v6_ext_L512_L1024_sealed.jsonl: 400 records
2b34534e10b57b8f3c659630460951a0b52e69ceaea5d0bef00cf04389b8984a

arith_v6_ext_256_512d_sealed.jsonl: 50 records
31f0fa66e9766a1a3191ace83bfadfcafb559099c94d6488e05f75a68bceebd5

mquake_v6_catB_2hop_full240.jsonl: 240 records
62b4701cfed5059747b04f58278cefd040e828d91c939e52c82489bf8ababa03

mquake_v6_catB_3hop_disjoint.jsonl: 202 records
035ea6daa19b2181328b7e3935c1d7447301b92af77dbecc1573277f20d8eb64
```

All four row counts and exact checkout-byte digests match `MANIFEST_SHA256.json:2-17`.

Independent target reconstruction used:

- PARITY: count of ones modulo 2.
- EVEN_PAIRS: adjacent-symbol-change count modulo 2, equivalently first/last inequality for binary strings.
- CYCLE_NAV_5: sum of 0/+1/-1 for symbols 0/1/2, modulo 5.
- MOD_ARITH_5: a separately written left-to-right **sum-of-signed-products** parser, preserving multiplication precedence, with final modulo 5; no use of the submitted target or production compiler as the oracle.
- Arithmetic: Python arbitrary-precision `int(A)+int(B)`, plus complete regeneration of every right-to-left aligned input pair and its appended `0,0=?` carry column.

**Results:** 400/400 Chomsky targets correct, 50/50 arithmetic targets correct, all arithmetic aligned prompts correct, all declared A/B digit lengths correct. Each Chomsky task/nominal length bin has 50 rows. Arithmetic has 25 rows each at 256 and 512 digits.

The 2-hop pool has 240 unique IDs but 239 unique normalized subjects: `Carrie` appears at lines 45 and 134 (IDs 170 and 641), both with new first-hop target `Te Rauparaha`. The 3-hop pool has 202 unique IDs and 202 unique subjects. Do not assume row count equals independent entity count for uncertainty analysis.

The 45 raw numeric 3-hop/CF-Train ID intersections are:

```text
1140 1158 1187 1246 1331 1342 1354 1376 1387 1407 1408 1424
1500 1503 1507 1537 1545 1696 1710 1735 1749 1767 1775 1782
1797 1798 1859 1866 1916 1973 2045 2083 2091 2104 2130 2132
2136 2144 2151 2179 2212 2235 2245 2248 2254
```

### 7.3 Other inspected artifact identities

```text
T / NEUMANN_V6_REPORT.md (23,745 bytes)
3e6eeb656355cb85d353f480667c6ee7eae291db101c061bf9d0d62ee7656b34
F / plot_v6_figures.py (13,402 bytes)
38b727f2ef432e5f65b82f5dc3041ea7de7fc034fe1806aa64003081b05a6395
figures/fig15_neumann_v6_breakthroughs.png (842,014 bytes)
15da430016675d1bb87654ac1cfe72ccf6aad154679e609646ee432e3caac655
J6 (128,386 bytes)
b8365b9993a2333d260639808f247552bbb0e705bcd0ade716660d16eb08a815
results/colab_v6_qwen4b/test_eval_ledger.json (947 bytes)
2427f6b368b84df06de63cb08c21249e4a4913401e297eb3a0aafd88673c925d
results/colab_v6_qwen4b/train.log (21,301 bytes)
6c0d57831c0909e10eafb230e18b65a8b09be33a9722a75572ecdd17b5dc51d4
P1 (99,541 bytes)
a79af126db861f9bce26c1683d40b2a4416be3ce607f6f3fdb9bf934dcfaa2a2
I1 (16,340 bytes)
7dd06394cd16698c914c5bc4e3049ade7d46036205ad92e7977cdf3bc8597f86
I2 (11,387 bytes)
d6eeac6e7987c561ee4806243876f8fd94aceca9d52e88ea7f1e45a970b88efb
J5 (123,401 local CRLF bytes)
545a36470f43b60f82f1bdbf2c531b472f49de470d851fd769a08cf5937745c5
```

These identities describe the audited local artifacts. They are not signatures authenticating their prior cloud execution.

## 8. Reproducible CPU regression boundary

The following compact reproduction calls the same production scan and core used by the submitted model. It does not contain a copied implementation of either algorithm. It is suitable for rerunning as standard input to the mandated Python executable from the repository root, with `PYTHONDONTWRITEBYTECODE=1`, caches/TEMP on D:, and `CUDA_VISIBLE_DEVICES=-1`. No model download or GPU is required.

```python
import torch
from neumann_net.v5.core_v5 import V5_CE_KV, V5_VALID_IDX
from neumann_net.v6.core_v6 import DyadicProgramSlotV6, compile_v6_associative_bank
from neumann_net.v6.qwen_dualrail_v6 import CanonHadamardScanBridgeV6

torch.set_num_threads(2)
bridge = CanonHadamardScanBridgeV6(256, 3, max_w=1)
bridge.p_addr.copy_(torch.eye(256))
bridge.use_rel_binding.fill_(False)
a = torch.ones(256)
b = a.clone()
b[:128] = -1
ew = torch.stack((a, b, -a))
slot = DyadicProgramSlotV6(n_hop_entries=4)
compile_v6_associative_bank(slot, torch.stack((a,b)), torch.stack((a,b)))

def query_surviving_tail():
    rb = torch.zeros(1,1,352)
    rb[..., V5_CE_KV] = 1
    wr = bridge.write_scan_mar(
        torch.tensor([[1]]), ew, torch.zeros(256), rb, slot,
        compute_mode='native_bf16')
    ro, _ = slot(wr, compute_mode='native_bf16')
    return float(ro[0,0,V5_VALID_IDX])

assert query_surviving_tail() == 1.0
slot.hop_active_mask[0] = False
assert query_surviving_tail() == 0.0  # observed defect; intended contract requires 1
```

The auditor also ran all 257 Hamming distances through the actual production slot, in each of the five modes. All five returned **257/257** correct VALID decisions. That supports M2 on the tested key/distance construction and does not contradict the separate scan-deletion failure.

Operation-level native-BF16 CPU tracing covered `compute_causal_hadamard_ngrams`, active `write_scan_mar`, core `forward`, `lookup_entity_coords`, symbolic bridge `forward`, readout, uncached `decode_mar_logits`, and `apply_layer_projection`. The only non-BF16 floating outputs in those traces were views/transposes of pre-existing FP32 bank buffers before the production conversion, not hidden BF16-activation arithmetic upcasts. Full Qwen-backbone precision behavior was not rerun or certified by this local component test.

## 9. Required re-submission package and closure criteria

1. **Repair F01 and demonstrate full-path deletion preservation**, not only direct-core lookup preservation. Add first/middle/last and multi-row-record tests, plus restoration checks.
2. **Remove or actually measure the v5 MQuAKE and extrapolation baselines.** Correct all F03 numbers and regenerate the figure with validated provenance.
3. **Freeze scoring and selection before evaluation.** Export complete per-case MQuAKE generations, selected IDs, rejection reasons, alias decisions, full-bank identities, and paired baseline outputs. Re-score substring/prefix defects.
4. **Make the firewall contract honest and enforceable.** Resolve cross-role entities, SVD OOS contamination, namespace collisions, and random-vocabulary scope; retrain where required by the chosen strict contract.
5. **Publish the actual precision and timing map.** Distinguish fake quantization from integer execution, native-BF16 inference from offline FP32 compilation, and a core ablation from a full-system comparison.
6. **Complete the missing retention/orthogonality/active-crosstalk checks** with the real OSLW bank mounted and appropriately configured precision lanes. Store tolerances and actual residual distributions, not universal zero assertions.
7. **Close reproducibility and provenance:** seed constructors, lock dependencies/data/model/tokenizer identities, validate manifests at runtime, reject stale resume artifacts, export keys and row mappings, and bind final results to exact artifact identities.
8. Preserve the existing v5 baseline. Produce new v6 evidence rather than editing old experimental JSONs to agree with corrected prose. No new GPU experiment is authorized or performed by this read-only audit; any re-submission execution is a separate coordinator-controlled task.

The Limitations section is partially candid: it correctly names the backbone activation precision distinction, 2-hop development overlap, relation-unconditional OSLW, aligned arithmetic, first-token CounterFact scoring, and omission of OSLW retention. It remains **insufficiently complete** because it omits or understates the concrete defects above. Numerical agreement of the headline averages alone is not enough for a top-venue Gate-2 pass.

## Final verdict

REJECT (REVISE AND RESUBMIT)

## Section 8: Round-2 Gate-2 Re-Verification Addendum

**Auditor configuration:** `codex / gpt-6-astra / effort=ultra`.

**Scope and execution boundary:** This is a CPU-only, read-only re-verification. Python checks used `D:\theta\theta_env\Scripts\python.exe` with `CUDA_VISIBLE_DEVICES=-1`, `TMP/TEMP/TMPDIR=D:\Temp`, and `PYTHONDONTWRITEBYTECODE=1`. No GPU, model download, package installation, source/data/manifest/figure/Git mutation, or website operation was performed. The only write in this round is this appended addendum. HEAD is `0a0d6f5dad9ae6850db32fcffea80443124cc680`; `v5.4-gate2-pass-baseline` remains `d9e35635e07f2c376edee2809bce599e25b93cf5`, and a read-only `git diff` against the tag showed no changes under `neumann_net/v5/` or `results/colab_v5_qwen4b/`. Cloud L4 execution artifacts remain locally recorded claims: no independent provider/executor receipt or capture chain was available to authenticate the live run.

### Finding status

| Finding | Round-2 status | Result |
|---|---|---|
| F01 | CLOSED | CPU production-chain deletion regression passes; closure record reports all 499 survivors and restoration checks at zero difference. |
| F02 | CLOSED | Closure code loads and runs the actual saved v5.4 wrapper; all 442 per-case generations are retained. |
| F03 | CLOSED | Corrected baseline, precision, task-coverage, arithmetic, and synchronized full-wrapper latency figures agree with the closure record. |
| F04 | OPEN | Full candidate banks are now compiled before generation, but the “negation-aware” scorer still accepts a concrete negated answer and the production helper remains substring-based. |
| F05 | OPEN | SVD exclusion misses nested MQuAKE single-hop answer/alias roles; the “zero all-role overlap” claim is not established. |
| F06 | CLOSED | W8A8 Q-projection routing is present and the CPU production-method outputs are no longer identical to FP32. |
| F07 | OPEN | The older final ledger has stale Qwen/runner hashes and the checkpoint-reuse identity omits data/config/seed/model bindings. |
| F08 | OPEN | Measured nonzero residuals are now present, but the report and source docstring still make an exact active-orthogonality/idempotence claim. |
| F09 | OPEN | M22 trace metrics reproduce, but SSDR and NS/tie/trigger aggregates lack per-case evidence for independent re-scoring. |
| F10 | CLOSED | Active-OSLW retention, same-subject impact, mixed-prompt, and boxed W8A8 checks are recorded with the requested scopes. |
| F11 | CLOSED | Closure timing compares actual v5.4/v6.0 wrappers in synced BF16 and boxed W8A8 lanes and separates end-to-end compile from slot install. |
| F12 | OPEN | RSI-1 L12/L16 values in the report differ from the raw JSON by at least 0.01 percentage point. |
| F13 | OPEN | The 3-hop manifest has 45 raw integer `case_id` collisions with CF-Train; namespace explains them but does not satisfy a literal zero-overlap check. |
| F14 | OPEN | The active-path `.float()` audit passes, but the source still says “100% pure tensor operations” despite `.tolist()` and retains stale exactness language. |

### Round-2 CPU and numerical witnesses

**Full-path deletion (F01).** I exercised the actual `CanonHadamardScanBridgeV6.write_scan_mar -> DyadicProgramSlotV6` path on CPU with three distinct 256-bit keys. Deleting row 0 and the middle row then querying the surviving tail row, and deleting the final row then querying the surviving earlier row, returned `VALID=1.0` for each case in `fp32`, `native_bf16`, and `w8a8` (9/9 passes). The production fix is `index_select` by active row indices (`qwen_dualrail_v6.py:146-160`). The recorded live closure suite additionally reports `max_diff=0.0` for all 499 surviving records after deleting first (`rec 0`), middle multi-row BPE (`rec 200`), and final (`rec 499`) records, with delete-revert and restore differences `0.0` in BF16 and W8A8 (`run_v6_gate2_closure.py:394-456`; `neumann_v6_gate2_closure_results.json:47-139`). The local witness establishes the repaired scan/core boundary for its fixed CPU fixture; the larger L4 result remains unauthenticated as noted above.

**MQuAKE (F02/F04).** I read and re-scored all 442 JSONL rows and recomputed Wilson 95% intervals and exact two-sided McNemar tests from paired flags. Wilson intervals below are percentages; `b/c` are v6-W8-only/v5.4-only discordant outcomes. Full-pool and conditional memberships are separated; conditional means downstream hops known and Base Qwen wrong.

| Split | Pool | Base / v5.4 | v6 BF16 | v6 W8A8 | W8 Wilson 95% CI | McNemar vs v5.4 |
|---|---:|---:|---:|---:|---:|---:|
| 2-hop | full, n=240 | 4/240, 4/240 | 125/240 (52.08%) | 123/240 (51.25%) | [44.9565, 57.5041] | b/c=120/1; p=9.1782598912e-35 |
| 2-hop | conditional, n=164 | 0/164, 0/164 | 115/164 (70.12%) | 113/164 (68.90%) | [61.4535, 75.4861] | b/c=113/0; p=1.9259299444e-34 |
| 3-hop | full, n=202 | 2/202, 2/202 | 35/202 (17.33%) | 36/202 (17.82%) | [13.1599, 23.6847] | b/c=34/0; p=1.1641532183e-10 |
| 3-hop | conditional, n=64 | 0/64, 0/64 | 31/64 (48.44%) | 32/64 (50.00%) | [38.1021, 61.8979] | b/c=32/0; p=4.6566128731e-10 |

The trace’s `base_ok`, `v54_ok`, `v6_bf16_ok`, and `v6_w8_ok` counts reproduce the closure aggregates. The closure evaluator really compiles a bank from every row before any generation (`run_v6_gate2_closure.py:903-960`), and only later defines conditional slices; that part of F04 is closed. This does not establish semantically valid scoring: `_strict_answer_match` places `no,` inside a `\b...\b` expression, so the comma prevents the trailing word boundary and `"No, it is London"` is accepted for candidate `London` (`run_v6_gate2_closure.py:106-126`). The suite’s older `_matches_any` remains an unbounded substring predicate (`run_v6_qwen4b_suite.py:158-160`). Therefore these are exact reproductions of the stored implementation’s scores, not an independent semantic proof that every hit is correct.

**Manifests and generated targets.** All four v6 JSONL manifest SHA-256 values match `MANIFEST_SHA256.json`; row counts are 400 Chomsky, 50 arithmetic, 240 2-hop MQuAKE, and 202 3-hop MQuAKE. Independent CPU regeneration matched all 400 Chomsky target labels and all 50 arithmetic targets, including the `MOD_ARITH_5` `*`-precedence cases, and the arithmetic aligned prompt lengths/columns. Subject and raw case-ID sets are disjoint between the MQuAKE 3-hop and 2-hop files. The 3-hop file has zero normalized-subject overlap with CF-Train but 45 raw integer `case_id` intersections; e.g. `mquake_v6_catB_3hop_disjoint.jsonl:2` and `cf_train.jsonl:268` both use 1140 for different subjects. This is an identifier-namespace collision, not evidence of entity leakage, but F13 remains open against the requested literal zero-overlap predicate.

The strict-SVD builder’s forbidden set includes top-level MQuAKE answer/alias fields and rewrite subject/target fields (`run_v6_gate2_closure.py:803-819`), then selects its 3,200 training strings at lines 821-828. It does not recurse into `new_single_hops` / `single_hops`. The reconstructed list therefore overlaps nested downstream answer roles (`franklin`, `leonardo`, `sun`), so the report’s all-role zero-overlap claim is too strong (`NEUMANN_V6_REPORT.md:86,112,153`). The M20 calibration itself samples synthetic Chomsky labels, synthetic arithmetic labels, CF-Train examples, and a negative pool; it is not passed CF-Dev/Test or MQuAKE rows (`run_v6_qwen4b_suite.py:327-429,1343`). However, 96% CF test target strings are present among CF-Train targets, and held-out subjects include cross-role train-target matches, which prevents a literal all-entity zero-overlap claim (`NEUMANN_V6_REPORT.md:112-114`; prior audit Section 4, F05).

**Packed keys, sizes, and minH.** I unpacked `closure/cf_key_banks_packed.json` as integers and counted all unordered pairs with XOR bit counts, independent of the floating-point compiler. M=500: 683 rows, 232,903 pairs, minH=92, zero pairs at Hamming distance <=32. M=2,000: 2,740 rows, 3,752,430 pairs, minH=52, zero pairs <=32. Both minima equal the packed file’s recorded values. This independently closes the packed-key portion of F07 and confirms the v6 `minH` values; it does not independently authenticate their source run.

**Core and system comparisons (F03/F06/F11).** The corrected v5 Probe-2 M=2,000 geometry is 3,978 rows, all-row minH=13, cross-subject minH=21, 158 all-row pairs below `2k=18`, and zero cross-subject violations (`NEUMANN_V6_REPORT.md:36,63`). Live extension records include all four Chomsky tasks: v5.4 0/160 versus v6.0 160/160 at actual lengths 512/1,024 (MOD_ARITH_5 lengths 511/1,023); random 512-digit arithmetic is 25/25 for both, while the worst-case 512-digit carry chain is v5.4 0/5 and v6.0 5/5 (`NEUMANN_V6_REPORT.md:32-33,126-127`; closure JSON `:148-265`). The production OSLW path routes both `Q^T h` and `Q Δc` through `q_linear` (`qwen_dualrail_v6.py:300-324`); a fixed CPU input yields FP32/W8A8 max absolute difference 0.02377665, with 128/128 output elements different. The operation-level table correctly calls this fake quantization rather than integer-kernel execution (`NEUMANN_V6_REPORT.md:97-100`).

The synced full-wrapper closure record reports BF16 369.17±2.90 ms to 85.34±1.10 ms (4.33x) and boxed W8A8 906.80±6.26 ms to 117.27±0.48 ms (7.73x), with 10 warmups and 30 repeats; it separately reports M=500/1,000/2,000 end-to-end compile 786.26/1,510.41/2,949.36 ms and slot installation 1.763/1.709/2.752 ms (`neumann_v6_gate2_closure_results.json:267-308`). These match the revised report and visible Figure 15 labels. The L4 origin is still an unauthenticated recorded source, not an independently captured runtime receipt.

**CounterFact and OSLW checks (F08-F10).** The M22 raw trace has 40 rows, 39 strict target-prefix matches, 3 adjacent repeats within 12 tokens, and 0 first-two-token repeats. The aggregate 34-relation SSDR is 4/340=1.1765% with Wilson interval [0.46%, 2.99%], but the JSON has only aggregate SSDR counts, not the per-case logits/trigger rows needed to independently recompute that count. The saved NS record says 825/1,000 (82.5%) for v6 W8A8 at M=2,000, 826/1,000 at M=500, 7 ties, and Base Qwen 828/1,000 W8 (834/1,000 BF16); these values are likewise aggregate-only. M22 is independently auditable from its retained generations/tokens; NS, tie, trigger, and SSDR conclusions remain unverified at the per-case evidence level (`run_v6_gate2_closure.py:670-789`; closure JSON `:400-496`).

The active-OSLW closure section records all four banks mounted, ΔWT103 +0.0458, ΔFineWeb +0.0222, ARC -0.20 percentage point, BoolQ/MMLU 0.00 points, natural-text OSLW fires 51/81,920 WT103 and 5/20,480 FineWeb, and 39/40 same-subject unrelated answers changed. Mixed Arith+Chomsky fired both channels in 34/50 with recorded zero pin/logit crosstalk; CF+Chomsky simultaneous trigger is explicitly 0/50; boxed W8A8 n=200 causality and batch-independence maxima are zero (`NEUMANN_V6_REPORT.md:164-176`; closure JSON `:747-828`). The report candidly discloses the relation-unconditional same-subject trade-off.

### Finding dispositions, citations, and required fixes

- **[BLOCKING] F01 — CLOSED.** The active-index fix and the local 9/9 CPU witness above close the reproduced defect (`qwen_dualrail_v6.py:146-160`; closure runner `:394-456`). Keep the fixed first/middle/final plus multi-row production regression in the release suite; no additional fix is required for the observed bug.
- **[BLOCKING] F02 — CLOSED.** Closure code loads the actual saved v5.4 and v6.0 seed-0 checkpoints (`run_v6_gate2_closure.py:278-281`), generates both on the same full candidate sets (`:990-1025`), and stores all 442 cases. Recomputed full-pool baseline counts are 4/240 and 2/202, not hardcoded zeros. Preserve the per-case export and checkpoint identities.
- **[BLOCKING] F03 — CLOSED.** Report v2 corrects v5 M=2,000 geometry, precision lanes, all-four-task coverage, and arithmetic scopes; closure records the revised full-wrapper latency and true v5.4 comparison (`NEUMANN_V6_REPORT.md:32-36,55-63,126-127`; closure JSON `:148-308`). Keep the existing qualifications that core and full-system lanes are distinct and that a non-authenticated record does not establish provider execution.
- **[MAJOR] F04 — OPEN.** The full edit bank is frozen before generation, but scoring is still unsafe. Replace the negation regex with tokenized/parsed negation handling that rejects at least `Londonderry`, `Parisian`, `It is not London`, and `No, it is London`; add positive punctuation/alias cases. Change production `_matches_any` or prohibit it from the reported metric. Re-score all 442 retained generations with a fixed scorer, export per-case decisions and reasons, and regenerate all affected tables/figure captions (`run_v6_gate2_closure.py:106-126,903-960`; `run_v6_qwen4b_suite.py:158-160`; `NEUMANN_V6_REPORT.md:153,155`).
- **[MAJOR] F05 — OPEN.** Recursively add `single_hops` and `new_single_hops` answers and aliases to the forbidden set before SVD selection; normalize consistently; export the frozen 3,200-row selected list and a cross-role intersection report. Refit/recompute SVD statistics if the list changes. Narrow the M20 “zero entities” language to direct data-flow isolation or purge cross-role overlaps if literal entity disjointness is intended (`run_v6_gate2_closure.py:803-828`; `NEUMANN_V6_REPORT.md:86,112-114,153`).
- **[MAJOR] F06 — CLOSED.** Both active OSLW projections now use `q_linear`, and the fixed CPU test distinguishes W8A8 from FP32 (`qwen_dualrail_v6.py:300-324`; `NEUMANN_V6_REPORT.md:97-100`). Retain the report’s explicit fake-quantization qualification; do not relabel it as an integer kernel.
- **[MAJOR] F07 — OPEN.** Recomputed current source hashes are core `ee8cf4a059ea37373654d86237582260ead197785140dc4d9b9a0c4dcfdc90dc`, Qwen `42329942e2575e2678843f219c5585a87e75ee7353f4a958c7dffdf7dff01900`, and runner `85651d073469dc085c2274c2f2a3d466408fbf9289b18b3b2b90da915c846f01`. In `test_eval_ledger.json:1-2`, core matches, but Qwen is stale at `735fd2499b3623b31e2ded47850901c4ebef19edca257a48dd42ea4a927f2c00`, runner is stale at `59657fc88635d23c296b985f00f56cadce23eb0ab71c3342c8ee7265051ede3a` in the start entry and omitted from completion. `closure_ledger.json:4` does correctly match the result bytes at SHA-256 `edaebcca100be24f1522786cb2835c307d22558ebc449dbdbf1129b952239f50`. Fix by regenerating a final ledger bound to the exact current runner/Qwen/core, manifests, model/tokenizer/config, seed, checkpoint and result identities; make resume reject any incomplete tuple (`run_v6_qwen4b_suite.py:1221-1230,1270-1279,1326-1340`).
- **[MAJOR] F08 — OPEN.** The measured finite-precision section reports nonzero active residuals, but `NEUMANN_V6_REPORT.md:78` still says the active orthogonal-complement residual and idempotence are exact zero. `qwen_dualrail_v6.py:229-230` repeats the exact-zero active claim. Keep only the exact idle-passthrough invariant; state the measured tolerances/residuals for active tokens and revise the source docstring and any generated caption (`NEUMANN_V6_REPORT.md:78-82`; closure JSON `:504-521`).
- **[MAJOR] F09 — OPEN.** M22’s generation trace closes the 39/40, 3/40, and 0/40 subchecks. Export per-prompt logits, NS decisions, ties, trigger identities, and SSDR case IDs/answers so the 4/340 and all reported NS/tie/base comparisons can be independently reproduced. Until then label them “aggregate recorded, not per-case reverified” and avoid attributing every miss to a mounted entity (`run_v6_gate2_closure.py:670-789`; closure JSON `:400-496`; `NEUMANN_V6_REPORT.md:147-148`).
- **[MAJOR] F10 — CLOSED.** Active-OSLW retention and mixed gates now have explicit recorded scopes and honest same-subject impact disclosure (`NEUMANN_V6_REPORT.md:164-176`; closure JSON `:747-828`). Keep the `39/40` caveat adjacent to any summary claim about low natural-text fire rates.
- **[MAJOR] F11 — CLOSED.** The closure benchmark uses the actual v5.4/v6.0 wrappers with CUDA synchronization and keeps end-to-end compile, installation-only, and unmount timing separate (`neumann_v6_gate2_closure_results.json:267-308`; `NEUMANN_V6_REPORT.md:55-60,138`). Keep the 255-character/258-token binding and mode labels attached to the values.
- **[MINOR] F12 — OPEN.** Correct `NEUMANN_V6_REPORT.md:84`: raw RSI-1 JSON gives L12 47.11% -> 61.41% and L16 57.72% -> 71.07% (`neumann_v6_rsi1_results.json:23-28,37-42`), while the prose says 47.06% -> 61.36% and 57.69% -> 71.13%. Replace the four percentages from the raw values; the reported L12 gain +14.30 pp and L16 +13.35 pp then align.
- **[MINOR] F13 — OPEN.** Keep the semantic namespace explanation, but change the literal acceptance assertion to the actual one: zero MQuAKE-3hop vs MQuAKE-2hop IDs/subjects, zero 3-hop subject overlap with CF-Train, and 45 raw numeric 3-hop/CF-Train ID collisions. If the round-2 gate truly requires raw zero case-ID intersections with CF-Train, regenerate namespaced IDs and manifest hashes rather than calling the current raw sets disjoint (`mquake_v6_catB_3hop_disjoint.jsonl:2`; `cf_train.jsonl:268`; `NEUMANN_V6_REPORT.md:110-112`).
- **[MINOR] F14 — OPEN.** The narrow AST/source audit found no `.float()` call in `forward`, `write_scan_mar`, `decode_mar_logits`, `lookup_entity_coords`, or `apply_layer_projection` active method definitions (`core_v6.py:152-207`; `qwen_dualrail_v6.py:130-183,185-299,300-324,460+`). This supports the requested no-hidden-upcast check for those inspected paths, not a claim of universal tensor-only execution. Correct the module docstring’s “100% pure tensor operations” (`qwen_dualrail_v6.py:4`) because `write_scan_mar` uses `.tolist()` at line 168; remove the exact active-orthogonality statement at line 229 and reconcile figure/report prose. `plot_v6_figures.py:35` now uses `_req()` for required JSON values, but that structural validation does not validate semantic annotations.

### Evidence and verdict

All local computations above are repeatable CPU observations or direct reads of retained JSONL/JSON/source bytes. They support the stated numerical and source-level checks only. The closure’s GPU execution time, provider identity, checkpoint execution, and runtime behavior remain `UNVERIFIED` without an independent execution receipt; local hashes bind local files, not the origin of the claimed cloud run. F04/F05/F07/F08/F09 and F12-F14 remain open, so Gate-2 is not cleared.

Final Round-2 verdict:
REJECT
#### Visual inspection of both figures (Round 2)

I visually inspected `D:\Orca-main\wsp_arch_arena\figures\fig15_neumann_v6_breakthroughs.png` and `D:\Orca-main\wsp_arch_arena\figures\fig0_neumann_v6_architecture.png`. Figure 15's panel C banner calls the scorer a “Strict Boundary Matcher” and states “Purged SVD (0 Overlap)”; those captions overstate the evidence under the tested contracts because F04's negation false positive remains and F05's nested-role purge is incomplete. Panel B prints `SSDR 4/340 (1.18%)`, but the retained closure JSON does not expose per-case SSDR evidence, so this value is an aggregate record, not an independently recomputed witness (F09). Figure 15's scorecard otherwise visually agrees with the cited closure values, subject to those open scorer, provenance, and per-case evidence limitations. Figure 0's “Exact 0.0 Passthrough on Idle Tokens” is explicitly idle-scoped; it does not support an exact active-token orthogonality or idempotence claim, which remains contradicted by the measured nonzero residuals and must be corrected in the report/source (F08). No image was modified.

Final Round-2 verdict:
REJECT

## Section 9: Round-3 Gate-2 Final Re-Verification Addendum

**Final verdict: REJECT.** The current R3 numerical results reproduce. The release-wide assurances do not. In particular, changing the requested seed schedule can silently turn a two-precision partial result into a supposedly complete five-precision evaluation (F07). A separate production diagnostic still scores embedded substrings (F04). Neither finding changes a recomputed R3 answer count. This verdict supersedes the earlier gate decisions for the snapshot below; it does not change those historical records.

**Audit boundary — 2026-12-30.** Dispatched settings: `codex / gpt-6.3-astra / effort=xhigh`. Repository `D:\Orca-main\wsp_arch_arena`, branch `exp/v6-math-probes`, HEAD `574afeeef3aa9e13c5e06afb30ecf6e75fe5b6a8`. The pre-append audit (including prior local edits) was 79,582 bytes, SHA-256 `0933e1177e53ef4fdce9de6b586925e2571a989ab165b3615dd67a25a3a01506`. Only this section was appended. No change to source, results, figures, checkpoints, Git state or website. Read-only Git checks resolved `v5.4-gate2-pass-baseline` to `d9e35635e07f2c376edee2809bce599e25b93cf5`; the 37 tracked files under `neumann_net/v5/` and `results/colab_v5_qwen4b/` have no Git diff, with 20 identical local byte streams and 17 differing from tag blobs solely by CRLF checkout conversion.

CPU procedure: from the repository root, `D:\DEIM-mo\H-DEIM\python.exe -B -S -X utf8 -c` (CPython 3.10.20, standard library, in-memory checks, `CUDA_VISIBLE_DEVICES=-1`, `PYTHONDONTWRITEBYTECODE=1`, `TMP/TEMP/TMPDIR=D:\Temp`, caches redirected off C:). Production functions and guard expressions were compiled from the indicated source ASTs, without invoking runner entrypoints, installing packages, downloading weights or starting GPU jobs. In this section, **R3** means `results/colab_v6_qwen4b/r3_patch/`, **closure** means its sibling `closure/`, and line numbers refer to the current `neumann_net/v6/` files. Cloud execution and the original model outputs remain **UNVERIFIED** independently of the stored records.

### 9.1 Disposition of all 14 findings

| ID | Final status | Evidence and scope |
|---|---|---|
| F01 | CLOSED — retained | Closure §2: records 0, 200 (two rows), 499 in BF16 and W8A8; 499 unchanged survivors per test and zero revert/restore differences. Round-2 CPU witness retained. |
| F02 | CLOSED — retained | R3 runner lines 263–286, 495–528 load the saved v5.4 wrapper and generate predictions. All 442 v5.4 texts re-scored here; no assumed-zero baseline used for R3. |
| F03 | CLOSED — retained | Closure §3, report §§1/3.2 and Figure 15 distinguish core probes from full-wrapper results, including the worst carry case. |
| F04 | **OPEN — production-wide only** | Requested matching vectors, alias, 442-case answer scoring and reasons pass. The separate reachable `h1_leak_rate` substring predicate does not. See §9.3. |
| F05 | CLOSED | Rebuilt all 10 forbidden sets and the exact ordered 3,200-entry export. M20 now states direct data-flow isolation, not vocabulary disjointness. |
| F06 | CLOSED — retained | `qwen_dualrail_v6.py:315–325` routes both projections through `q_linear`; report §2.4 calls this fake quantization, not an integer-kernel speed claim. |
| F07 | **OPEN — MAJOR** | All 19 ledger-bound local files match. Partial resume accepts wrong/incomplete seed payloads and a changed schedule; five v5 manifests are recorded, not checked against a lock at run time. See §9.2. |
| F08 | CLOSED | The two specified docstrings and report §2.3 distinguish ideal algebra from measured active residuals. All 12 reported values agree. |
| F09 | CLOSED | Matched 1,000 NS rows to prompts, recomputed all four logit comparisons, and reconstructed the 340 SSDR cases and both trigger sets. |
| F10 | CLOSED — retained | Closure §6 and report §3.5 retain the trade-off: 40/40 same-subject fires and 39/40 changed answers despite low background rates. |
| F11 | CLOSED — retained | Synced full-wrapper comparisons, compile/install split and unmount timing remain separately identified in the L4 records. |
| F12 | CLOSED — requested percentages | Both raw pairs and gains agree. The adjacent list of six layer IDs needs a minor editorial correction (§9.6). |
| F13 | CLOSED | Report §3.1 now explicitly distinguishes zero subject overlap from 45 cross-namespace numeric collisions. |
| F14 | CLOSED — with caption note | Sparse host indexing and the structural-only figure check are disclosed. The PNG was visually re-inspected; clarify the conditional footnote (§9.6). |

**大白话结论：** 14 项中 12 项已关闭。这轮成绩能算回来，但还有一处会把单词片段误算为命中，另一处会把没跑全的实验当成已完成，所以不能放行。`CLOSED` 表示对应检查通过，`OPEN` 表示仍有可复现的问题。

### 9.2 F07 — byte identity passes; resume does not

`r3_patch_ledger.json` SHA-256: `c0d3f37a8013f891c7275810c8ee0dc7563ba838793696d737b5fe929a693e5f`. I hashed raw bytes, without newline normalization. The ledger, the result provenance object, and the nested output references agree. Report v2.1 §5 correctly separates the historical `test_eval_ledger.json` (`735fd249…` wrapper, `59657fc8…` runner) from this R3 release record.

- **5/5 source files** matched the ledger and report lines 203–207: `core_v6.py` `ee8cf4a059ea…`, `qwen_dualrail_v6.py` `a4b4abe42713…`, `run_v6_qwen4b_suite.py` `471548f813aa…`, `run_v6_gate2_closure.py` `c7d731674f0d…`, `run_v6_gate2_r3_patch.py` `2976ef9cdbe7…`. Prefixes here are for navigation only; comparisons used all 64 hex digits.
- **9/9 manifests** also matched the independent local `MANIFEST_SHA256.json` entries and row counts. v6: Chomsky 400, arithmetic 50, MQuAKE 240/202. v5: CF train/dev/test 4,000/500/500, Chomsky 4,000, arithmetic 500. The five local v5 digests are for the CRLF bytes, not the LF Git blobs.
- **5/5 R3 outputs** matched: `neumann_v6_r3_patch_results.json` `60488c9303d6607f3d3a9ff95511afbfa80c45b7adfcc1b6beb8266aaa27f585`, `purged_svd_3200_entities.json` `c9d2761e9cbe…`, `mquake_v6_per_case_trace_r3.jsonl` `58292ff7cf09…`, `cf_ns_per_case_trace.jsonl` `4c541271e7fd…`, `cf_ssdr_34rel_per_case_trace.jsonl` `3abedde501f1…`.
- `model_id=Qwen/Qwen3-4B`, `tokenizer_vocab_size=151669`, `seed=0`, `model_config_sha256=43d83ba2da427e3834888cf68b76775f73b03c5943b81c96bdaa3aad89542ff0`. W₀ `91e6502c7b75f2011e35650e5c275b3b3be9743edae1acf8e295d64007760f57` and seed-0 checkpoint digests v5.4 `68675880fa0f1ecf179e10fef1f26330da33d89bf60f83f80dc771cebb3e5012`, v6.0 `600d8836b458f494bfe4ec3cbd2dbc27db7345ac7af9343b1e86ac2750145925` agree across R3 and the closure ledger. These are **record-to-record** comparisons, not re-hashes of Drive-only checkpoints, the loaded model or tokenizer files. Vocabulary length alone is not tokenizer byte identity.
- `job_state.json` reports `job-pilot_stage_v6_clo-11dfa6`, succeeded, return 0. `train.log` and the result report A100-SXM4-40GB, 658.7 s, W₀ unchanged. The timer starts at patch line 212, before the result timestamp at line 311; the log banner 06:59:23 to completion 07:10:22 UTC is consistent with that duration. These files are not independent provider receipts.

**Reproducible failing check.** In `run_v6_qwen4b_suite.py:1332–1341`, the shared identity contains `model_id`, `tokenizer_vocab_size`, `w0_sha256`, three source hashes, `manifest_sha256`, and `cal_steps`. It does not contain the ordered seed list, evaluation coverage, or the R3 model-config digest. I evaluated the actual expressions at lines 1332, 1347, 1356, 1369, 1401, 1431 and 1498 in memory with current source/manifest identities, 1,200 steps, and the retained sealed result shapes. No on-disk partial was created or loaded by the runner.

1. Positive control: matching identity and seed accepted. Deleting each of the eight shared keys in turn and separately setting each to null was rejected on both paths (16/16 negative controls per path). The checkpoint predicate also rejected a missing or wrong top-level `seed`.
2. Partial counterexample: with the same identity, `per_seed_results={"seed_0":{}}` passes line 1347 and triggers the skip at 1356. Substituting the retained `seed_1` payload under `seed_0` also passes, despite `cal_meta.seed=1`. Neither payload completeness nor the internal seed is checked.
3. Ordinary schedule counterexample: construct the line-1498 partial shape for `[0,1,2]`, then request `NEUMANN_V6_SEEDS=1` with all shared fields unchanged. The identity compares equal. The runner imports all three entries and skips seed 1. Its cached non-first result contains only `native_bf16,w8a8`; as the new first seed it needs five lanes and the extra evaluations at lines 1401, 1414 and 1431–1496. No malformed data is needed. This is a demonstrated guard failure, **not** evidence that R3 itself resumed stale data.
4. Report line 208 overstates fail-closed manifest validation. In the suite at 1251–1259 and patch at 232–240, only four v6 inputs are compared to expected hashes; the five v5 inputs are merely hashed. A current match does not establish rejection on future drift.

**Re-entry criteria:** bind the ordered seed/coverage plan and model configuration, validate requested keys, payload seed, lanes and mandatory first-seed sections before skipping, and check all nine inputs against pre-bound hashes before consumption. Require the counterexamples above to be rejected or freshly evaluated, keep the positive controls, and refresh the ledger for the changed source. Do not edit historical run records to match later code.

### 9.3 F04 — independent answer scoring and remaining production predicate

The R3 matcher (`run_v6_gate2_r3_patch.py:95–120`), closure matcher (`run_v6_gate2_closure.py:106–133`), suite matcher and delegating `_matches_any` (`run_v6_qwen4b_suite.py:158–189`) passed all ten requested vectors each. Rejected: `Londonderry` for London, `Parisian` for Paris, `It is not London`, `No, it is London`, `No. London`, `Neither Paris nor London`. Accepted: `London.`, `The capital is London, UK.`, `In the U.S., yes.` for `U.S.`, `Saint-Denis, France` for `Saint-Denis`. The patch self-checks, including its extra alias test, also passed.

I joined 442 unique `(split, case_id)` pairs to the two manifests and checked subject, chosen question, first-hop target, original and new answer lists including aliases. An independent character scan normalized lowercase/whitespace, tested both adjacent characters for alphanumeric/underscore membership, applied the specified negation vocabulary and phrases in the previous 36 characters, and selected the first valid candidate. All four production entry points agreed. **1,768/1,768** generated answers agreed with the stored flags and reason strings: 338 boundary matches (18 non-primary aliases), 1,430 no-boundary matches, no empty/negation rejections in the retained generations. Negation is therefore exercised by the fixtures, not demonstrated by the natural trace alone. This is a lexical rule, not a general semantic evaluator.

Patch lines 442–495 build both banks before generation; line 581 selects the conditional rows afterwards. Recorded L12 geometry: 324 rows/minH 96 and 272 rows/minH 55, zero reported violations. For 2-hop, 166 downstream-known minus Base-correct IDs 585, 755, 957 gives 163. For 3-hop, 65 minus ID 2248 gives 64. Only the downstream-known flag is exported, not the intermediate answers. Detection and repetition are also recounted flags, not independently regenerated token sequences.

| Pool | Hits: Base / v5.4 / BF16 / W8 | W8 accuracy and Wilson 95% CI | W8-only / v5.4-only; exact two-sided p | W8-only / Base-only; exact two-sided p |
|---|---|---|---|---|
| 2-hop full, 240 | 4 / 5 / 123 / 124 | 51.67% [45.37, 57.91] | 120 / 1; 9.1782598912e-35 | 121 / 1; 4.6267457648e-35 |
| 2-hop conditional, 163 | 0 / 1 / 113 / 114 | 69.94% [62.51, 76.45] | 113 / 0; 1.9259299444e-34 | 114 / 0; 9.6296497219e-35 |
| 3-hop full, 202 | 2 / 2 / 38 / 40 | 19.80% [14.89, 25.84] | 38 / 0; 7.2759576142e-12 | 38 / 0; 7.2759576142e-12 |
| 3-hop conditional, 64 | 0 / 0 / 34 / 35 | 54.69% [42.57, 66.27] | 35 / 0; 5.8207660913e-11 | 35 / 0; 5.8207660913e-11 |

**大白话结论：** `Hits` 是答对题数，`accuracy` 是正确率，越高越好；`full` 是全量，`conditional` 只看后续问题已知且原模型答错的题，不能把后者当全量成绩。`BF16`、`W8` 是不同计算精度，`Wilson 95% CI` 是正确率的估计范围，越窄越精确；`only` 表示只有一方答对，`p` 越小表示两方表现相同的假设越难解释这些差异，不代表提升幅度。

All 16 hit ratios and Wilson intervals (z = 1.95996398454, four-decimal fraction rounding), and eight paired exact McNemar tests (twice the smaller binomial tail, capped at 1) matched the result object. Displayed values agree with report lines 39–40 and 161–166. BF16 and W8 detections in table order: 239, 162, 202, 64 each. Adjacent-repeat counts: BF16 0/0/0/0, W8 0/0/1/0 (case 2132). The 2-hop pool includes development cases, as disclosed in report §4.

**Why the wider F04 claim fails:** `_matches_any` is fixed. But `run_v6_qwen4b_suite.py:1040,1046,1438` still uses `item["target_new_hop1"].lower() in txt.lower()` for `h1_leak_rate`. The production expression accepts `London` in `Londonderry`. Applied diagnostically to both R3 v6 text columns it also counts `Russia` in `Russian` (42), `Latvia` in `Latvian` (443), and `Iceland` in `Icelandic` (935). These are not incorrect R3 final-answer scores. Separately, suite line 831 uses a raw prefix test accepting `Parisian` for `Paris`, unlike the strict closure M22 metric. Use boundary-aware predicates for the production diagnostics or explicitly narrow their contracts and the global assertion. Re-test those expressions and preserve the R3 scoring regression.

### 9.4 F05 and F13 — reconstructing the selection and joins

I recursively walked the supplied manifest structures, collecting string leaves by role, not prompt text or entity IDs. Normalization: lowercase, strip, collapse whitespace. CF-Dev/Test `(subject, target_new, target_true)` contain 797/796 distinct strings. In order **top-level old/new answers and aliases; all rewrite subjects and both target strings; single_hops answers/aliases; new_single_hops answers/aliases**, the unique counts are **1,175 / 566 / 1,248 / 1,852** for 2-hop and **276 / 265 / 0 / 500** for 3-hop. Both 2-hop arrays have 480 hops each; 3-hop has 606 new hops and no `single_hops` field in any of its 202 rows. That one empty-set intersection is vacuous, not proof about omitted upstream data.

The union contained **4,736** strings. Iterating CF-Train in file order and `(subject, target_new, target_true)` order, dropping forbidden and duplicate normalized values while keeping first spellings, yielded 4,232 eligible strings. The first 3,200 match the export exactly in order, all unique. All ten intersection counts are **0**, matching both JSONs; `franklin`, `leonardo`, `sun` belong to the forbidden union and not the selection. The refitted CF-Dev variance values 39.89%, 61.07%, 70.78% (L8/12/16) agree with report line 87; hidden states were not re-fit locally.

Pairwise CF split subject intersections: 0/0/0. For MQuAKE 3-hop vs 2-hop: 0 subjects, 0 IDs (202 vs 239 distinct normalized subjects across 202 vs 240 rows). Against CF-Train: 0 subjects, **45** raw integer IDs; 1140 is `Pattern Recognition` vs `Bank Mellat`. Use `(dataset, case_id)`, as report lines 110–113 state. Calibration at suite lines 359–456 and 1383 uses training, synthetic and negative-pool inputs, not held-out rows. Report line 115 correctly narrows M20. Its **480/500 = 96.00%** is row-weighted test `target_new` against train **`target_new`** (197/217 distinct strings); including train `target_true` as well gives 494/500. Train targets also include dev subjects Kuwait and Alberta and test subject Florida.

### 9.5 F09 — independently reconstructed NS and SSDR

All 1,000 NS indices matched the first two neighborhood prompts per sealed CF record, both targets and the expected 500 case IDs (976 distinct prompt strings). From 4,000 finite logit pairs I independently computed strict `true > new`, equality and loss. Every stored decision and tie flag agreed. Counts below are **wins / ties / losses; recorded Slot-3 triggers**:

- Base BF16: **833 / 9 / 158** (83.30%); Base W8: **830 / 5 / 165** (83.00%). Neither base has a mounted slot; the two summary zeros are defaults, not measured base flags.
- M=500 W8: **828 / 5 / 167** (82.80%); triggers at zero-based indices 543, 883. Both became losses relative to Base W8.
- M=2,000 W8: **827 / 5 / 168** (82.70%); triggers at 45, 105, 167, 188, 313, 441, 500, 543, 880, 883, 894. Only 167, 543, 883 flipped from strict wins to losses. No non-trigger flips at either scale. Trigger record/prompt/predicted-relation tuples match the L4 examples. The earlier W8 counts 828/826/825 with seven ties are separate; an exact hardware cause for differences cannot be inferred from aggregate L4 logits alone.

For SSDR, I rebuilt the first eligible CF-Train template per relation, sorted the 34 relation IDs and replayed `random.Random(20261229)` sampling 10 different-edited-relation CF-Test records per query relation. All 340 ordered prompts and metadata match, including 340 distinct `(queried_rel, case_id)` pairs across 260 case IDs. Both banks fired at the same `(idx, case_id)` pairs: `(64,6392)`, `(205,5553)`, `(264,14776)`, `(326,5551)`. In each case the predicted relation equals the edited, not queried, relation. Both totals are **4/340 = 1.1764706%**, Wilson 95% **[0.4584315%, 2.9854402%]**, displayed **1.18% [0.46%, 2.99%]**. The full NS/SSDR summaries equal R3 Part 2 and report lines 142–151. SSDR is a trigger rate, not answer accuracy; its JSONL exposes flags, not underlying bus activations. Recounting closure M22 separately gives 39/40 strict target prefixes, 3/40 adjacent repeats, 0/40 first-pair repeats and mean bigram/trigram entropy 3.432/3.322 bits.

### 9.6 F08, F12 and F14 — precision, raw values and image inspection

**F08.** `qwen_dualrail_v6.py:24–27,227–232` and report lines 76–83 reserve exact orthogonal projection for real arithmetic. The idle branch returns the original tensor or selects the original elements. Patch lines 399–426 measure active residuals on 32 examples at layers 8/12/16. In order `(max absolute orthogonal, mean relative orthogonal, max absolute idempotence, mean relative idempotence)`, the JSON and report agree: `fp32` (BF16 return) `(0.049690, 0.002104, 0.015625, 0.000567)`, `native_bf16` `(0.054555, 0.002572, 0.125000, 0.003353)`, `w8a8` `(0.065259, 0.006624, 0.318359, 0.027591)`. These are sample measurements, not universal bounds. The four recorded L4 prefix-causality differences are zero; none measures active orthogonality. The stale suite comment at line 1053 mentions an orthogonal check, but the following code only compares prefixes.

**F12.** `results/v6_probes/rsi1/neumann_v6_rsi1_results.json`, `part1_oos_subspace_audit`, rank 256: **L12: 47.11% → 61.41% (+14.30 pp); L16: 57.72% → 71.07% (+13.35 pp)**. Report line 85 has both pairs right. Its list of six layers should read **L8, L10, L12, L14, L16, L20**, not L4, L8, L12, L16, L20, L24. The listed gain range +11.54 to +14.30 pp is correct.

**F14.** The wrapper at line 4 acknowledges `act_coords.tolist()` at line 169. AST inspection of the seven relevant `forward`, `write_scan_mar`, `decode_mar_logits`, `lookup_entity_coords` and `apply_layer_projection` definitions across core/wrapper found no `.float()` calls there. This is not a universal runtime proof. Report §4 item 5 correctly describes `plot_v6_figures.py:36–42`: the actual `_req()` raised `KeyError` on a missing path and returned a present negative test value unchanged.

I visually inspected the existing **4,320 × 2,880** `figures/fig15_neumann_v6_breakthroughs.png` (SHA-256 `554218fe3be94d8862274f72c9f87c3e1776abda43a16065e31b0e5ead7ddafe`), not a newly rendered substitute. Report v2.1 SHA-256 `68fd9dd7187bf88b0b51a77a3a269c1693a974e24ee405a89bece29bc85e1203`. Neither is one of the five ledger-bound R3 outputs.

- **A:** core W8 v5.4 100/18.75/25/9.38% vs v6.0 100% throughout. L4 annotations match 0 vs 160/160, worst carry 0 vs 5/5 and synced 255-character/258-token BF16 369.17 → 85.34 ms (4.33×), W8 906.80 → 117.27 ms (7.73×).
- **B:** 53.48/64.78/87.36/90.21/90.21/90.17% match the baseline and sealed score means. Packed-key XOR/popcount over 232,903 and 3,752,430 unordered pairs yielded minima 92 and 52, zero distances ≤32. The M=2,000 annotation correctly shows 4/340 (1.18%). The figure does not display NS logits, tie counts or per-lane NS rates; those were checked against the report and JSON only.
- **C:** all 12 v5.4/BF16/W8 labels are consistent with §9.3: 2.08/51.25/51.67, 0.61/69.33/69.94, 0.99/18.81/19.80, 0.00/53.12/54.69%. The error-bar inputs use the checked Wilson intervals. Full paired p labels 9.2e-35 and 7.3e-12 agree. Expand `*hops known` to **downstream hops known AND Base wrong**; the plotted denominators 163/64 are correct, whereas known alone gives 166/65. The 0.0/0.0 causality caption draws on earlier L4 closure, not the new A100 trace.
- **D:** 22.81% parameter reduction, 0 upcasts (21/51 executed), SSDR 1.18%, full W8 51.67/19.80%, conditional 69.9/54.7%, deletion zero, retention +0.0458 / −0.2 pp and unmount 1.88 ms agree at display precision. No exact-zero active projection claim is needed to interpret these values.

**Final Round-3 Gate-2 verdict: REJECT.** Preserve the valid R3 measurements. Re-open the gate after the F07 negative controls fail safely and the F04 production-wide predicate discrepancy is resolved; the text and caption corrections above do not require new model inference.

## Section 10: Round-4 Gate-2 Final Sign-Off Addendum

**Final verdict: REJECT — 13 of 14 findings closed; F07 remains open.** F04, both §9.6 corrections, the 30 release digests and every named §9.2 regression check pass. Two additional CPU checks still permit incomplete verification: the runners consume a manifest omitted from a lock, and repeating the first seed can reduce its required coverage from five lanes to two. The first defect alone prevents an unconditional nine-input fail-closed sign-off. Neither counterexample describes the shipped lock contents or shows that a historical measurement was wrong. Preserve the R3 results.

**Scope, 2026-12-30.** Dispatched settings: `codex / gpt-6.3-astra / effort=xhigh`. Branch `exp/v6-math-probes`, HEAD `8e743e1d402789813cf53e6276fec1b89698a0a2`, parent `574afeeef3aa9e13c5e06afb30ecf6e75fe5b6a8`. Prior audit: 101,567 bytes, SHA-256 `a32c472e44c56a1766457b602c8e720f344cc003191120fd94c5a46bfd5c3e6f`. This section is append-only. The baseline tag `v5.4-gate2-pass-baseline` resolves to `d9e35635e07f2c376edee2809bce599e25b93cf5`. Across `neumann_net/v5/` and `results/colab_v5_qwen4b/`, all 37 tracked files match the tag (20 exact, 17 CRLF-only checkout differences); pre-existing untracked trials are outside that claim.

**Method.** From the repository root, `D:\DEIM-mo\H-DEIM\python.exe -B -S -X utf8 -` (CPython 3.10.20), runtime bootstrap first, `CUDA_VISIBLE_DEVICES=-1`, `PYTHONDONTWRITEBYTECODE=1`, `TMP/TEMP/TMPDIR=D:\Temp` and caches off C:. Standard-library checks compiled selected production AST nodes, including the actual metric expressions, manifest loads, seed parser, identity builder, partial construction, reuse loop, skip and checkpoint predicates. All fault injections were in memory. No runner entrypoint, downloads, installations, checkpoint deserialization, GPU work, Git mutation or website update. Local consistency does not authenticate cloud execution; the original GPU runs and remote checkpoint bytes remain independently **UNVERIFIED**.

### 10.1 Final disposition

Retained findings rely on §§8–9 and the unchanged evidence identified below, not new inference.

| ID | Status | Basis |
|---|---|---|
| F01 | CLOSED | Retained deletion/reversion checks: 499 survivors, zero recorded differences. |
| F02 | CLOSED | Actual v5.4 generations retained; all 442 re-scored. |
| F03 | CLOSED | Core and full-wrapper comparisons remain distinct, including worst carry. |
| F04 | CLOSED | Both production diagnostics fixed; §10.2. |
| F05 | CLOSED | Same 3,200-entity export and nine inputs as §9; ten zero intersections with §9.4's empty-set caveat. |
| F06 | CLOSED | Unchanged projection code and fake-quantization scope. |
| F07 | **OPEN — MAJOR** | Shipped bytes and named regressions pass; incomplete lock coverage and duplicate-seed plan fail §10.3. |
| F08 | CLOSED | Active residuals remain nonzero; stale orthogonality comment removed. |
| F09 | CLOSED | Unchanged 1,000 NS and 340 SSDR traces; §9.5 counts retained, including 4/340 at both scales. |
| F10 | CLOSED | Same-subject trade-off still disclosed: 40/40 fires, 39/40 answers changed. |
| F11 | CLOSED | Synchronized full-wrapper timings remain distinct from installation and unmount. |
| F12 | CLOSED | Six layer IDs and gains now agree with raw RSI-1. |
| F13 | CLOSED | Separate namespaces and 45 raw integer collisions still disclosed. |
| F14 | CLOSED | Structural-check limitation retained; actual Panel C caption corrected. |

**大白话结论：** `CLOSED` 表示对应检查通过，`OPEN` 表示仍有可复现的问题。现有数字能对上，但清单漏项时程序仍会读入没核对的数据，重复指定第一个实验编号时也可能把没跑全的结果当成已完成。

### 10.2 F04 — production checks and retained answers

In `run_v6_qwen4b_suite.py` (line numbers for this HEAD), lines 1186–1188 use `_strict_answer_match` for new, original and first-hop answers; line 979 uses `_strict_prefix_match` for M22. Line 1201 now describes prefix causality only.

- The first-hop expression passed 12/12 fixtures. It rejected `Londonderry`, `Russian`, `Latvian`, `Icelandic` for London/Russia/Latvia/Iceland and four negated London mentions including `No, it is London`. It accepted `London.`, `The capital is London, UK.`, `In the U.S., yes.` and `Saint-Denis, France` for their corresponding targets. On the two R3 v6 text columns, old → new first-hop counts were BF16 21 → 18 and W8 24 → 21. Only cases 42, 443 and 935 changed in each column. These are diagnostic recounts, not revised final-answer scores.
- M22 passed 6/6 fixtures: `Parisian`, `Paris2`, `Not Paris` rejected; `Paris, France`, `Paris`, ` PARIS! ` accepted. All 40 L4 trace flags agreed (39 hits). The boundary is non-alphanumeric, as in closure; `Paris_city` counts as a prefix, unlike the answer matcher's underscore rule. This is a lexical convention, not semantic equivalence.
- For 442 unique `(split, case_id)` pairs, all 1,768 decisions **and reasons** matched R3 (338 hits, 1,430 no-boundary matches). Base/v5.4/BF16/W8 hits: 2-hop full 4/5/123/124, conditional 0/1/113/114; 3-hop full 2/2/38/40, conditional 0/0/34/35. Negation coverage comes from fixtures.

### 10.3 F07 — passing controls and remaining failures

**Intact locks: PASS.** Suite line 1399, closure line 258 and R3 patch line 234 call the shared verifier before their first data loads (1401, 260, 236). The two shipped lock key sets equal the suite's nine input names. Both LF and CRLF fixtures passed. All five v5 canonical-LF hashes and row counts (4,000/500/500 CF train/dev/test, 4,000 Chomsky, 500 arithmetic) and four v6 hashes (400/50/240/202 rows independently counted) agreed. The v6 guard accepts raw or LF-normalized hashes, not a separate row-count check. Changing one non-newline byte in each file separately raised `ValueError` **9/9**, as did changing just the expected v5 count **5/5**. The disk files were never changed.

**Normal schedules: PASS.** Lines 241–337 and 1472–1545 bind nine checkpoint identity fields: model ID, vocabulary size, model-config digest, W₀, core/wrapper/runner digests, manifest map and calibration steps. Checkpoints separately require the requested top-level and `cal_meta.seed` values and nonempty motherboard state. The partial identity adds `ordered_seeds`, `expected_precision_plan` and `first_seed_required_sections`. Schedule coverage belongs to the partial, not the calibration checkpoint.

I used the R3 model metadata, current source and manifest hashes, 1,200 steps, and the sealed JSON's actual `per_seed_results` as **shape fixtures** under newly constructed identities, not as evidence that an old cache is compatible. Matching `[0,1,2]` (5/2/2 lanes), a valid subset, a five-lane singleton fixture and a nonempty checkpoint-state fixture passed. The checkpoint test covers the guard, not tensor compatibility. Empty `seed_0`, a `seed_1` payload under `seed_0`, and reusing `[0,1,2]` for `NEUMANN_V6_SEEDS=1` each yielded **no skips**. Reordering to `[1,0,2]` and relabeling a two-lane result with the singleton identity also failed safely. A bad seed did not suppress valid siblings.

The separate mutation matrix rejected **226/226** cases: 50 checkpoint and 176 partial. Deletion/null for each required identity key accounted for 18/18 and 24/24 respectively; each nested manifest key added 18/18 per path. Remaining tests covered absent/null identity containers, changed config, missing/null payload keys, wrong seeds, empty state, missing/null/empty lanes and task groups, and each of the four mandatory first-seed sections. These guards check structure, not the truth of every nested metric.

**Failure A — missing lock entry, all three runners.** Lines 211–230 iterate whatever keys the lock supplies. Removing each entry separately from the in-memory lock returned **eight** hashes without error in 9/9 trials. The subsequent fixed `load_jsonl` calls are independent of that map. Reproduction:

1. Override only the in-memory `V5_MANIFEST_SHA256.json` read to omit `cf_test_500_sealed.jsonl`. Keep the actual data path. The verifier returns eight entries. With the same incomplete lock, change the first `Manchester` to `Nanchester` in the in-memory sealed test bytes (case 444, one byte, still 500 rows). All three production load blocks read the changed target. Restoring the shipped lock rejects that same change.
2. Compare the suite identities before and after that one-byte change **while the same entry is absent on both sides**. Both identities compare equal; the production reuse loop skips `[0,1,2]` using the earlier shape fixture. A complete-nine to incomplete-eight transition, in contrast, invalidates the cache. An external check of the release ledger would catch the edited lock, but these runners do not enforce it before loading. This is a missing-coverage defect, not a digest collision or evidence of actual file corruption.

**Failure B — repeated first seed, intact locks.** With `NEUMANN_V6_SEEDS=0,1,0`, lines 1377–1378 accept duplicates and lines 267–270 overwrite the five-lane `seed_0` plan with the later two-lane entry. Line 1545 still requires five lanes at index zero. Build the matching partial via line 1642 using the real seed-0 shape with all four mandatory sections but remove `fp32` alone, or retain only `native_bf16,w8a8`. Both fixtures pass the reuse loop and skip both occurrences of 0; neither skips under `[0,1,2]`. The duplicate schedule and reduced payloads are test inputs, not observed historical runs.

**Minimum re-entry checks:** require the exact independent five-name and four-name sets before loading; reject any missing or substituted name. Reject duplicate seed IDs before building the plan, or key both the plan and the cache by occurrence. Re-run both negative controls alongside the passing controls, correct the provenance summary below and refresh only the post-R3 release ledger for changed files. No new GPU measurements are needed for these checks.

### 10.4 Release bytes and §9.6 editorial checks

`results/colab_v6_qwen4b/r3_patch/release_manifest_ledger.json` SHA-256 `a502306d42fb47dd3ae27e28a815cee4df1d158cc036b11dd745c228057283f1`: **30/30** distinct local paths matched all 64 hex digits on raw disk bytes (7 implementation/plotting sources, 2 lockfiles, 9 inputs, report plus 3 figure files, 3 historical ledgers, 5 R3 outputs). This is the named release set, not every repository file; the docstring-only `v6/__init__.py` is not listed. Compared with HEAD blobs, 23 were byte-identical and 7 differed only by CRLF checkout conversion. All three historical ledgers and five R3 outputs were byte-identical to both parent and HEAD blobs. Historical `r3_patch_ledger.json` remains `c0d3f37a8013f891c7275810c8ee0dc7563ba838793696d737b5fe929a693e5f`; all five of its source hashes match the parent, but only core and wrapper still match HEAD.

- Report §5 correctly distinguishes historical R3 (four v6 locks plus five v5 runtime digests) from the post-R3 release. **Editorial note:** line 10 still calls the historical record the “Authoritative Current Release Ledger” for all five current sources. Point that summary to the release ledger and identify R3 as the measurement record. The three runner hashes differ by design.
- Report line 85 now matches RSI-1 `part1_oos_subspace_audit`: `L8, L10, L12, L14, L16, L20`, rank-256 gains +11.54/+14.11/+14.30/+13.86/+13.35/+13.02 pp, respectively.
- I visually inspected the existing 4,320 × 2,880 Figure 15 PNG (`badce28e74a782a668c2e7d06f90c2d56f1ccf0728fa992ae62330963b180423`). Panel C visibly reads `L4 Causality (BF16/W8): 0.0/0.0 | *Cond.: hops known & Base wrong`. The L4 JSON has zero for both precisions on both splits. Filtering 166/65 downstream-known cases by Base wrong gives 163/64, matching the figure. The twelve plotted accuracy labels agree with §10.2. Both §9.6 edits pass.

**Final Round-4 Gate-2 verdict: REJECT (F07 only).** The required fixes are confined to input coverage, schedule validation and the release documentation; the existing numerical measurements stand.

## Section 11: Round-5 Gate-2 Final Closure Addendum

**Final verdict: PASS WITH MINOR NOTES — 14/14 CLOSED.** F07 meets the §10.3 re-entry criteria. A missing lock entry no longer permits an unchecked input or an eight-hash resume. A repeated first seed no longer permits a two- or four-lane result to replace a required five-lane evaluation. The report now distinguishes measurements from release provenance. This decision supersedes §10 for the snapshot below; it does not change any historical measurement.

**Audit boundary, 2026-12-30.** Dispatched settings: `codex / gpt-6.3-astra / effort=xhigh`. Branch `exp/v6-math-probes`, HEAD `1018cd88c9d775f08c4dfac008deb2f9b6e606ba`, parent `8e743e1d402789813cf53e6276fec1b89698a0a2`. The pre-append audit was 113,717 bytes, SHA-256 `de02268259a12ec02b4c5f48d3210ebe9d6a2d0f685c6932c3c4dcba5386bd8c`. Only this section was appended. `v5.4-gate2-pass-baseline` still resolves to `d9e35635e07f2c376edee2809bce599e25b93cf5`. Across the two v5 roots in §10, 37 tracked files match the tag: 20 byte-identical and 17 differing only by CRLF checkout conversion. Pre-existing untracked trials are excluded.

**Method.** From the repository root, `D:\DEIM-mo\H-DEIM\python.exe -B -S -X utf8 -` (CPython 3.10.20), runtime bootstrap first, `CUDA_VISIBLE_DEVICES=-1`, `PYTHONDONTWRITEBYTECODE=1`, `TMP/TEMP/TMPDIR=D:\Temp` and caches off C:. Standard-library tests compiled the actual production function definitions, constants and selected runner statements from their ASTs. File reads and candidate payloads were varied in memory only. Controls used R3 model metadata, current source and manifest hashes, 1,200 calibration steps, sealed `per_seed_results` as shape fixtures and a nonempty checkpoint-state fixture. No full runner, model inference, checkpoint deserialization, installation, download, Git mutation or website update. These tests establish local guard behavior and file consistency, not independent authentication of cloud runs or Drive weights.

### 11.1 F07-A — exact manifest coverage: CLOSED

The sets in `run_v6_qwen4b_suite.py:203–221` match the nine fixed suite load paths independently extracted from lines 1497–1505. The shared verifier (232–289) checks each lock's exact key set, digest format, content and strict integer nonblank-row count, then the nine prefixed result keys. The suite, closure and R3 patch call it at lines 1495, 258 and 234 respectively. Intact controls hashed nine inputs and then parsed 9, 8 and 5 files respectively. LF and CRLF controls both passed, with raw-byte hashes returned.

- **Missing, substituted and extra keys:** applied each fault at every one of the nine names in each runner's guard-plus-load block. Each runner rejected 9/9 omissions, 9/9 substitutions and 9/9 additions: **81/81** `ValueError` results with the appropriate `FAIL-CLOSED V5` or `V6 LOCKFILE KEY SET MISMATCH`, no returned map and zero `load_jsonl` calls.
- **Original §10.3 case:** omit `cf_test_500_sealed.jsonl`, change case 444 from `Manchester` to `Nanchester` in the input view, retain 500 rows. All three stopped at the v5 key-set check without reading the altered file. With the entry restored, all three rejected the one-byte content change. Separately, 9/9 individual byte changes, 54/54 missing, malformed or wrong digest fields and 54/54 missing, mistyped or wrong row counts were rejected.
- **Independent identity guards:** nine omissions, nine name substitutions, nine non-hex values, nine shortened digests and one extra key produced 37 bad maps. For each, the builder raised `ValueError`, partial validation returned `None` and checkpoint validation returned `False` (**111/111**). Expected and stored maps were deliberately equally defective, so dictionary inequality could not explain these rejections.

**Ordering note.** Key-set rejection precedes hashing of the affected family and all JSONL parsing, not necessarily every raw read: a bad v6 key set caused zero manifest reads; a bad v5 set was detected after four valid v6 hashing reads. Check both name sets up front if zero reads across both families is required. No incomplete map reached a consumer.

### 11.2 F07-B — unique schedule and lane coverage: CLOSED

The production parser at lines 1473–1475 rejected `0,1,0` with `ValueError` before plan construction. Ten invalid strings and nine invalid builder inputs were rejected, including empty schedules, duplicate integer IDs, booleans and non-integers. The validator (361–412) rejected 12 invalid expected schedules or membership cases, six bad seed/position calls and six incorrect lane plans, including reordered lanes. The first seed requires `fp32, native_bf16, w8_pc, w8_pt, w8a8` and all four extra sections; later seeds require `native_bf16, w8a8`.

- **Paired regression:** compiled the §10 parent builder and validator and held the identity inputs fixed. For `[0,1,0]`, the parent accepted both the seed-0 payload without `fp32` and the payload with only BF16/W8A8, all extra sections intact. The current validator rejected both even when given the same defective identity on both sides. The production reuse loop and skip test (1586–1591, 1600) yielded no skips for either reduced first-seed fixture under the duplicate, normal or singleton plan.
- **Controls:** `[0,1,2]` reused valid 5/2/2-lane entries. A valid subset and matching checkpoint passed. `[1]` accepted a correctly labeled five-lane singleton shape, not the original two-lane seed 1. Empty, swapped, reordered and schedule-changed partials did not trigger the wrong skips. The §10 mutation matrix again rejected **226/226** cases (50 checkpoint, 176 partial).

**Type note.** The expected schedule and requested seed are strictly typed; the cached side uses Python equality (382, 392, 425–430). With a valid expected `[0,1,2]`, JSON-round-tripped cached `[false,1,2]`, `[0,true,2]` or `[0,1,2.0]` compared equal. Cached seed metadata `false` or `0.0` likewise compared equal to 0. This is a schema limitation: the tested aliases did not change numeric seed identity or relax coverage. All **33/33** follow-ups removing a lane or required section, retaining just two lanes, or changing the internal seed to 1 rejected reuse; five numerically different schedules also failed. For strict JSON type fidelity, apply `_is_strict_int` to stored IDs before equality checks. The parser also ignores blank comma fields (`0,,1` becomes `[0,1]`); an entirely empty schedule is rejected.

### 11.3 Release provenance and final register

`results/colab_v6_qwen4b/r3_patch/release_manifest_ledger.json` SHA-256 **`bf4402d406032de9c56095499bd2c2cb80e77456cb864c32e291ad19139681f1`** matches the supplied identity. **30/30** unique paths matched all 64 hex digits on raw disk bytes: 7 implementation/plotting sources, 2 lockfiles, 9 manifests, report plus 3 figure files, 3 historical ledgers and 5 R3 outputs. Compared with HEAD blobs, 23 were exact and 7 differed only by CRLF. All eight historical ledger/output files were byte-identical to both parent and HEAD. Only two of the 30 digest entries changed from §10:

- `run_v6_qwen4b_suite.py` — `ddb6ea757a1b5caa05c7f0d96ed60c02a39378b0dfa1b7d3ace4a51d8f6e30ac`.
- `NEUMANN_V6_REPORT.md` — `eba54868bfbd7d0ca17a322fda4675b90092962b8fb59ca1970923cb49e44d37`.

Report line 10 identifies `r3_patch_ledger.json` as historical and directs readers to the current release ledger. Section 5 correctly separates R3's four checked v6 and five recorded v5 inputs from the new 4+5 locks, unique schedule and 30-path release. The §10.4 editorial discrepancy is closed.

**Final register:** F01, F02, F03, F04, F05, F06 — CLOSED (retained); **F07 — CLOSED (retested above)**; F08, F09, F10, F11, F12, F13, F14 — CLOSED (retained). The parent diff and release checks support retaining §10.1; the other 13 findings were not rerun as new experiments. **Gate-2: PASS WITH MINOR NOTES.**
