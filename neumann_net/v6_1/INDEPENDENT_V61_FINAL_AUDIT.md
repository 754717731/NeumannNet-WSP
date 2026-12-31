# NeumannNet v6.1 — Independent Final Gate-2 Forensic Audit

**Provisional disposition — REJECT (REVISE AND RESUBMIT).** The release byte checks pass. The final 2-hop and unrelated-control results reuse data seen during gate selection, the Thinking weight-equality field is assigned without measuring the weights, and the published figures combine results with materially different evidentiary scopes. The detailed sign-off follows the recounts and closing input-integrity check.

**Auditor:** independent dispatched Gate-2 worker, `model=gpt-6.3-astra effort=xhigh`. **Audit date:** 2026-12-31 (Asia/Shanghai). **Scope:** `D:\Orca-main\wsp_arch_arena`, local CPU-only. Python 3.10.20 (`D:\DEIM-mo\H-DEIM\python.exe -B`) ran in-memory audit code with `TMP` and `TEMP` redirected to `D:\Temp`, bytecode disabled, and no GPU exposed. Calculations use local bytes and manifest records. Remote run status, GPU timing, and model integrity live at their respective original execution boundaries and are assessed here only through retained artifacts. The report is the sole authorized file write. `R#` refers to Markdown lines in `neumann_net/v6_1/NEUMANN_V61_FINAL_REPORT.md`. `P###` and `T#R#` refer to the one-based paragraph and table-row positions in `paper/NeumannNet_WSP_Manuscript.docx` as indexed by python-docx, including empty/image paragraphs and table headers. `L#` refers to source text lines.

## 1. Release integrity, history and provenance

- Recomputed raw SHA-256 and byte size on 94/94 release entries. Independently resolved and checked all 45 embedded trace path and hash pairs against their owning result directories (32 editing + 6 reasoning + 5 Llama main + 2 Llama L0). Recomputed 9/9 locked manifest sizes in rows and both applicable newline conventions. Identical bytes within a local handoff support internal consistency. This audit did not observe a signed, independently retained remote release identity or GPU receipt.
- Read historical tag refs and commit, tree and blob objects directly. Verified `v5.4-gate2-pass-baseline` points to `d9e35635e07f2c376edee2809bce599e25b93cf5` and `v6.0-gate2-pass` points to `8d16f1fe8fd4d626114616ac75102dc09f91fb20`. Across the respective 223 and 273 historical paths, observed 62 and 110 newline-only differences, zero substantive content changes and zero missing files. The local `exp/v6.1-final-closure` ref points to the v6.0 commit, so the audited v6.1 evidence is a worktree snapshot. The release ledger's 11 entries outside the v6.1 code/results, Figure 16 and paper namespaces are nine historical manifests and two historical shared source dependencies.
- **MAJOR M01 — Release closure is incomplete.** `neumann_net/v6_1/generate_v61_report_and_ledger.py:L68–129` enumerates the release inputs. Its 94-entry manifest includes the final Markdown report and omits the delivered manuscript and imported historical evidence used by the final claims. `paper/metrics_loader.py:L41–62` pulls historical Pillar A and Qwen source JSONs. `paper/NeumannNet_WSP_Manuscript.docx:P004,P005,P016,P125–126` predeclares an independent v6.1 pass and a public 15-check CPU verifier. `scripts/verify_repro.py` is missing from this local checkout at the printed relative path. There is no local basis for the advertised ~10-second end-to-end verification or a public release at the stated identity. Minimal fix: enumerate and seal the final Markdown, DOCX, figures, reference data and transitive analysis inputs against a named release revision. Include the actual CPU verifier, define its scope and measure its runtime in a clean CPU environment. Remove the premature sign-off and account-identifying links from the double-blind version where applicable.

### Recorded model fingerprints and observed checks

Qwen raw recorded `W_0` is `91e6502c7b75f2011e35650e5c275b3b3be9743edae1acf8e295d64007760f57`. Llama raw recorded `W_0` is `ff5b9f760ca635fb291968554ffdfa3e1726091c283f5ecdb49f47d0ea74bd93`.

| Phase | Available evidence | Disposition |
|---|---|---|
| Exp-1 original | `exp1_rg_oslw_results.json` repeats identical before/after Qwen digest. `exp1_rg_oslw_probe_and_eval.py:L229,L1072–1073` measures then asserts. | Matching saved pair. |
| Exp-1 v2 | `exp1_rg_oslw_v2_results.json` saves one digest and true. `exp1_rg_oslw_v2_rsi.py:L798–799` rehashes and asserts. | Source supports a real before/after check, with one retained digest. |
| Exp-2A | Final result retains identical Qwen pair. `exp2a_editing_sota_qwen4b.py:L2478–2482` measures then asserts. Saved script hash matches. | Matching saved pair. W0 is intentionally modified during parametric baseline evaluation and restored afterwards. |
| Exp-2B PAL | PAL W0-before is inherited into the combined result. Released PAL script differs from the recorded execution script. | Run-source identity and independent after-evidence incomplete. |
| Exp-2B Thinking | `exp2b_thinking_vllm_fast.py:L120–128,L143–156,L219–220` loads the PAL partial, creates a new engine and copies PAL's before hash to after. | Failed provenance predicate. |
| Exp-3 main | Before/after Llama pair in model provenance and `exp3_llama31_8b_ledger.json`. `exp3_llama31_8b_validation.py:L2908,L3078–3081` measures then asserts. Exact byte SHA matches for the runner, `core_v6.py` and `qwen_dualrail_v6.py`. | Matching saved pair. |
| Exp-3 L0 patch | One digest and true. `exp3_llama8b_rg_oslw_l0_patch.py:L138,L502–503,L517–518` measures before/after, asserts and exports a single digest. Saved script hash matches. | Source supports a real before/after check, with one retained digest. |

- **BLOCKING B01 — Test-set reuse in the headline MQuAKE results.** `exp1_rg_oslw_v2_rsi.py:L346–425,L623–667,L679–701`, `exp3_llama8b_rg_oslw_l0_patch.py:L184–259,L264–310,L386–416`, `exp3_llama31_8b_validation.py:L2330–2337` and `exp1_rg_oslw_probe_and_eval.py:L514` use `mq_2h[:60]` for development. Qwen selects layer, aggregation and threshold on these questions and constructed negatives. Llama L0 uses resulting target-answer successes to choose fallback (20/60 pre-only, 24/60 fallback, with zero fires on the tracked Rich and different-relation dev20). The final 240 includes all 60 of those cases and 50 appear in either headline conditional pool. The 40 Short and 40 Rich controls reuse all 40 exact development prompts on each backbone. The different-relation suite uses 80 prompts from the same 40 subjects, including the development construction for the first alternative relation. The sealed MQ2/MQ3 sources have zero case-ID and normalized subject overlap with each other. This preserves the 3-hop split distinction. `R11–13,25–30,39–40,70,80–83,94`, Word `P007,P013–016,P050–055,P063,P073,P077,P083,P086`, and Figure 16B/D must mark the 2-hop and specificity results as development-contaminated. Minimal fix: use an entity-disjoint calibration pool, lock the configuration, then rerun the frozen comparison on untouched questions and new negative templates. Use the fixed common mask and report raw paired results. Recounts on the remaining 180 are sensitivity checks using existing outputs.
- **BLOCKING B02 — A copied weight digest is reported as a fresh observation.** `exp2b_thinking_vllm_fast.py:L219–220` copies `w0_sha256_before` to `w0_sha256_after` and sets the flag true. `L143–156` constructs a fresh vLLM engine using a model identifier without a pinned revision or an engine-local before or after state digest. The recorded PAL script SHA is `6a0611f43f736162e4d71918e695e37bcac0d46bbe08b3ed21032830f2838ae3`. The delivered `exp2b_reasoning_sota_qwen4b.py` is `83ef6dde85ca992a5e248a6797e7d8b2e65e7922ada026a9c88404d2d2e29ea6`, and neither LF nor CRLF normalization reconciles them. The Thinking entry script matches its saved hash, but it imports the PAL module. `R3,R12` and Word `P007,P015,P054,P067,P125` overstate checkpoint identity and verification. Minimal fix: recover exact executed sources including the imported PAL module, pin the checkpoint revision/shards and tokenizer, and retain independently measured pre/post engine-state digests or narrow the claim to observed archive identities. The current records leave actual Thinking weight equality unverified. Also revise the count of runs in R3 to name Exp-1 original/v2, Exp-2B PAL/Thinking, and Exp-3 original/L0 explicitly.

## 2. Method and evaluation audit

- **MAJOR M02 — Conditional masks are misdescribed and pooled in direct comparisons.** Exp-2A `exp2a_editing_sota_qwen4b.py:L715–778` uses `down_ok_map[ci] and (not b_ok)` at L775. Exp-1 v2 `exp1_rg_oslw_v2_rsi.py:L636–656` applies the analogous rule to historical reference flags. By case ID, Exp-2A adds exactly `459, 818, 1129` and removes none relative to Exp-1 on 2-hop. All three record `base_ok=False` and `downstream_hops_known=False` in Exp-1. The three are therefore not excluded because base answered the final question correctly, contrary to `R40` and Word `P063`. The saved Exp-2A trace does not include the intermediate baseline outputs that would explain the mask change. The conditional 3-hop case set agrees across these two Qwen runs. Same-denominator W8 full-pool ratios are `109/59 = 1.84746` and `28/14 = 2.00000`, descriptive given B01. The quoted `1.96×` 2-hop in Word P063 compares `100/163` with `52/166`. `2.27×` 3-hop compares conditional `25/64` with `11/64`. Minimal fix: lock one common per-case eligibility mask and publish manifest IDs and downstream baseline generations. Use unconditional ratios or identify the exact conditional estimand and mask on every comparison.
- **MAJOR M03 — Cross-run seconds per prompt do not establish per-request latency or lower bounds.** `exp2b_thinking_vllm_fast.py:L167–195` assigns batch total / number of prompts to every row. Each of the three splits has exactly one distinct recorded duration. PAL `exp2b_reasoning_sota_qwen4b.py:L577–679,L805–829` amortizes each generation chunk at L649, then includes separate sandbox costs in its aggregate. `R56,R60–62`, Word `P007,P067–068,T4`, Figure 16C compare these with historical L4 BF16 timing from a different execution path. `24.856 s/p` is the largest Thinking split mean, above Word P067's `21.9 s/p`. Raw token means confirm Word `T4R2=14534` and `T4R3=585` are approximately equal-weight averages of split means. Per-item means are `14050.30` and `487.3167` respectively. Historical Qwen `mean_ms_L256` values are 58.21, 58.21, 58.35 (mean 58.2567 ms) and extension values 171.41, 171.13, 171.15 (mean 171.23 ms). Those means are BF16 and cover Chomsky timing. The exact arithmetic accuracy benchmark is separate. Minimal fix: use “batch wall seconds per item,” label hardware, precision, batch and included phases, and time matched workloads on the same hardware when making a latency claim.
- **MAJOR M04 — Truncated proof-of-answer reduces independent reasoning coverage.** PAL `exp2b_reasoning_sota_qwen4b.py:L805–829` preserves only 120 characters of output and prediction and 600 of generated code. Directly rechecked all 140 Chomsky predictions. The 40 arithmetic answer values exceed the saved prefix. The sole recorded failure `ar512d_19`, extension manifest index 49, already differs at the first digit. The retained 512-digit code cannot establish why it differs. The report can recount all 40 correctness flags with evidence limits. Thinking `exp2b_thinking_vllm_fast.py:L175–197` keeps 500-character head and tail segments and pre-extracted metadata. Re-extraction on the synthetic joined excerpt loses the `</think>` marker in two MOD_ARITH examples. The preserved tails still show the boxed `4` and `0` respectively. They agree with saved parsed predictions, with only the second equal to its target. Full IDs/text are needed to independently verify marker positions and token counts. Minimal fix: retain complete code, complete answer bytes, raw generated token IDs, finish/stop reason and exact input hashes. Preserve metadata separately from presentation excerpts.
- **MAJOR M05 — Editing baseline scope and metric need precise labels.** Exp-2A CF `exp2a_editing_sota_qwen4b.py:L539–662` compares only first-token logits on paired targets. The exact flags match in the recount, but `R12`, Word `P007,P015,P058–061,P086` should call S a harmonic score of first-token preference rates. M=2,000 denotes bank size, with the same 500 evaluated CF records and two probe types of 1,000 prompts each. `L1848–1852` supplies the intended edit facts, separate from the QA scoring prompt. `L251–384,L980–1159,L1230–1271,L1279–1490,L1572–1786,L1990–2479` implement substantive baselines and CF-Dev tuning rather than null controls. WISE is a layer-24 side-weight/router adaptation, MeLLo-Lite an adapted iterative prompt workflow. Generation text and case answers agree under the scorer. Authoritative equivalence to published baselines, matched hyperparameter budget, and a causal finding that Layer 24 alone explains the deficit are unestablished. The direct generations use greedy max-new-token budgets with no final-answer insertion in their prompts. MeLLo-Lite intentionally uses edit-memory retrieval and an extra workflow. Minimal fix: identify adapted baselines, publish exact configs and ablations, label 86.25%/87.62% hop-1 metrics as BF16 and first-token preference, and compare common output metrics and scopes.
- **MAJOR M06 — Compile, deletion and retention scopes are mixed.** `R12,R49`, Word `P045,P059,P061,T2`, Figure 16A compare historical Qwen Slot-3 bank compilation with MEMIT/AlphaEdit runs' optimization and application. Exp-2A `L2036,L2204` records `z_sec + apply_sec` and reports projector timing separately. Historical L4 W8 Qwen CF-2000 compile times `2.712, 2.741, 2.783 ms` mean **2.7453 ms**. The `2.78 ms` in the text is the BF16 mean from `2.677, 2.778, 2.895 ms`. Figure A's `2.7 ms` reflects the W8 number. `686.3 s / 2.78 ms = 246,870.5` with displayed rounded inputs. The prose's `246,564×` is close numerically, but lacks a common timing boundary. AlphaEdit sequential BF16 `80.51%` vs simultaneous BF16 `83.86%` gives **−3.35 pp**. Word P061's **−4.76 pp** uses the M=500 BF16 starting score `85.27%`. The shipped W8 table cell should label sequential BF16 explicitly. MEMIT/AlphaEdit collateral deltas (`+87.87`/`+0.310` PPL, `−66.2`/`−2.8` ARC pp) are native-BF16 retention records, juxtaposed with W8 scores. Llama four-bank QA comes from the main run, while L0 PPL comes from the patch. The main Llama four-bank PPL deltas are `+0.0799 / +0.4306`. The L0 patch's `+0.0013 / +0.0000` does not describe simultaneous four-bank retention. Minimal fix: separate hardware, phase and precision for latency/compile/retention, and label F01 as deletion of a logical edit, which can span multiple physical rows.
- **MAJOR M07 — Causality tests and precision are narrower than advertised.** Qwen `exp1_rg_oslw_v2_rsi.py:L313–342,L484–586` builds L0 relation prototypes from edit relation templates, reads the preceding content-token window `[max(0,s_start-16),s_start)`, and writes at the matched token. `Question:` is absent from the gate logic but remains in the evaluation formatter (`neumann_net/v6/run_v6_qwen4b_suite.py:L148–155`), and a content stoplist is part of the experiment. Qwen baseline vs edited BF16 maximum logit drift is `1.0625` vs `1.0625`, and edited W8 drift is `1.0000`. Only gate masks are recorded as equal. `exp1_rg_oslw_v2_rsi.py:L722–767` tests a single suffix appended after an already complete prompt. Llama `exp3_llama31_8b_validation.py:L655–665,L850–929` writes fallback at the first qualifying later content token and stops at `stop_set`. Its calibration scanner backs up one token from the delimiter. `exp3_llama8b_rg_oslw_l0_patch.py:L201–215,L360–382` fixes the calibration start and tests the same full-prefix suffix paradigm. For 2-hop, maximum BF16 edited/base drift is `1.5625/1.5625` and W8 `2.0000`; for 3-hop they are `1.65625/1.65625` and `1.5000`. Both precisions have recorded `0/40` mask mismatches in both splits. No evidence of retroactive writes in the inspected L0 path. Runtime fallback is a bounded scan to the stop delimiter, with writes at `t_cand`, not necessarily at the question end. The Qwen/Llama `generate(max_new_tokens=16)` paths are single 0-CoT answer generations with multiple autoregressive forwards possible (`exp1_rg_oslw_v2_rsi.py:L590–596`; `exp3_llama31_8b_validation.py:L936–963`). `R11,R31,R70,R83,R91,R93` and Word `P050–054,P063,P073,P080` should distinguish finite tests, mathematical recurrence and runtime implementation. `exp3_llama31_8b_validation.py:L588–598` rounds/clamps and rescales quantized values before floating-point `F.linear`. `MB-W8A8 / BB-W8A16` is accurate as numerical quantization scope. “True” needs qualification if interpreted as native integer storage or kernels. Minimal fix: run prefix cuts at each gate-relevant token with adversarial relation suffixes, retain masks and residuals with matched BF16/W8 controls, and describe emitted operations and template boundaries precisely.
- **MINOR N01 — DiffRel alteration and firing are distinct.** Qwen L0 has 16/80 fired and altered in each precision. Llama L0 fires 12/80 (15.0%) and alters 10/80 (12.5%) in each. `R94` and Word `P083` describe 12.5%–20.0% as firing. Correct the firing interval to 15%–20% and state the separate observed alteration interval. A Wikidata relation's lexical similarity may explain specific cases, but causally attributing every hit needs item-level evidence.
- **MINOR N02 — Precision, layout and source labeling.** See Section 4. Historical Qwen core results and exact matched timing should be labeled v6.0, including when reused for the v6.1 comparison. The Qwen v6.0 JSON reports 4,022,468,096 frozen parameters, 4,324,289 active and 4,452,841 total. Exact shares are about 0.1075% active and 0.1107% total. Use consistent rounding rather than `0.107%` versus `0.108%` without scope. Llama's 8,030,261,248 / 6,000,065 / 6,205,417, active 0.0747% and total 0.0773%, agree. Distinguish conditional accuracy, relative preservation, and underlying absolute accuracy.

## 3. Evidence levels

The artifact and lexical checks are recorded local CPU checks. Worktree hashes, denominators, supported per-case scores, packed-key geometry and document-to-reference metadata are direct local evidence. Runtime measurements, frozen-weight claims beyond retained values, deterministic generation across devices, corpus-wide behavior and broad generalization remain limited by the original records. A 3-seed Qwen v6.0 result, a v6.1 Qwen gate result and a single-seed Llama patch are three different evaluations. No rerun or direct attestation of the original GPU boundary was performed.

## 4. Per-case recounts on CPU

Accuracy denotes successes divided by the named case count. ES measures new-target preference on the edit prompts, PS on paraphrases, and NS old-target preference on unrelated neighbor prompts. Larger values are desirable. S is their harmonic mean. The p-values below are unadjusted two-sided exact McNemar probabilities computed from the recorded paired wins and losses. Lower values indicate stronger evidence against equal paired success rates under that test and its assumptions.

### 4.1 Exp-2A CounterFact (16 traces)

全部 4 万条首词得分都能从轨迹中的两个分数复算。表里的成功率衡量模型更偏向哪个首词，完整回答是否正确要用另外的生成测试。

| Trace in exp2a_editing_sota/traces | ES | PS | NS | S (%) | Flag mismatches |
| --- | --- | --- | --- | --- | --- |
| alphaedit_cf_M_2000_bf16.jsonl | 477/500 (95.40%) | 777/1000 (77.70%) | 805/1000 (80.50%) | 83.85848917 | 0 |
| alphaedit_cf_M_2000_w8.jsonl | 476/500 (95.20%) | 776/1000 (77.60%) | 809/1000 (80.90%) | 83.91200204 | 0 |
| alphaedit_cf_M_500_bf16.jsonl | 481/500 (96.20%) | 797/1000 (79.70%) | 817/1000 (81.70%) | 85.27096460 | 0 |
| alphaedit_cf_M_500_w8.jsonl | 480/500 (96.00%) | 796/1000 (79.60%) | 818/1000 (81.80%) | 85.21657318 | 0 |
| ike_cf_M_2000_bf16.jsonl | 500/500 (100.00%) | 315/1000 (31.50%) | 782/1000 (78.20%) | 55.01179904 | 0 |
| ike_cf_M_2000_w8.jsonl | 499/500 (99.80%) | 317/1000 (31.70%) | 787/1000 (78.70%) | 55.27685609 | 0 |
| ike_cf_M_500_bf16.jsonl | 500/500 (100.00%) | 372/1000 (37.20%) | 760/1000 (76.00%) | 59.95249943 | 0 |
| ike_cf_M_500_w8.jsonl | 499/500 (99.80%) | 366/1000 (36.60%) | 768/1000 (76.80%) | 59.56721111 | 0 |
| memit_cf_M_2000_bf16.jsonl | 456/500 (91.20%) | 781/1000 (78.10%) | 717/1000 (71.70%) | 79.54181584 | 0 |
| memit_cf_M_2000_w8.jsonl | 438/500 (87.60%) | 745/1000 (74.50%) | 724/1000 (72.40%) | 77.61866233 | 0 |
| memit_cf_M_500_bf16.jsonl | 476/500 (95.20%) | 804/1000 (80.40%) | 781/1000 (78.10%) | 83.92521607 | 0 |
| memit_cf_M_500_w8.jsonl | 473/500 (94.60%) | 797/1000 (79.70%) | 786/1000 (78.60%) | 83.70413737 | 0 |
| wise_cf_M_2000_bf16.jsonl | 329/500 (65.80%) | 537/1000 (53.70%) | 433/1000 (43.30%) | 52.71089447 | 0 |
| wise_cf_M_2000_w8.jsonl | 321/500 (64.20%) | 546/1000 (54.60%) | 424/1000 (42.40%) | 52.19547389 | 0 |
| wise_cf_M_500_bf16.jsonl | 310/500 (62.00%) | 258/1000 (25.80%) | 720/1000 (72.00%) | 43.61884563 | 0 |
| wise_cf_M_500_w8.jsonl | 309/500 (61.80%) | 257/1000 (25.70%) | 716/1000 (71.60%) | 43.44160871 | 0 |

### 4.2 Exp-2A MQuAKE (16 traces)

16 份多跳轨迹的答对标记，均能从保留的回答和题库重算。条件准确率只算符合筛选规则的题，全量准确率覆盖整套题。两种准确率均越高越好。

| Trace in exp2a_editing_sota/traces | Full exact | Conditional exact | Flag mismatches | Target-list mismatches |
| --- | --- | --- | --- | --- |
| alphaedit_mquake_2hop_full240_bf16.jsonl | 59/240 | 52/166 | 0 | 0 |
| alphaedit_mquake_2hop_full240_w8.jsonl | 59/240 | 52/166 | 0 | 0 |
| alphaedit_mquake_3hop_disjoint202_bf16.jsonl | 14/202 | 11/64 | 0 | 0 |
| alphaedit_mquake_3hop_disjoint202_w8.jsonl | 14/202 | 11/64 | 0 | 0 |
| mello_mquake_2hop_full240_bf16.jsonl | 22/240 | 22/166 | 0 | 0 |
| mello_mquake_2hop_full240_w8.jsonl | 25/240 | 25/166 | 0 | 0 |
| mello_mquake_3hop_disjoint202_bf16.jsonl | 8/202 | 3/64 | 0 | 0 |
| mello_mquake_3hop_disjoint202_w8.jsonl | 4/202 | 1/64 | 0 | 0 |
| memit_mquake_2hop_full240_bf16.jsonl | 4/240 | 3/166 | 0 | 0 |
| memit_mquake_2hop_full240_w8.jsonl | 2/240 | 2/166 | 0 | 0 |
| memit_mquake_3hop_disjoint202_bf16.jsonl | 12/202 | 9/64 | 0 | 0 |
| memit_mquake_3hop_disjoint202_w8.jsonl | 12/202 | 9/64 | 0 | 0 |
| wise_mquake_2hop_full240_bf16.jsonl | 4/240 | 0/166 | 0 | 0 |
| wise_mquake_2hop_full240_w8.jsonl | 4/240 | 0/166 | 0 | 0 |
| wise_mquake_3hop_disjoint202_bf16.jsonl | 2/202 | 0/64 | 0 | 0 |
| wise_mquake_3hop_disjoint202_w8.jsonl | 2/202 | 0/64 | 0 | 0 |

### 4.3 Exp-2B PAL and Thinking (six traces)

Thinking 的 100 题都包含在 PAL 的 180 题里。严格命中要求思考结束、生成正常停止且答案正确。Raw 会从保留文本末尾再找答案，可能把未完成推理里的数字当成答案。截断率越低越好。输出词元数和每题分摊秒数越低，通常代表消耗更少。

| PAL trace | Reported hits | Mean generated tokens | Mean generation s/item | Mean sandbox s/item | Execution errors | Direct output checks / static code checks |
| --- | --- | --- | --- | --- | --- | --- |
| pal_2048_arith_128d_512d.jsonl | 39/40 | 660.9750 | 3.49480 | 0.05697 | 0 | 0 (disagreed 0); 20 complete 128-digit code checks |
| pal_2048_chomsky_L256.jsonl | 100/100 | 292.2800 | 1.23288 | 0.06290 | 0 | 100 (disagreed 0); 0 complete 128-digit code checks |
| pal_2048_chomsky_L512_L1024.jsonl | 40/40 | 801.2500 | 4.92640 | 0.05735 | 0 | 40 (disagreed 0); 0 complete 128-digit code checks |

| Thinking trace | Strict | Raw | Truncated | Mean tokens | Batch seconds/item | IDs affected by omitted `</think>` |
| --- | --- | --- | --- | --- | --- | --- |
| thinking_16384_arith_128d_512d.jsonl | 0/24 | 0/24 | 24/24 | 16384.00 | 24.856 | 0 |
| thinking_16384_chomsky_L256.jsonl | 12/52 | 27/52 | 35/52 | 12806.50 | 17.387 | ch256_MOD_ARITH_5_00 |
| thinking_16384_chomsky_L512_L1024.jsonl | 5/24 | 13/24 | 18/24 | 14411.50 | 21.860 | chext_MOD_ARITH_5_L511_01 |

| Mode | Stratum | n | Primary hits | Raw hits | Truncated | Mean tokens |
| --- | --- | --- | --- | --- | --- | --- |
| pal | ARITH_128D | 20 | 20 | — | — | 277.00 |
| pal | ARITH_512D | 20 | 19 | — | — | 1044.95 |
| pal | CYCLE_NAV_5_L256 | 25 | 25 | — | — | 319.12 |
| pal | EVEN_PAIRS_L256 | 25 | 25 | — | — | 301.00 |
| pal | MOD_ARITH_5_L255 | 25 | 25 | — | — | 273.00 |
| pal | PARITY_L256 | 25 | 25 | — | — | 276.00 |
| pal | CYCLE_NAV_5_L1024 | 5 | 5 | — | — | 1077.20 |
| pal | CYCLE_NAV_5_L512 | 5 | 5 | — | — | 575.00 |
| pal | EVEN_PAIRS_L1024 | 5 | 5 | — | — | 1054.60 |
| pal | EVEN_PAIRS_L512 | 5 | 5 | — | — | 557.20 |
| pal | MOD_ARITH_5_L1023 | 5 | 5 | — | — | 1041.00 |
| pal | MOD_ARITH_5_L511 | 5 | 5 | — | — | 529.00 |
| pal | PARITY_L1024 | 5 | 5 | — | — | 1044.00 |
| pal | PARITY_L512 | 5 | 5 | — | — | 532.00 |
| thinking | ARITH_128D | 12 | 0 | 0 | 12 | 16384.00 |
| thinking | ARITH_512D | 12 | 0 | 0 | 12 | 16384.00 |
| thinking | CYCLE_NAV_5_L256 | 13 | 0 | 3 | 13 | 16384.00 |
| thinking | EVEN_PAIRS_L256 | 13 | 9 | 10 | 3 | 6324.85 |
| thinking | MOD_ARITH_5_L255 | 13 | 3 | 5 | 7 | 12427.62 |
| thinking | PARITY_L256 | 13 | 0 | 9 | 12 | 16089.54 |
| thinking | CYCLE_NAV_5_L1024 | 3 | 0 | 0 | 3 | 16384.00 |
| thinking | CYCLE_NAV_5_L512 | 3 | 0 | 0 | 3 | 16384.00 |
| thinking | EVEN_PAIRS_L1024 | 3 | 2 | 3 | 1 | 9280.00 |
| thinking | EVEN_PAIRS_L512 | 3 | 2 | 3 | 1 | 9952.33 |
| thinking | MOD_ARITH_5_L1023 | 3 | 0 | 2 | 3 | 16384.00 |
| thinking | MOD_ARITH_5_L511 | 3 | 1 | 1 | 1 | 14139.67 |
| thinking | PARITY_L1024 | 3 | 0 | 2 | 3 | 16384.00 |
| thinking | PARITY_L512 | 3 | 0 | 2 | 3 | 16384.00 |

The audited PAL 128-digit code checks parse decimal literals, verify the retained addition expression and independently compute the intended integer sum. They neither execute the generated code nor recover beyond the recorded output prefix. The 512-digit code excerpts are insufficient for full exact production rescoring. Thinking is greedily configured with temperature 0 at the vLLM interface and HF `do_sample=False` in the released PAL code. The original PAL source identity and deterministic rerun remain unverified. Inputs are selected by frozen strata and match the expected manifest targets. PAL receives two worked examples and code/tool access. Thinking receives a task instruction and no interpreter. Report them as system/protocol comparisons.

### 4.4 Exp-1 and Exp-3 MQuAKE raw recount

Qwen 和 Llama 的多跳回答可以用保留文本重新打分。删掉参与调参的前 60 题后仍能看见模型表现，但这只是用旧结果做的敏感性比较。

| Trace | Split | Mode flag | Full hits | Conditional hits | Score mismatches |
| --- | --- | --- | --- | --- | --- |
| mquake_v61_rg_oslw_trace.jsonl | 2hop_full_240 | base_ok | 4/240 | 0/163 | prior flags only |
| mquake_v61_rg_oslw_trace.jsonl | 2hop_full_240 | v54_ok | 5/240 | 1/163 | prior flags only |
| mquake_v61_rg_oslw_trace.jsonl | 2hop_full_240 | v60_bf16_ok | 123/240 | 113/163 | prior flags only |
| mquake_v61_rg_oslw_trace.jsonl | 2hop_full_240 | v60_w8_ok | 124/240 | 114/163 | prior flags only |
| mquake_v61_rg_oslw_trace.jsonl | 2hop_full_240 | v61_bf16_ok | 108/240 | 99/163 | 0 |
| mquake_v61_rg_oslw_trace.jsonl | 2hop_full_240 | v61_w8_ok | 108/240 | 99/163 | 0 |
| mquake_v61_rg_oslw_trace.jsonl | 3hop_disjoint_202 | base_ok | 2/202 | 0/64 | prior flags only |
| mquake_v61_rg_oslw_trace.jsonl | 3hop_disjoint_202 | v54_ok | 2/202 | 0/64 | prior flags only |
| mquake_v61_rg_oslw_trace.jsonl | 3hop_disjoint_202 | v60_bf16_ok | 38/202 | 34/64 | prior flags only |
| mquake_v61_rg_oslw_trace.jsonl | 3hop_disjoint_202 | v60_w8_ok | 40/202 | 35/64 | prior flags only |
| mquake_v61_rg_oslw_trace.jsonl | 3hop_disjoint_202 | v61_bf16_ok | 33/202 | 30/64 | 0 |
| mquake_v61_rg_oslw_trace.jsonl | 3hop_disjoint_202 | v61_w8_ok | 34/202 | 30/64 | 0 |
| mquake_v61_rg_oslw_v2_trace.jsonl | 2hop_full_240 | base_ok | 4/240 | 0/163 | prior flags only |
| mquake_v61_rg_oslw_v2_trace.jsonl | 2hop_full_240 | v54_ok | 5/240 | 1/163 | prior flags only |
| mquake_v61_rg_oslw_v2_trace.jsonl | 2hop_full_240 | v60_bf16_ok | 123/240 | 113/163 | prior flags only |
| mquake_v61_rg_oslw_v2_trace.jsonl | 2hop_full_240 | v60_w8_ok | 124/240 | 114/163 | prior flags only |
| mquake_v61_rg_oslw_v2_trace.jsonl | 2hop_full_240 | v61_bf16_ok | 108/240 | 99/163 | 0 |
| mquake_v61_rg_oslw_v2_trace.jsonl | 2hop_full_240 | v61_w8_ok | 109/240 | 100/163 | 0 |
| mquake_v61_rg_oslw_v2_trace.jsonl | 3hop_disjoint_202 | base_ok | 2/202 | 0/64 | prior flags only |
| mquake_v61_rg_oslw_v2_trace.jsonl | 3hop_disjoint_202 | v54_ok | 2/202 | 0/64 | prior flags only |
| mquake_v61_rg_oslw_v2_trace.jsonl | 3hop_disjoint_202 | v60_bf16_ok | 38/202 | 34/64 | prior flags only |
| mquake_v61_rg_oslw_v2_trace.jsonl | 3hop_disjoint_202 | v60_w8_ok | 40/202 | 35/64 | prior flags only |
| mquake_v61_rg_oslw_v2_trace.jsonl | 3hop_disjoint_202 | v61_bf16_ok | 28/202 | 25/64 | 0 |
| mquake_v61_rg_oslw_v2_trace.jsonl | 3hop_disjoint_202 | v61_w8_ok | 28/202 | 25/64 | 0 |
| mquake_llama8b_rg_l0_trace.jsonl | 2hop_full_240 | base_ok | 0/240 | 0/195 | 0 |
| mquake_llama8b_rg_l0_trace.jsonl | 2hop_full_240 | rg_bf16_ok | 110/240 | 101/195 | 0 |
| mquake_llama8b_rg_l0_trace.jsonl | 2hop_full_240 | rg_w8_ok | 111/240 | 104/195 | 0 |
| mquake_llama8b_rg_l0_trace.jsonl | 3hop_disjoint_202 | base_ok | 2/202 | 0/176 | 0 |
| mquake_llama8b_rg_l0_trace.jsonl | 3hop_disjoint_202 | rg_bf16_ok | 29/202 | 28/176 | 0 |
| mquake_llama8b_rg_l0_trace.jsonl | 3hop_disjoint_202 | rg_w8_ok | 28/202 | 27/176 | 0 |
| mquake_v61_llama8b_per_case_trace.jsonl | 2hop_full_240 | base_ok | 0/240 | 0/195 | 0 |
| mquake_v61_llama8b_per_case_trace.jsonl | 2hop_full_240 | oslw_bf16_ok | 141/240 | 129/195 | 0 |
| mquake_v61_llama8b_per_case_trace.jsonl | 2hop_full_240 | rg_bf16_ok | 110/240 | 102/195 | 0 |
| mquake_v61_llama8b_per_case_trace.jsonl | 2hop_full_240 | oslw_w8_ok | 141/240 | 131/195 | 0 |
| mquake_v61_llama8b_per_case_trace.jsonl | 2hop_full_240 | rg_w8_ok | 87/240 | 80/195 | 0 |
| mquake_v61_llama8b_per_case_trace.jsonl | 3hop_disjoint_202 | base_ok | 2/202 | 0/176 | 0 |
| mquake_v61_llama8b_per_case_trace.jsonl | 3hop_disjoint_202 | oslw_bf16_ok | 47/202 | 44/176 | 0 |
| mquake_v61_llama8b_per_case_trace.jsonl | 3hop_disjoint_202 | rg_bf16_ok | 24/202 | 24/176 | 0 |
| mquake_v61_llama8b_per_case_trace.jsonl | 3hop_disjoint_202 | oslw_w8_ok | 46/202 | 43/176 | 0 |
| mquake_v61_llama8b_per_case_trace.jsonl | 3hop_disjoint_202 | rg_w8_ok | 30/202 | 30/176 | 0 |

| Trace | Split | Pool | W8 method | Reference | Method-only | Reference-only | Exact p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mquake_v61_rg_oslw_trace.jsonl | 2hop_full_240 | full | v61_w8_ok | v54_ok | 104 | 1 | 5.22620349709e-30 |
| mquake_v61_rg_oslw_trace.jsonl | 2hop_full_240 | conditional | v61_w8_ok | v54_ok | 98 | 0 | 6.31088724177e-30 |
| mquake_v61_rg_oslw_trace.jsonl | 3hop_disjoint_202 | full | v61_w8_ok | v54_ok | 32 | 0 | 4.65661287308e-10 |
| mquake_v61_rg_oslw_trace.jsonl | 3hop_disjoint_202 | conditional | v61_w8_ok | v54_ok | 30 | 0 | 1.86264514923e-09 |
| mquake_v61_rg_oslw_v2_trace.jsonl | 2hop_full_240 | full | v61_w8_ok | v54_ok | 105 | 1 | 2.63775365183e-30 |
| mquake_v61_rg_oslw_v2_trace.jsonl | 2hop_full_240 | conditional | v61_w8_ok | v54_ok | 99 | 0 | 3.15544362088e-30 |
| mquake_v61_rg_oslw_v2_trace.jsonl | 3hop_disjoint_202 | full | v61_w8_ok | v54_ok | 26 | 0 | 2.98023223877e-08 |
| mquake_v61_rg_oslw_v2_trace.jsonl | 3hop_disjoint_202 | conditional | v61_w8_ok | v54_ok | 25 | 0 | 5.96046447754e-08 |
| mquake_llama8b_rg_l0_trace.jsonl | 2hop_full_240 | full | rg_w8_ok | base_ok | 111 | 0 | 7.70371977755e-34 |
| mquake_llama8b_rg_l0_trace.jsonl | 2hop_full_240 | conditional | rg_w8_ok | base_ok | 104 | 0 | 9.86076131526e-32 |
| mquake_llama8b_rg_l0_trace.jsonl | 3hop_disjoint_202 | full | rg_w8_ok | base_ok | 27 | 1 | 2.16066837311e-07 |
| mquake_llama8b_rg_l0_trace.jsonl | 3hop_disjoint_202 | conditional | rg_w8_ok | base_ok | 27 | 0 | 1.49011611938e-08 |
| mquake_v61_llama8b_per_case_trace.jsonl | 2hop_full_240 | full | rg_w8_ok | base_ok | 87 | 0 | 1.29246970711e-26 |
| mquake_v61_llama8b_per_case_trace.jsonl | 2hop_full_240 | conditional | rg_w8_ok | base_ok | 80 | 0 | 1.65436122511e-24 |
| mquake_v61_llama8b_per_case_trace.jsonl | 2hop_full_240 | full | oslw_w8_ok | base_ok | 141 | 0 | 7.17464813734e-43 |
| mquake_v61_llama8b_per_case_trace.jsonl | 2hop_full_240 | conditional | oslw_w8_ok | base_ok | 131 | 0 | 7.34683969264e-40 |
| mquake_v61_llama8b_per_case_trace.jsonl | 3hop_disjoint_202 | full | rg_w8_ok | base_ok | 30 | 2 | 2.46334820986e-07 |
| mquake_v61_llama8b_per_case_trace.jsonl | 3hop_disjoint_202 | conditional | rg_w8_ok | base_ok | 30 | 0 | 1.86264514923e-09 |
| mquake_v61_llama8b_per_case_trace.jsonl | 3hop_disjoint_202 | full | oslw_w8_ok | base_ok | 46 | 2 | 8.3630879999e-12 |
| mquake_v61_llama8b_per_case_trace.jsonl | 3hop_disjoint_202 | conditional | oslw_w8_ok | base_ok | 43 | 0 | 2.27373675443e-13 |

| 2-hop trace | Dev IDs in full | Dev IDs in conditional | W8 original full | W8 residual full | W8 original conditional | W8 residual conditional |
| --- | --- | --- | --- | --- | --- | --- |
| mquake_v61_rg_oslw_trace.jsonl | 60 | 50 | 108/240 | 74/180 | 99/163 | 66/113 |
| mquake_v61_rg_oslw_v2_trace.jsonl | 60 | 50 | 109/240 | 76/180 | 100/163 | 67/113 |
| mquake_llama8b_rg_l0_trace.jsonl | 60 | 50 | 111/240 | 87/180 | 104/195 | 82/145 |
| mquake_v61_llama8b_per_case_trace.jsonl | 60 | 50 | 87/240 | 62/180 | 80/195 | 56/145 |

### 4.5 Same-subject unrelated controls, Llama NS and SSDR

触发数是改写门打开的次数，改动数是最终文字真的变了的次数。对无关问题来说这两个数越低越好。Llama L0 的 W8 轨迹没有保留 W8 基线文本，该列只能重数标记。

| Trace | Control | n | Mode | Fired | Altered | Text mismatch / limit | Rows on dev-60 subjects |
| --- | --- | --- | --- | --- | --- | --- | --- |
| unrel_ssdr_v61_rg_oslw_trace.jsonl | generic_40 | 40 | v61_bf16 | 0 | 0 | 0 | 40 |
| unrel_ssdr_v61_rg_oslw_trace.jsonl | generic_40 | 40 | v61_w8 | 0 | 0 | 0 | 40 |
| unrel_ssdr_v61_rg_oslw_trace.jsonl | ssdr_oslw_80 | 80 | v61_bf16 | 17 | 16 | 0 | 80 |
| unrel_ssdr_v61_rg_oslw_trace.jsonl | ssdr_oslw_80 | 80 | v61_w8 | 17 | 16 | 0 | 80 |
| unrel_ssdr_v61_rg_oslw_v2_trace.jsonl | generic_short_40 | 40 | bf16 | 0 | 0 | 0 | 40 |
| unrel_ssdr_v61_rg_oslw_v2_trace.jsonl | generic_short_40 | 40 | w8 | 0 | 0 | 0 | 40 |
| unrel_ssdr_v61_rg_oslw_v2_trace.jsonl | generic_rich_40 | 40 | bf16 | 0 | 0 | 0 | 40 |
| unrel_ssdr_v61_rg_oslw_v2_trace.jsonl | generic_rich_40 | 40 | w8 | 0 | 0 | 0 | 40 |
| unrel_ssdr_v61_rg_oslw_v2_trace.jsonl | ssdr_oslw_80 | 80 | bf16 | 16 | 16 | 0 | 80 |
| unrel_ssdr_v61_rg_oslw_v2_trace.jsonl | ssdr_oslw_80 | 80 | w8 | 16 | 16 | 0 | 80 |
| unrel_llama8b_rg_l0_trace.jsonl | generic_short_40 | 40 | rg_bf16 | 0 | 0 | 0 | 40 |
| unrel_llama8b_rg_l0_trace.jsonl | generic_short_40 | 40 | rg_w8 | 0 | 0 | W8 baseline text absent | 40 |
| unrel_llama8b_rg_l0_trace.jsonl | generic_rich_40 | 40 | rg_bf16 | 0 | 0 | 0 | 40 |
| unrel_llama8b_rg_l0_trace.jsonl | generic_rich_40 | 40 | rg_w8 | 0 | 0 | W8 baseline text absent | 40 |
| unrel_llama8b_rg_l0_trace.jsonl | ssdr_oslw_80 | 80 | rg_bf16 | 12 | 10 | 0 | 80 |
| unrel_llama8b_rg_l0_trace.jsonl | ssdr_oslw_80 | 80 | rg_w8 | 12 | 10 | W8 baseline text absent | 80 |
| unrel_ssdr_v61_llama8b_trace.jsonl | generic_40 | 40 | oslw_bf16 | 40 | 39 | 0 | 40 |
| unrel_ssdr_v61_llama8b_trace.jsonl | generic_40 | 40 | rg_bf16 | 0 | 0 | 0 | 40 |
| unrel_ssdr_v61_llama8b_trace.jsonl | generic_40 | 40 | rg_w8 | 0 | 0 | 0 | 40 |
| unrel_ssdr_v61_llama8b_trace.jsonl | generic_rich_40 | 40 | oslw_bf16 | 40 | 37 | 0 | 40 |
| unrel_ssdr_v61_llama8b_trace.jsonl | generic_rich_40 | 40 | rg_bf16 | 0 | 0 | 0 | 40 |
| unrel_ssdr_v61_llama8b_trace.jsonl | generic_rich_40 | 40 | rg_w8 | 0 | 0 | 0 | 40 |
| unrel_ssdr_v61_llama8b_trace.jsonl | ssdr_oslw_80 | 80 | oslw_bf16 | 80 | 64 | 0 | 80 |
| unrel_ssdr_v61_llama8b_trace.jsonl | ssdr_oslw_80 | 80 | rg_bf16 | 33 | 18 | 0 | 80 |
| unrel_ssdr_v61_llama8b_trace.jsonl | ssdr_oslw_80 | 80 | rg_w8 | 24 | 9 | 0 | 80 |

NS 越高表示原有无关事实越少受到干扰。SSDR 是不同关系下的误触次数，越低越好。

| Llama CF NS mode | Strict wins / 1000 | Ties (failures) | Flag mismatches |
| --- | --- | --- | --- |
| base_bf16 | 866 | 1 | 0 |
| base_w8 | 862 | 5 | 0 |
| m500_bf16 | 864 | 1 | 0 |
| m2000_bf16 | 863 | 1 | 0 |
| m500_w8 | 860 | 5 | 0 |
| m2000_w8 | 859 | 5 | 0 |

| Queried relation | n | m500_bf16 | m2000_bf16 | m500_w8 | m2000_w8 |
| --- | --- | --- | --- | --- | --- |
| P101 | 10 | 0 | 0 | 0 | 0 |
| P103 | 10 | 0 | 0 | 0 | 0 |
| P106 | 10 | 0 | 0 | 0 | 0 |
| P108 | 10 | 0 | 0 | 0 | 0 |
| P127 | 10 | 0 | 0 | 0 | 0 |
| P1303 | 10 | 0 | 0 | 0 | 0 |
| P131 | 10 | 1 | 1 | 1 | 1 |
| P136 | 10 | 0 | 0 | 0 | 0 |
| P138 | 10 | 0 | 0 | 0 | 0 |
| P140 | 10 | 0 | 0 | 0 | 0 |
| P1412 | 10 | 0 | 0 | 0 | 0 |
| P159 | 10 | 0 | 0 | 0 | 0 |
| P17 | 10 | 1 | 1 | 1 | 1 |
| P176 | 10 | 0 | 0 | 0 | 0 |
| P178 | 10 | 1 | 1 | 1 | 1 |
| P19 | 10 | 2 | 2 | 2 | 2 |
| P190 | 10 | 0 | 0 | 0 | 0 |
| P20 | 10 | 0 | 0 | 0 | 0 |
| P264 | 10 | 0 | 0 | 0 | 0 |
| P27 | 10 | 0 | 0 | 0 | 0 |
| P276 | 10 | 1 | 1 | 1 | 1 |
| P30 | 10 | 0 | 0 | 0 | 0 |
| P36 | 10 | 0 | 0 | 0 | 0 |
| P364 | 10 | 0 | 0 | 0 | 0 |
| P37 | 10 | 0 | 0 | 0 | 0 |
| P39 | 10 | 0 | 0 | 0 | 0 |
| P407 | 10 | 1 | 1 | 1 | 1 |
| P413 | 10 | 0 | 0 | 0 | 0 |
| P449 | 10 | 0 | 0 | 0 | 0 |
| P463 | 10 | 0 | 0 | 0 | 0 |
| P495 | 10 | 0 | 0 | 0 | 0 |
| P641 | 10 | 0 | 0 | 0 | 0 |
| P740 | 10 | 1 | 1 | 1 | 1 |
| P937 | 10 | 0 | 0 | 0 | 0 |
| Total | 340 | 8 | 8 | 8 | 8 |

Llama M22 retained generation trace is W8: strict target prefix 37/40 and adjacent-token repeats 0/40. Main JSON separately reports BF16 36/40. Llama full S of 91.70/91.55 and 91.66/91.51 is consistent with recorded ES=PS=.946 and recomputed NS. ES/PS per-case logits are not retained in the designated five traces.

### 4.6 Llama 3,200-entity purge and raw key-bank geometry

3,200 个名字来自 CF-Train，与十类被排除的名字没有重合。去重按大小写和空格归一化执行。

| Locked role set | Unique normalized names | Intersection |
| --- | --- | --- |
| dev_500 | 797 | 0 |
| test_500_sealed | 796 | 0 |
| mq2 top_answers_aliases | 1175 | 0 |
| mq2 rewrite_subj_targets | 566 | 0 |
| mq2 nested_single_hops_answers_aliases | 1248 | 0 |
| mq2 nested_new_single_hops_answers_aliases | 1852 | 0 |
| mq3 top_answers_aliases | 276 | 0 |
| mq3 rewrite_subj_targets | 265 | 0 |
| mq3 nested_single_hops_answers_aliases | 0 | 0 |
| mq3 nested_new_single_hops_answers_aliases | 500 | 0 |

Forbidden union: 4736. MQ3 legacy `single_hops` has no names in the manifest; this role check is a structural zero. This method checks literal normalized role names and supplied aliases. It does not resolve unlisted real-world aliases.

键距离表示两个 256 位编码有多少位不同。本实验要求最小距离超过 32，这样两个键就不会同时落入同一个允许误差范围。

| Bank | Physical rows | Pairs checked | Min Hamming distance | Pairs at distance ≤32 |
| --- | --- | --- | --- | --- |
| M_500 | 685 | 234270 | 94 | 0 |
| M_2000 | 2741 | 3755170 | 88 | 0 |



## 5. Figure 16 and final text, reconciled to source evidence

Figure 16 is a four-panel quantitative grid. Its core argument is that an edited memory bank and a gated write-back can preserve locality while improving task scores across two backbones. The 4,380 × 3,000 original PNG was visually inspected at full image scale. The four panel titles, axes, category names, annotations and legends were legible, with no observed clipping or disruptive overlap. The narrow translucent callouts in panel A cross some bar edges. The Qwen/Llama palette in D remains distinguishable, but panel A's legend represents the multi-colored M=2,000 series with a single purple patch. Distinguish sizes by hatching or a neutral isomorphic category mark and include sample/seed uncertainty where applicable. Word Figure 4 embeds this exact PNG. Readability at printed page size is unverified.

| Panel, source lines | Checked observations and minimum corrections |
| --- | --- |
| A, `neumann_net/v6_1/plot_v61_final_figures.py:L94–133` | Rounded W8 M=500/M=2,000 S values match 43.4/52.2 WISE, 59.6/55.3 IKE, 83.7/77.6 MEMIT, 85.2/83.9 AlphaEdit and 90.2/90.2 historical NeumannNet. The 182 s, 687 s, 686 s and 2.7 ms labels round saved fields, with mixed phase, device and precision labels as M06. Seq 80.5% is BF16. Rounded ΔARC−66% is an absolute percentage-point change. |
| B, `plot_v61_final_figures.py:L141–197` | Heights match recorded W8 0/0 WISE, 1.2/14.1 MEMIT, 15.1/1.6 MeLLo-Lite, 31.3/17.2 AlphaEdit, 69.9/54.7 old OSLW, 61.4/39.1 RG. The 2-hop denominator is 166 for edited baselines and 163 for historical OSLW/RG. Use common-mask or full-pool bars. Label MeLLo-Lite accurately and move it out of a title implying all bars use 0-CoT. Add in-sample notices for the two control zeros and relabel causality as recorded mask agreement. |
| C, `plot_v61_final_figures.py:L205–245` | Strict Thinking 23.1/20.8/0.0, PAL 100/100/97.5, and historical exact symbolic 100/100/100 match the records. The plot labels 17.4, 21.9 and 24.9 s/p are batch means. The 58 and 171 ms are historical BF16 L4 Chomsky measurements. Denominators 52/100, 24/40 and 24/40 refer to Thinking/PAL only. Add the Neumann denominators and note unequal datasets and budgets. Labels “1 pass / 0 CoT” are valid for the bound algorithmic operator, separately from MQuAKE generation. |
| D, `plot_v61_final_figures.py:L257–307` | 90.2 and 91.5 CF S, 61.4 and 53.3 MQuAKE 2-hop conditional, 100% exact algorithmic and 100% Generic-40/ARC relative preservation agree with saved figures. Llama ARC is 411/500 (82.2%) both before and after, not absolute 100% test accuracy. Generic-40 is a development-subject control. Change axis or labels to distinguish scores from relative preservation, include dataset sizes and identify main versus patch. F01, ΔPPL and unmount use distinct operation scopes. |

图 16 的柱高大多能对上记录。图里把不同题目筛选规则、不同机器和不同计时方式的数据放在一起，需要标清，读者才能公平比较。`S` 和准确率越高越好，`s/p` 表示每题分摊时间，越低越省时间。`ΔPPL` 比较语言模型在文本上的困惑度变化，接近零表示影响更小。

### 5.1 Technical report line audit

| Report lines | Source and evaluation |
| --- | --- |
| R1–9 | Scope and figure link resolve. Historical anchors and 9/9, 45/45 are supported locally. The all-run W0 statement and run count fail B02. |
| R11,R19–22 | Exp-1 v2 record matches 648.6 s, A100, L0/16/mean/0.07372 and zero trainable weights for the gate. Dev scores `0.3528 / 0.0231`, AUC .9392 and J .8333, L4 `0.2156` and J .75 are recorded. These are selection-pool metrics under B01. AUC is a ranking score and J is sensitivity minus false-positive rate at the threshold. Higher is better in both cases. |
| R12,R36–49 | Exp-2A elapsed 2937.6 s and A100 recorded. Independent counts and harmonic scores are in §4.1–4.2. Unedited S=.2273/.2286, WISE time rounded to 181.9 s, MEMIT 687.19 s, AlphaEdit 686.27 s, retention deltas and ratios map to Exp-2A JSON. Distinctions B01–B02, M02 and M05–M06 apply. Historical Qwen v6.0 W8 means (`90.21333%`, `90.17333%`), sample SD both `.14640 pp`, and BF16 (`90.45%`, `90.41%`), sample SD both `.13856 pp`, support the printed 3-seed summary with historical scope. The W8 `M=2000` compile mean is 2.7453 ms. |
| R13,R66–85 | Llama phase 0/2/3/4/5 and L0 patch summary records. Architecture 8,030,261,248 frozen and 6,000,065 active/6,205,417 total, 0.0747%/0.0773%, match. M2 saved `257/257` each of five modes, M9 .002855, max 15, none >16, n=500 subjects. BF16/W8 exact Chomsky are 4,000 + 400, 512-digit 25/25 and worst carry 5/5. Synchronized L255 54.36 vs 351.74 ms and 81.48 vs 874.91 ms yield 6.47× and 10.74× rounded (A100, 5 warmups, 20 repeats). F01 reports 0.0 on 499 survivors in six tests (first, two-physical-row middle, final in each precision). QA base and four-bank ARC 411/500 and BoolQ 406/500, MMLU 338→337/500. Crosstalk zero on 27/30 both-active examples. Unmount 2.029 ms, SD .036 over 10 repeats, recorded max FP32/BF16 logit delta 0.0. Patch PPL and MQ values have §4 backing and M06/M07 scope limits. Timed paths, task outputs without raw predictions and F01 logits were not rerun. |
| R23–32 | W8 paired count replay in §4.4 gives p=`2.6377536518e-30`, `3.1554436209e-30`, `2.9802322388e-08`, `5.9604644775e-08`, matching printed rounding. p-values are descriptive of this outcome record and require untouched hypotheses/cases for confirmatory interpretation. 39/40 historical unconditioned short alteration and 0/40 current short/rich agree in stored evidence. R31 measures BF16 baseline matching numerical drift, not exact logit equality. Current PPL 15.6160→15.6234 and 14.9677→14.9677, 7/81,920 and 0/20,480 fires are recorded. The historical PPL values should identify their original active configuration and corpus. |
| R53–62 | Split counts, timing, rounding and output-score limitations in §4.3, M03–M04. `1,650` pools 500+50 across 3 seeds, distinct from the subset and digits shown in the header. `12,000` and `1,200` repeat the same locked 4,000 and 400 across seeds. The time intervals use historical L4 BF16 and the hardware ordering of the comparison is unestablished. |
| R68–70 | Elapsed 1928.7 + 790.6 s, A100, candidate gate scores .2818/.0390=7.2256 on dev and PPL reductions .0271→.0013 / .0120→.0000 agree with stored summaries. 41.0%=80/195 and 53.33%=104/195 agree with raw traces. The original stop-scan bug is source-visible. The attribution of low separation to a particular attention-sink cause is a hypothesis in the absence of its own intervention. |
| R87–95 | W8 label and local artifact scopes in M01 and M07. Residual firing vs alteration correction N01. The ledger-listed 94, including this report's source R1–95, and embedded 45 digest counts pass. |

这里复算的分数和概率大多与报告一致。需要重做的是影响结论的评测设计和权重验证。`p` 越小代表在统计假设成立的前提下，记录中两种方法出现这么大差异的可能性越小。

### 5.2 Word paragraph and table audit

Every substantive paragraph P001–P126 and all five tables were extracted through python-docx. The matrix distinguishes exact checks from quoted historical/runtime measurements in the retained records. Source in `paper/build_manuscript_v61.py` is cited where it localizes an emitted issue.

| Docx location | Result and concrete correction |
| --- | --- |
| P001–P006 | P004 predeclares completion of the independent v6.1 audit. P003 “Anonymous Authors” is undermined by an identifiable repository at P005. The advertised verifier is absent in the bound checkout. M01. |
| P007 | Pillar A macro scores and exact p confirmed below. Case controls, timing scope, comparison ratios and all-run W0 claims require B01–B02/M02/M03. Separate algorithmic accuracy from Chomsky-only timing. Compare v6.0 core Qwen with v6.1 regression patches under exact stage identities. |
| P008–P012 | Terms and literature interpretation. “Prove structural” and universal attention/weight limits go beyond the three arms. P011's `beta ~ 10^8` and weights >150 are mechanism claims about inspected examples/prior work, not numerical bounds for all decoder Transformers. Local bibliography agreement does not establish literature proof. |
| P013 | Exact paired McNemar raw p=.00048828125 and Holm p=.0009765625 for two comparisons. A1/B0 graft contrast uses 30,720 tokens on RTX 4060 Ti in `results/colab_v5_qwen4b/neumann_v5_gate2_supplement.json::B2_exact_same_gpu_matched_graft`, +.0067/+10.7246. +.0044 is a different 81,920-token historical Qwen mounted measurement. Do not present all three as matched controls. |
| P014–P016 | Overhead/timing/scales in M06/N02. Specify historical Qwen 3-seed BF16/W8 and one-seed Llama. The exact same shared source hash is checked but code includes Llama-specific tokenizer/bridge taps and fallback. Rephrase “every result” and “zero new inference ops” to inherited motherboard code plus backbone-specific integration. The RAG and LoRA+Replay claim needs scoped historical rows or removal from the listed v6.1 Exp-2A/2B evaluation. 1.85× and 2.00× are the full-pool ratios under B01, with conditional qualifications in M02. |
| P017–P023 | Citation indexes refer to the extracted bibliography. P019 O(log L) depth is not a measured rounding-error scaling law. P021 late injection, WISE router, and method limitations are observations/interpretations of current adapted baselines. P023 exact single-forward algorithmic readout is separate from the autoregressive multi-hop generation. |
| P024–P033 / T1 | 105 trials total, 35 per arm over 7 tasks/Eval Best. Recomputed FP32/BF16/W8A8 and p in §5.3. Qwen3.5-9B secondary control has 0/35 recorded per arm after whitelist. P033's claim that frontier-level reasoning is universally required is unsupported by one capacity-floor control. Label graft device, blocks and matched versus cross-run scope. |
| P034–P037 | Architecture diagram and counts. Qwen/Llama weight sizes and calibrated active counts match saved architecture fields. OSLW scans, 352-register bus and active bridge dimensions can be reviewed in `neumann_net/v6/core_v6.py` and inherited `neumann_net/v5/core_v5.py`. Word Figure 2 is an inherited architecture PNG. Align its labels with the current operator enumeration. |
| P038–P045 | 10 dyadic stages at L=1,024, 256-bit addresses, widths 1–8, `128-d_H`, 257 possible distances and half-integer gates are internally consistent as stated under their domains. In Proposition 1, the `.20` bound needs a definition of aggregate perturbation at each threshold and the local margin. For σ(x)=clamp(4x,0,1), `x=.5` with aggregate perturbation <.20 saturates. Two independent per-input −.19 errors at the AND stage shift .5 to .12 and do not saturate. Specify the norm and compositional margin or narrow the claim. The 1.8 ms value applies to historical Qwen M=500 and not to all 500–2,000 bank builds. |
| P046–P052 | §4.6 validates the 10-way normalized-name purge for Llama. OSLW's exact orthogonal-complement statement assumes orthonormal basis and exact arithmetic. It does not identify syntax or discourse as exactly contained in that complement. Explain empirical finite-precision residuals separately. The .353/.023 and .282/.039 score ratios are descriptive dev score means and no noise variance is used. `>7×–15× SNR` needs to be called a ratio of means. Gate causal scope in M07. |
| P053–P055 | Nine input identities confirmed. M20 firewall is code/record-based, and does not cure the separate gate calibration overlap. Target field in the CF bank is the intended edit. Every baseline/output must identify the result's source and W0 limitations B02. |
| P056–P061 / T2 | Every shown S has direct recounts or the historical v6.0 seed aggregate. W8 point scores, BF16 retention, write time, bank size, drift/F01 boundaries and the AlphaEdit −3.35 pp correction in M05–M06. IKE “0 ms” means no parameter optimization in the record, not zero retrieval/prompt overhead. Strong textbook scores do not prove all baseline adaptations are faithful. `paper/build_manuscript_v61.py:L603–604` emits the incorrect −4.76 pp delta. |
| P062–P064 / T3 | Conditional/full values, and factual error about three removed cases in M02. Main W8 control tallies P063 agree with §4.5. `build_manuscript_v61.py:L613–638` emits single-forward wording, mixed ratio scopes, and a table with LLM-pass averages derived from BF16 in a W8 caption. MeLLo-Lite BF16 times 671.68–908.91 ms, passes 5.95–8.08. W8 times 698.12–916.14 ms, passes 5.87–7.89. Use named units (mean decoder calls vs multiples, and timing in its own column). |
| P066–P071 / T4 | PAL/Thinking strata 14 and totals correct. T4 averages, up-to/max, hardware, latency and truncated artifacts in M03–M04. P067 cannot attribute the only PAL failure to transcription with the retained 512-digit code. P071 historical v6.0 timing uses one matched seed on L4 (86.17 vs 370.87 ms BF16 and 117.66 vs 923.7 ms W8) and 1,315,840 removed pointer parameters. Different seeds support core accuracy vs timing. |
| P072–P077 / T5 | Recorded Llama dimension 4096, layers 32, vocab 128,256, taps (7,11,15)/(10,21,25,30) and probe ranges match. Main and L0 metrics in §4.4–4.6, relative retention and rewrite caveats M06–M07. Qwen M9 0.33% is historical `phase0_m9_mar_w8_bit_flip_rate`; Llama 0.2855% rounds to 0.29%. P074's blanket “3-seed on L4 / A100” obscures that the Qwen RG section is an A100 result with no 3-seed release trace. Figure 4 matches Figure 16 byte for byte. |
| P078–P086 | P080 uses the correct numerical quantization labels, with implementation caveat M07. P081's 0/20 unaligned arithmetic, P082's 50/50 swaps, and the historical bus ceilings are historical/source-scope assertions. Use exact test names and preserve input constraints. P083 must use the firing versus altered distinctions N01. P084 n=5 per task and p=.125 are correct together with 35 paired trials per arm, if clarified. P084's use of bare content hashes as “signing” is inaccurate. P086 must narrow universal claims to observed task and evaluation scope. |
| P088–P123 | All 36 printed references compared byte-for-character after paragraph extraction to the numbered rendering of local authors, title, year, venue and ID fields in `paper/verified_references.json`. Results 36/36. External biblio provenance was not rechecked. |
| P124–P126 | Ledger and trace claim “every result” exceeds file coverage. Historical and current result scopes in §1 and §3. No local public CPU verifier present at the printed relative path. Remove prewritten v6.1 audit success. |

Word 正文的主要数字能追到本地记录。稿子要改清楚哪些结果来自旧版、哪些只测了一次，以及哪些断言还缺完整原始记录。

### 5.3 Historical controls and Word embedded assets

Pillar A 的三组方法在原始高精度下均达到满分，量化后两组分数下降。`OOD` 指训练或开发时未覆盖的测试范围，准确率与完全答对的试验数越高越好。`|W|` 衡量权重的绝对值大小，这张表用它比较实验中的权重范围。

| Arm | Paired best trials | FP32 OOD % | BF16 OOD % | W8A8 OOD % | Perfect W8 trials | Peak task-median |W| |
| --- | --- | --- | --- | --- | --- | --- |
| A2 | 35 | 100.00000 | 91.28152 | 79.66429 | 23/35 | 32.0 |
| A3 | 35 | 100.00000 | 100.00000 | 91.14581 | 31/35 | 18.0 |
| B1 | 35 | 100.00000 | 100.00000 | 100.00000 | 35/35 | 9.125 |

- B1 vs A2, paired on `(task, trial)`: b=12, c=0, p=0.00048828125.
- B1 vs A3, paired on `(task, trial)`: b=4, c=0, p=0.125.

Word 内嵌的四幅图和仓库里的四个对应文件逐字节相同。像素数说明原图尺寸，实际排版的可读性还取决于印刷尺寸。

| Word figure | Local PNG | Pixel dimensions | Embedded hash | Comparison |
| --- | --- | --- | --- | --- |
| 1 | fig13_pillarA_same_agent_wsp_showdown.png | 5014×1600 | 79ca7e215b74dbe4cbce04a2881c6484364bff943cc66edbef2fa7ddf0071a77 | byte exact |
| 2 | fig0_neumann_v6_architecture.png | 3680×1952 | 7dc5ef55e0698a922b9e23b2d65241cae51259cee4bd62a20dd07946c533ecf0 | byte exact |
| 3 | fig15_neumann_v6_breakthroughs.png | 4320×2880 | badce28e74a782a668c2e7d06f90c2d56f1ccf0728fa992ae62330963b180423 | byte exact |
| 4 | fig16_v61_sota_and_cross_backbone.png | 4380×3000 | fde9d93fafc5602faba04f12c0259d8f19b16dffecd78d02d306b23e78bbd650 | byte exact |

## 6. Closing integrity and line-referenced check appendices

### 6.1 Release ledger (final complete re-read)

清单的 94 份输入文件在审计开始和结束时都匹配。表里的字节数是文件大小，SHA-256 是核对文件内容的指纹。

| Ledger line | Path relative to repository | Bytes | Independently computed SHA-256 | Result |
| --- | --- | --- | --- | --- |
| 11 | neumann_net/v6_1/__init__.py | 118 | 85ec60f5e06b2d25a924bdea4964ca25e65e532aafd7c4f769fff230de21e503 | match |
| 15 | neumann_net/v6_1/exp1_rg_oslw_probe_and_eval.py | 60919 | 8daa75bc26061552b7a76e705a096bac7193bd2b24ae43468fd184248c14944c | match |
| 19 | neumann_net/v6_1/exp1_rg_oslw_v2_rsi.py | 46799 | 4a32cef3d49fbe61914252bcfa379edd4f98c94557900ad92b1f11594249db16 | match |
| 23 | neumann_net/v6_1/exp2a_editing_sota_qwen4b.py | 113294 | a965d07313492741477f9d111e459afae22ae52ff1bbbb7742333b06183603e6 | match |
| 27 | neumann_net/v6_1/exp2b_reasoning_sota_qwen4b.py | 47236 | 83ef6dde85ca992a5e248a6797e7d8b2e65e7922ada026a9c88404d2d2e29ea6 | match |
| 31 | neumann_net/v6_1/exp2b_thinking_vllm_fast.py | 10476 | 87ec86912f3eb7e8a270f115fb13e09c20e86e105e794e18f7c2a74f4b85b1e4 | match |
| 35 | neumann_net/v6_1/exp3_llama31_8b_validation.py | 159170 | 719f72048f353d60f6441a3365c41401c9f25dcffb10752559f1b0f5f4ccfd6d | match |
| 39 | neumann_net/v6_1/exp3_llama8b_rg_oslw_l0_patch.py | 29463 | 9b81885f08df45819692e0311f6581bb51ea3b565ccff3cccff5aab2278f138a | match |
| 43 | neumann_net/v6_1/generate_v61_report_and_ledger.py | 36106 | 7fb7a55df8bc8dea77dd5ca5426ed69f939705c90f29cf19c17b98183f00faa2 | match |
| 47 | neumann_net/v6_1/plot_v61_final_figures.py | 18417 | a6b7cfe6af29556aa38e0ff7896b457f0e74470b378e025ae65cf2cd22e3cba7 | match |
| 51 | neumann_net/v6_1/test_exp2_sota_cpu.py | 21189 | 90155ab6ae6cb6a1e3d89dcbc0b7ad3b9d9f1153340ed08b606215775e15b69d | match |
| 55 | neumann_net/v6/core_v6.py | 28204 | 366a27f0f36c91875f846e7cac76303c9da70682e1cffcaa63bf840490169d9e | match |
| 59 | neumann_net/v6/qwen_dualrail_v6.py | 25377 | 58e065e8242cf821f3fb255e534d5e7369d1e738dd8cb474c53c99ccf5c928f2 | match |
| 63 | paper/metrics_loader.py | 7805 | 97e49b6ef0ad3410320d5b05df5586bca13359b7b27e1688e9f94d218b8eac92 | match |
| 67 | paper/docx_engine.py | 18116 | 2bb0cd3e1f36323924fabd8ce0a9dba9054e875dc8585488d6654d1186ac99c9 | match |
| 71 | paper/build_manuscript_v61.py | 73698 | 7805eab7b48779561479a69f42995079795ca86ec73c290d7bebc0820a3ab0f4 | match |
| 75 | paper/verified_references.json | 12978 | 16b465c993cca9a3c165029ae7073fe8d4d5e6735a1cdf82c331c41650b6c2b3 | match |
| 79 | paper/VENUE_RECOMMENDATIONS.md | 6988 | 75274af06655b86ed2209a677df4c75392c9a2ccb7c1a11ba47b47ced3830409 | match |
| 83 | figures/fig16_v61_sota_and_cross_backbone.png | 743650 | fde9d93fafc5602faba04f12c0259d8f19b16dffecd78d02d306b23e78bbd650 | match |
| 87 | figures/fig16_v61_sota_and_cross_backbone.svg | 254341 | d2996bc0d5300e1cd133a73fba8f27d4d3abbda4ea8556bd6ab5720874e2f026 | match |
| 91 | neumann_net/v5/manifests/arith_test_500_sealed.jsonl | 343589 | 6cbf88c92381a0b820d88d6bcf4c21e806b0b0e9df9c6f7169d82fbe812c82b1 | match |
| 95 | neumann_net/v5/manifests/cf_dev_500.jsonl | 369414 | b5377212cba14460df7f8be322897dc07b3b2bc92f86857d3752fd7c264eea0f | match |
| 99 | neumann_net/v5/manifests/cf_test_500_sealed.jsonl | 370662 | 625e968ed174d74bd9ff98a2015a6a8991ea0a6e6014d251330b9d3a883943ed | match |
| 103 | neumann_net/v5/manifests/cf_train.jsonl | 2975081 | d3d3d842bec64db3f1f40de0653d51c291a43869e355776529b73c32c94336c1 | match |
| 107 | neumann_net/v5/manifests/chomsky_test_4000_sealed.jsonl | 677200 | e477bf585277bf43d6d6f873907130fde8f4d2fc334903c9404afd8d8a82fcec | match |
| 111 | neumann_net/v6/manifests/arith_v6_ext_256_512d_sealed.jsonl | 218332 | bb352fc6dd5004fa85117d38bc202514152485376ac3688cd160d174b5a67e8d | match |
| 115 | neumann_net/v6/manifests/chomsky_v6_ext_L512_L1024_sealed.jsonl | 335500 | 842d7def53626de00e132cda226845b6e2fe3aea29c947739153069766cdd42a | match |
| 119 | neumann_net/v6/manifests/mquake_v6_catB_2hop_full240.jsonl | 471840 | d79301b501105a494097179b1656db5595180b7af4dddc1ce6e8b7d1a4e9c43c | match |
| 123 | neumann_net/v6/manifests/mquake_v6_catB_3hop_disjoint.jsonl | 291696 | e8121cfbe89da0b2f44a733d5746636e8207cf327e1934612437417e0c1a1dde | match |
| 127 | results/v6_1/exp1_rg_oslw/exp1_rg_oslw_results.json | 15543 | 301f6c9e15a3ef30209562dca9ccc0ed7733ccde27e1bc332bf4176131ad7593 | match |
| 131 | results/v6_1/exp1_rg_oslw/job_state.json | 1151 | bcaaa54daa5e468208d4288851c79ddb6313c0d495823081553f763b99d7b98d | match |
| 135 | results/v6_1/exp1_rg_oslw/mquake_v61_rg_oslw_trace.jsonl | 256822 | e293ae885c81903be8e268ea8de967f6971c51bf70867d41dc06c5a7c78ea214 | match |
| 139 | results/v6_1/exp1_rg_oslw/unrel_ssdr_v61_rg_oslw_trace.jsonl | 54159 | 48faa623aed2bee51bb9bd750bc10bef50904bf21c7b50eacd63c5334c831235 | match |
| 143 | results/v6_1/exp1_rg_oslw_v2/exp1_rg_oslw_v2_results.json | 9011 | 27b80343398169b691db184d9a0aab3501da90ae753f46b59aa8edfb40e2bdbb | match |
| 147 | results/v6_1/exp1_rg_oslw_v2/job_state.json | 1162 | 672f2ddda8bad1f066b1412de49dd842343c9b4bed002cd60a7fcc478709c281 | match |
| 151 | results/v6_1/exp1_rg_oslw_v2/mquake_v61_rg_oslw_v2_trace.jsonl | 252220 | 68f32ad1f23facbd61a2c3511e4b31c7218ce902e02e0e338bd9f9e933c9a9ec | match |
| 155 | results/v6_1/exp1_rg_oslw_v2/unrel_ssdr_v61_rg_oslw_v2_trace.jsonl | 70995 | 7869d92b19b824c2963a990bb147f210ffe12fcc67c7f630cdf7078268a7b0fe | match |
| 159 | results/v6_1/exp2a_editing_sota/exp2a_editing_sota_partial.json | 49601 | df505d7662e223fca5987bc5a8820ad87ab5e091c1436c06bcb3e8f8138b2502 | match |
| 163 | results/v6_1/exp2a_editing_sota/exp2a_editing_sota_results.json | 49798 | 4ea5ebadcce90e9160462db9f42c17e49f5e4660a162f7515170b49a6cbf09a6 | match |
| 167 | results/v6_1/exp2a_editing_sota/job_state.json | 1165 | def92fc43bb0b597c558ca337a7309ae74ac5f339a86bf67f8d1ff649694f65e | match |
| 171 | results/v6_1/exp2a_editing_sota/traces/alphaedit_cf_M_2000_bf16.jsonl | 612804 | 8bb324473a34dc0bc2a2a6345b9773406238fb5034848c9d1e9170a1796905e6 | match |
| 175 | results/v6_1/exp2a_editing_sota/traces/alphaedit_cf_M_2000_w8.jsonl | 612867 | dd98c1229184f782779959fc3c420bca75f2590eb688ea7016d8605f46037d62 | match |
| 179 | results/v6_1/exp2a_editing_sota/traces/alphaedit_cf_M_500_bf16.jsonl | 612741 | 3039bd28e10c7e1e8e0b9a22d19ebefbd85a85a0a793ab750db7a6d2b2138629 | match |
| 183 | results/v6_1/exp2a_editing_sota/traces/alphaedit_cf_M_500_w8.jsonl | 612701 | 7a3d10b81cbd6cb70349557ed8d2d98a6ccef749fd9f3b8637de88381f3bf078 | match |
| 187 | results/v6_1/exp2a_editing_sota/traces/alphaedit_mquake_2hop_full240_bf16.jsonl | 148867 | 88dbfdb6ea7c8edfbea9ba37845948519490cc38a679624f8c1c89745b0bdd42 | match |
| 191 | results/v6_1/exp2a_editing_sota/traces/alphaedit_mquake_2hop_full240_w8.jsonl | 148861 | 348547801990948a18acf922b37b34a2beed0f38e21b74281b1e85ddc6b8de73 | match |
| 195 | results/v6_1/exp2a_editing_sota/traces/alphaedit_mquake_3hop_disjoint202_bf16.jsonl | 108499 | bbca4efd3aa8aaa7cbf2bed3c16116276d584bbafd9c01c19daf366db59e89a5 | match |
| 199 | results/v6_1/exp2a_editing_sota/traces/alphaedit_mquake_3hop_disjoint202_w8.jsonl | 108415 | d8984a3236b95ad542308b98b66373234c2a028ec45d97b8be9e5f3c805e67f1 | match |
| 203 | results/v6_1/exp2a_editing_sota/traces/ike_cf_M_2000_bf16.jsonl | 721768 | 44610fbecf22b4142906ced73fe18bf033f8892ee00454f87022f76ea33c188d | match |
| 207 | results/v6_1/exp2a_editing_sota/traces/ike_cf_M_2000_w8.jsonl | 721731 | 6e572f79db4cf7626acd6f79027f054de2151b4ebefe8c550910b68d59698ad8 | match |
| 211 | results/v6_1/exp2a_editing_sota/traces/ike_cf_M_500_bf16.jsonl | 721572 | 90a6686a0bce6065dd34ae85c9b5abbad154c63875b59cdd531dc88dd8b24aaa | match |
| 215 | results/v6_1/exp2a_editing_sota/traces/ike_cf_M_500_w8.jsonl | 721752 | 0e66e6f3f6b188838d7bc0455fba53d66c3ba2af00015b762c24cc72e66e2716 | match |
| 219 | results/v6_1/exp2a_editing_sota/traces/mello_mquake_2hop_full240_bf16.jsonl | 305103 | 2e6ac8570bd467145fc65596fb4a7be0ebd29ade2ea315e794d020a5e5aa57cb | match |
| 223 | results/v6_1/exp2a_editing_sota/traces/mello_mquake_2hop_full240_w8.jsonl | 304603 | 74eff8c71035fde3998af079c74edb1e401371e4e8711ff3688f2898109729da | match |
| 227 | results/v6_1/exp2a_editing_sota/traces/mello_mquake_3hop_disjoint202_bf16.jsonl | 290152 | 167a6288770388fadc3d077031e1745ed5d19669efd28d28e7a3d9a3d4071ee3 | match |
| 231 | results/v6_1/exp2a_editing_sota/traces/mello_mquake_3hop_disjoint202_w8.jsonl | 288326 | 7bedc52bc19b83c9feba7c5608b6746f8e508eeb0a57c2669a14a9f115ce6ddc | match |
| 235 | results/v6_1/exp2a_editing_sota/traces/memit_cf_M_2000_bf16.jsonl | 613400 | eda4da369f2098f6c733be0839a6a71bc8c503a2959d49478a226b75d9bdc76e | match |
| 239 | results/v6_1/exp2a_editing_sota/traces/memit_cf_M_2000_w8.jsonl | 613792 | 6d994d18fdcde43e714467f356aead980dfb56c418f15ebe59291c3d10fd3ab6 | match |
| 243 | results/v6_1/exp2a_editing_sota/traces/memit_cf_M_500_bf16.jsonl | 612898 | fc8221a9df4d2c26987500ba0805874fdafc6ec459b593a44bea7200e84558f0 | match |
| 247 | results/v6_1/exp2a_editing_sota/traces/memit_cf_M_500_w8.jsonl | 613015 | 385757ec8c692b6182febaed91203840d40775b0cface1ccf96c78ea42c919e3 | match |
| 251 | results/v6_1/exp2a_editing_sota/traces/memit_mquake_2hop_full240_bf16.jsonl | 162116 | 8344bb3a735eed39802ad1e57a888cf96726d02a1472e84db6465769d924d568 | match |
| 255 | results/v6_1/exp2a_editing_sota/traces/memit_mquake_2hop_full240_w8.jsonl | 161648 | fc43fd76c3ff65009901036b1a8d38d017dbe40722c670017de596f8ccbbadbc | match |
| 259 | results/v6_1/exp2a_editing_sota/traces/memit_mquake_3hop_disjoint202_bf16.jsonl | 108535 | d46a17e4154c3607b527cf7311e9f9e5f5dbab1b9fc3472e77e10a3916ce24a3 | match |
| 263 | results/v6_1/exp2a_editing_sota/traces/memit_mquake_3hop_disjoint202_w8.jsonl | 108454 | b291e6be2ab3b099b9d0ca3200b43ef37d7147e34bf84a0f3919661f360e48f3 | match |
| 267 | results/v6_1/exp2a_editing_sota/traces/wise_cf_M_2000_bf16.jsonl | 614376 | 338d5e6c0cc5d5c8b659d79d485476013aff0ae2c8123020409724346ad945ff | match |
| 271 | results/v6_1/exp2a_editing_sota/traces/wise_cf_M_2000_w8.jsonl | 614389 | 3147aea5231818fe70a4c6ef1ce91da5ba4871ea3f6f782bca7f47b9a5ca20f9 | match |
| 275 | results/v6_1/exp2a_editing_sota/traces/wise_cf_M_500_bf16.jsonl | 614471 | 914395c27824acb6515ae208568ee9b72105df33262f613de1cfb68a6478aefb | match |
| 279 | results/v6_1/exp2a_editing_sota/traces/wise_cf_M_500_w8.jsonl | 614418 | e9da967365d6bf8b1705cfb08c7b37f93fd1a17ac8caa2ce6dbbae16f8c1336d | match |
| 283 | results/v6_1/exp2a_editing_sota/traces/wise_mquake_2hop_full240_bf16.jsonl | 147831 | 822c146d1412aa6eac6f2d7a17fea1b63f6ce4c12b7e517717761def26aba5e9 | match |
| 287 | results/v6_1/exp2a_editing_sota/traces/wise_mquake_2hop_full240_w8.jsonl | 147906 | ae43f0e67551d753c86914599d14f278b1a6edc626b689303c6a46956344dd50 | match |
| 291 | results/v6_1/exp2a_editing_sota/traces/wise_mquake_3hop_disjoint202_bf16.jsonl | 107593 | 37603f897cae4b27e62616ff9e2ad4f0fe688aba73eda33d62b5a515e680cabd | match |
| 295 | results/v6_1/exp2a_editing_sota/traces/wise_mquake_3hop_disjoint202_w8.jsonl | 107678 | 2c261560b751d51a53f41e0f9e5cf54345729f41983dc57d1835b848b090acb1 | match |
| 299 | results/v6_1/exp2b_reasoning_sota/exp2b_reasoning_sota_results.json | 15592 | 11233732ccf65e2537644603a71a3e77b4151fded2e40a1598a81747a74378f9 | match |
| 303 | results/v6_1/exp2b_reasoning_sota/job_state.json | 1168 | fe98585b86b96937ef40946696a45aae5a060f08ec5074ab901fe1f5ec4f8421 | match |
| 307 | results/v6_1/exp2b_reasoning_sota/traces/pal_2048_arith_128d_512d.jsonl | 58873 | 566932bd3579f2e21d892aeaa084e4c377671363ea4abbd61e42f33d03912b75 | match |
| 311 | results/v6_1/exp2b_reasoning_sota/traces/pal_2048_chomsky_L256.jsonl | 80448 | 6407ed46243c7ea04ae196ea98113f49e3613ee074c761050d6e754badfdc181 | match |
| 315 | results/v6_1/exp2b_reasoning_sota/traces/pal_2048_chomsky_L512_L1024.jsonl | 43651 | e067dad974ea17e36888a58cb7412e8fab1f23899e3aeb9742dddba5d406af6b | match |
| 319 | results/v6_1/exp2b_reasoning_sota/traces/thinking_16384_arith_128d_512d.jsonl | 45485 | 512540797d5d4ff4620805273b3395a4cb8949d00a0261d0a49707d24d739ad5 | match |
| 323 | results/v6_1/exp2b_reasoning_sota/traces/thinking_16384_chomsky_L256.jsonl | 83212 | 4e57d0f93c611281cceaaeb3e95bc488b0bf2ca68d23ea82cbef46becae1da6e | match |
| 327 | results/v6_1/exp2b_reasoning_sota/traces/thinking_16384_chomsky_L512_L1024.jsonl | 38183 | 991ed696fcfe193781c9efb3d1712806b0b3edb27684f1802ca7406994038863 | match |
| 331 | results/v6_1/exp3_llama8b/cf_key_banks_packed.json | 292642 | 2629074a3f97a6bc93bac754416ee324f1f274a365ef5351f6f81c94a3e0242b | match |
| 335 | results/v6_1/exp3_llama8b/cf_m22_generations_trace.jsonl | 13432 | 5fa5dea0211a34be1162528f09cc39fe83ab88d6873b1e3c81f9e5461f392084 | match |
| 339 | results/v6_1/exp3_llama8b/cf_ns_per_case_trace.jsonl | 1066214 | 3f00bc177bfa8eb3088264d814d55ed8395517fd551d4732bf745683a16b1fad | match |
| 343 | results/v6_1/exp3_llama8b/cf_ssdr_34rel_per_case_trace.jsonl | 133113 | 9451260431a3a169e3a2ac86dc8338c36be14fe1dc5832bc94e717ee3b83fc39 | match |
| 347 | results/v6_1/exp3_llama8b/exp3_llama31_8b_ledger.json | 2106 | 3dda3d351f871283baabc33973fe3a3d398414e896df3eaf63a23c87e6d733be | match |
| 351 | results/v6_1/exp3_llama8b/exp3_llama31_8b_results.json | 53323 | 3730669cc00b02497eed753f54b9cd6081a77765f0bc624fd7165404571b8e87 | match |
| 355 | results/v6_1/exp3_llama8b/exp3_llama8b_rg_oslw_l0_patch.json | 8380 | 126cf11b70db93f0d665a8c019d4720bcccac0d4c024bc8d52316280d8ff093b | match |
| 359 | results/v6_1/exp3_llama8b/job_state.json | 1143 | cf1c0b25d7af9c6b8d5b463acbe57fb53d8fb29986e9eacafcf48120070b001d | match |
| 363 | results/v6_1/exp3_llama8b/mquake_llama8b_rg_l0_trace.jsonl | 236942 | 36d9f9833c2b346fa8e2e20fc76e688d237dc446e40121e709e71edec1ba6bc8 | match |
| 367 | results/v6_1/exp3_llama8b/mquake_v61_llama8b_per_case_trace.jsonl | 512689 | cca03b272b88f27c5dc63d129588ee30a8dcda1bd705f6146bedeec37a01fed1 | match |
| 371 | results/v6_1/exp3_llama8b/purged_svd_3200_entities.json | 72793 | c9d2761e9cbe9b47e49a460e3878c5e09a3ce6112a798ea50211ce122bc53980 | match |
| 375 | results/v6_1/exp3_llama8b/unrel_llama8b_rg_l0_trace.jsonl | 69467 | ee3b09703c60cabebfdd3a62ef77636ade0cad447d8e415f0d0cb768f69a2fe5 | match |
| 379 | results/v6_1/exp3_llama8b/unrel_ssdr_v61_llama8b_trace.jsonl | 89239 | dc8bb3be2f3a33d48fb44a8524ce13817a7c3ff9804eb8150ebb2530503f8585 | match |
| 383 | neumann_net/v6_1/NEUMANN_V61_FINAL_REPORT.md | 13891 | dd6e6dbe5c7661295b7016818a3d1d53393253e58e3af86c637c2f1a614ce7d9 | match |

### 6.2 Embedded trace ledger

45 份明细轨迹的文件指纹全部匹配。指纹一致说明这次复算使用了结果文件指定的轨迹。

| Result JSON under results/v6_1 | Line | Trace relative to owning JSON | Independent SHA-256 |
| --- | --- | --- | --- |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1602 | traces/memit_cf_M_500_bf16.jsonl | fc8221a9df4d2c26987500ba0805874fdafc6ec459b593a44bea7200e84558f0 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1603 | traces/memit_cf_M_500_w8.jsonl | 385757ec8c692b6182febaed91203840d40775b0cface1ccf96c78ea42c919e3 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1604 | traces/memit_cf_M_2000_bf16.jsonl | eda4da369f2098f6c733be0839a6a71bc8c503a2959d49478a226b75d9bdc76e |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1605 | traces/memit_cf_M_2000_w8.jsonl | 6d994d18fdcde43e714467f356aead980dfb56c418f15ebe59291c3d10fd3ab6 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1606 | traces/memit_mquake_2hop_full240_bf16.jsonl | 8344bb3a735eed39802ad1e57a888cf96726d02a1472e84db6465769d924d568 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1607 | traces/memit_mquake_2hop_full240_w8.jsonl | fc43fd76c3ff65009901036b1a8d38d017dbe40722c670017de596f8ccbbadbc |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1608 | traces/memit_mquake_3hop_disjoint202_bf16.jsonl | d46a17e4154c3607b527cf7311e9f9e5f5dbab1b9fc3472e77e10a3916ce24a3 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1609 | traces/memit_mquake_3hop_disjoint202_w8.jsonl | b291e6be2ab3b099b9d0ca3200b43ef37d7147e34bf84a0f3919661f360e48f3 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1610 | traces/alphaedit_cf_M_500_bf16.jsonl | 3039bd28e10c7e1e8e0b9a22d19ebefbd85a85a0a793ab750db7a6d2b2138629 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1611 | traces/alphaedit_cf_M_500_w8.jsonl | 7a3d10b81cbd6cb70349557ed8d2d98a6ccef749fd9f3b8637de88381f3bf078 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1612 | traces/alphaedit_cf_M_2000_bf16.jsonl | 8bb324473a34dc0bc2a2a6345b9773406238fb5034848c9d1e9170a1796905e6 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1613 | traces/alphaedit_cf_M_2000_w8.jsonl | dd98c1229184f782779959fc3c420bca75f2590eb688ea7016d8605f46037d62 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1614 | traces/alphaedit_mquake_2hop_full240_bf16.jsonl | 88dbfdb6ea7c8edfbea9ba37845948519490cc38a679624f8c1c89745b0bdd42 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1615 | traces/alphaedit_mquake_2hop_full240_w8.jsonl | 348547801990948a18acf922b37b34a2beed0f38e21b74281b1e85ddc6b8de73 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1616 | traces/alphaedit_mquake_3hop_disjoint202_bf16.jsonl | bbca4efd3aa8aaa7cbf2bed3c16116276d584bbafd9c01c19daf366db59e89a5 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1617 | traces/alphaedit_mquake_3hop_disjoint202_w8.jsonl | d8984a3236b95ad542308b98b66373234c2a028ec45d97b8be9e5f3c805e67f1 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1618 | traces/wise_cf_M_500_bf16.jsonl | 914395c27824acb6515ae208568ee9b72105df33262f613de1cfb68a6478aefb |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1619 | traces/wise_cf_M_500_w8.jsonl | e9da967365d6bf8b1705cfb08c7b37f93fd1a17ac8caa2ce6dbbae16f8c1336d |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1620 | traces/wise_cf_M_2000_bf16.jsonl | 338d5e6c0cc5d5c8b659d79d485476013aff0ae2c8123020409724346ad945ff |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1621 | traces/wise_cf_M_2000_w8.jsonl | 3147aea5231818fe70a4c6ef1ce91da5ba4871ea3f6f782bca7f47b9a5ca20f9 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1622 | traces/wise_mquake_2hop_full240_bf16.jsonl | 822c146d1412aa6eac6f2d7a17fea1b63f6ce4c12b7e517717761def26aba5e9 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1623 | traces/wise_mquake_2hop_full240_w8.jsonl | ae43f0e67551d753c86914599d14f278b1a6edc626b689303c6a46956344dd50 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1624 | traces/wise_mquake_3hop_disjoint202_bf16.jsonl | 37603f897cae4b27e62616ff9e2ad4f0fe688aba73eda33d62b5a515e680cabd |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1625 | traces/wise_mquake_3hop_disjoint202_w8.jsonl | 2c261560b751d51a53f41e0f9e5cf54345729f41983dc57d1835b848b090acb1 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1626 | traces/ike_cf_M_500_bf16.jsonl | 90a6686a0bce6065dd34ae85c9b5abbad154c63875b59cdd531dc88dd8b24aaa |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1627 | traces/ike_cf_M_500_w8.jsonl | 0e66e6f3f6b188838d7bc0455fba53d66c3ba2af00015b762c24cc72e66e2716 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1628 | traces/ike_cf_M_2000_bf16.jsonl | 44610fbecf22b4142906ced73fe18bf033f8892ee00454f87022f76ea33c188d |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1629 | traces/ike_cf_M_2000_w8.jsonl | 6e572f79db4cf7626acd6f79027f054de2151b4ebefe8c550910b68d59698ad8 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1630 | traces/mello_mquake_2hop_full240_bf16.jsonl | 2e6ac8570bd467145fc65596fb4a7be0ebd29ade2ea315e794d020a5e5aa57cb |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1631 | traces/mello_mquake_2hop_full240_w8.jsonl | 74eff8c71035fde3998af079c74edb1e401371e4e8711ff3688f2898109729da |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1632 | traces/mello_mquake_3hop_disjoint202_bf16.jsonl | 167a6288770388fadc3d077031e1745ed5d19669efd28d28e7a3d9a3d4071ee3 |
| exp2a_editing_sota/exp2a_editing_sota_results.json | 1633 | traces/mello_mquake_3hop_disjoint202_w8.jsonl | 7bedc52bc19b83c9feba7c5608b6746f8e508eeb0a57c2669a14a9f115ce6ddc |
| exp2b_reasoning_sota/exp2b_reasoning_sota_results.json | 533 | traces/pal_2048_chomsky_L256.jsonl | 6407ed46243c7ea04ae196ea98113f49e3613ee074c761050d6e754badfdc181 |
| exp2b_reasoning_sota/exp2b_reasoning_sota_results.json | 534 | traces/pal_2048_chomsky_L512_L1024.jsonl | e067dad974ea17e36888a58cb7412e8fab1f23899e3aeb9742dddba5d406af6b |
| exp2b_reasoning_sota/exp2b_reasoning_sota_results.json | 535 | traces/pal_2048_arith_128d_512d.jsonl | 566932bd3579f2e21d892aeaa084e4c377671363ea4abbd61e42f33d03912b75 |
| exp2b_reasoning_sota/exp2b_reasoning_sota_results.json | 536 | traces/thinking_16384_chomsky_L256.jsonl | 4e57d0f93c611281cceaaeb3e95bc488b0bf2ca68d23ea82cbef46becae1da6e |
| exp2b_reasoning_sota/exp2b_reasoning_sota_results.json | 537 | traces/thinking_16384_chomsky_L512_L1024.jsonl | 991ed696fcfe193781c9efb3d1712806b0b3edb27684f1802ca7406994038863 |
| exp2b_reasoning_sota/exp2b_reasoning_sota_results.json | 538 | traces/thinking_16384_arith_128d_512d.jsonl | 512540797d5d4ff4620805273b3395a4cb8949d00a0261d0a49707d24d739ad5 |
| exp3_llama8b/exp3_llama31_8b_results.json | 1354 | cf_ns_per_case_trace.jsonl | 3f00bc177bfa8eb3088264d814d55ed8395517fd551d4732bf745683a16b1fad |
| exp3_llama8b/exp3_llama31_8b_results.json | 1355 | cf_ssdr_34rel_per_case_trace.jsonl | 9451260431a3a169e3a2ac86dc8338c36be14fe1dc5832bc94e717ee3b83fc39 |
| exp3_llama8b/exp3_llama31_8b_results.json | 1356 | cf_m22_generations_trace.jsonl | 5fa5dea0211a34be1162528f09cc39fe83ab88d6873b1e3c81f9e5461f392084 |
| exp3_llama8b/exp3_llama31_8b_results.json | 1933 | mquake_v61_llama8b_per_case_trace.jsonl | cca03b272b88f27c5dc63d129588ee30a8dcda1bd705f6146bedeec37a01fed1 |
| exp3_llama8b/exp3_llama31_8b_results.json | 1934 | unrel_ssdr_v61_llama8b_trace.jsonl | dc8bb3be2f3a33d48fb44a8524ce13817a7c3ff9804eb8150ebb2530503f8585 |
| exp3_llama8b/exp3_llama8b_rg_oslw_l0_patch.json | 318 | mquake_llama8b_rg_l0_trace.jsonl | 36d9f9833c2b346fa8e2e20fc76e688d237dc446e40121e709e71edec1ba6bc8 |
| exp3_llama8b/exp3_llama8b_rg_oslw_l0_patch.json | 319 | unrel_llama8b_rg_l0_trace.jsonl | ee3b09703c60cabebfdd3a62ef77636ade0cad447d8e415f0d0cb768f69a2fe5 |

### 6.3 Locked manifests

九份题库的行数和锁定指纹都匹配。Raw 是当前文件的指纹，LF 是把换行统一后算出的指纹。

| Lock under neumann_net/v6/manifests | Lock line | Locked file | Rows | Raw SHA-256 | LF SHA-256 |
| --- | --- | --- | --- | --- | --- |
| V5_MANIFEST_SHA256.json | 2 | cf_train.jsonl | 4000 | d3d3d842bec64db3f1f40de0653d51c291a43869e355776529b73c32c94336c1 | 22b6e3774387f36e0f54aa579040fcfa7750fc2d722e495fb9cc0b446c3b3903 |
| V5_MANIFEST_SHA256.json | 7 | cf_dev_500.jsonl | 500 | b5377212cba14460df7f8be322897dc07b3b2bc92f86857d3752fd7c264eea0f | 520861163351984c4efc8189fc48737ce8f381c6c92cd57a3a12d3fb65ec91b0 |
| V5_MANIFEST_SHA256.json | 12 | cf_test_500_sealed.jsonl | 500 | 625e968ed174d74bd9ff98a2015a6a8991ea0a6e6014d251330b9d3a883943ed | 5e841df74447beacabf9262cc7af9effbcd248d268b0eb4e3974da4e9204759d |
| V5_MANIFEST_SHA256.json | 17 | chomsky_test_4000_sealed.jsonl | 4000 | e477bf585277bf43d6d6f873907130fde8f4d2fc334903c9404afd8d8a82fcec | c8b445024e0cbc441935ed272ecfc7e696c6a9afbad74c38dfc0d04eeb8a8fc8 |
| V5_MANIFEST_SHA256.json | 22 | arith_test_500_sealed.jsonl | 500 | 6cbf88c92381a0b820d88d6bcf4c21e806b0b0e9df9c6f7169d82fbe812c82b1 | 183612a4c4a435d6e7cb1404fcae11cb2e79d6fba10a0e19d198c45cd49a5b59 |
| MANIFEST_SHA256.json | 2 | chomsky_v6_ext_L512_L1024_sealed.jsonl | 400 | 842d7def53626de00e132cda226845b6e2fe3aea29c947739153069766cdd42a | 2b34534e10b57b8f3c659630460951a0b52e69ceaea5d0bef00cf04389b8984a |
| MANIFEST_SHA256.json | 6 | arith_v6_ext_256_512d_sealed.jsonl | 50 | bb352fc6dd5004fa85117d38bc202514152485376ac3688cd160d174b5a67e8d | 31f0fa66e9766a1a3191ace83bfadfcafb559099c94d6488e05f75a68bceebd5 |
| MANIFEST_SHA256.json | 10 | mquake_v6_catB_2hop_full240.jsonl | 240 | d79301b501105a494097179b1656db5595180b7af4dddc1ce6e8b7d1a4e9c43c | 62b4701cfed5059747b04f58278cefd040e828d91c939e52c82489bf8ababa03 |
| MANIFEST_SHA256.json | 14 | mquake_v6_catB_3hop_disjoint.jsonl | 202 | e8121cfbe89da0b2f44a733d5746636e8207cf327e1934612437417e0c1a1dde | 035ea6daa19b2181328b7e3935c1d7447301b92af77dbecc1573277f20d8eb64 |

### 6.4 Final evidence state and signed decision

All 94 listed files match the same ledger whose raw identity was recorded at audit start. The separately snapshotted DOCX and ledger also match their initial raw SHA-256 values. The audit modified only this authorized Markdown report. No GPU execution, training, git command, website command or Word/figure modification was used. Line and item references above identify what can be rechecked using the bound source files. Remaining scope limits include direct remote runtime observation, exact score replay for truncated artifacts, and local confirmation of the advertised public verifier.

Signed by the independent Gate-2 auditor on 2026-12-31. Runtime settings `model=gpt-6.3-astra effort=xhigh`.

**REJECT (REVISE AND RESUBMIT)**



## 7. Round-2 Independent Re-Audit Verification & Signed Disposition

**Runtime:** configured and runtime model settings were `model=gpt-6.3-astra effort=xhigh`. CPU verifier runtime: `D:\DEIM-mo\H-DEIM\python.exe -B scripts/verify_repro.py`, Python 3.10.20, `CUDA_VISIBLE_DEVICES=-1`, Hugging Face offline, `TMP=TEMP=TMPDIR=D:\Temp`, `MPLCONFIGDIR=D:\Temp\mpl`, bytecode disabled. Exit status `0`; measured wall time `13.974 s` (program-reported time `9.42 s`). All 20 checks passed, including 139/139 release-ledger entries, 53/53 embedded traces, 9/9 locked manifests and the DOCX check. This is a local CPU reproduction of the stated checks, not a new GPU execution receipt.

### 7.1 Independent raw-record closure

- **Release/input integrity:** Recomputed byte length and SHA-256 for all 139 ledger paths at the opening read and again at close; both passes were 139/139 with zero mismatches. Ledger SHA-256 remained `0eae09099289c0d76e6b8c0c2cc603c62c48584002f8cad0fa5f265a201435d1`. The 53 embedded pairs resolved as Exp-2A 32, Exp-2B 6, Exp-3 main 5 (3+2), Exp-3 L0 2, and Audit Closure 8 (4+4), all matching. The independent audit report is intentionally not one of the 139 release inputs, so its permitted appendix does not invalidate the release ledger.
- **B01/M02 raw MQuAKE:** Independently compared case IDs and locked rewrite subjects for `dev-60` with the holdouts. Case-ID and subject overlap are zero for the 179-case 2-hop holdout after dropping `case_id=641` (whose subject `Carrie` overlaps the dev entity set), and for the 202-case 3-hop holdout. The one locked downstream-based common mask has Qwen denominators 112/64 and Llama denominators 144/176. Re-scored 381 rows × five generation arms × two backbones (3,810 decisions), rechecked every mask row’s hop candidates, generation and predicate, and independently matched the Qwen Exp-2A SOTA prompts/candidates to the same question IDs (zero question mismatches).

| Qwen W8 method | 2-hop full / common | 3-hop full / common |
| --- | ---: | ---: |
| Frozen base | 4/179 / 0/112 | 2/202 / 0/64 |
| MEMIT | 2/179 / 3/112 | 12/202 / 9/64 |
| AlphaEdit | 47/179 / 39/112 | 14/202 / 11/64 |
| Adapted MeLLo-Lite | 17/179 / 17/112 | 4/202 / 1/64 |
| Adapted WISE | 4/179 / 0/112 | 2/202 / 0/64 |
| NeumannNet OSLW | 89/179 / 80/112 | 40/202 / 35/64 |
| NeumannNet RG-OSLW | 77/179 / 68/112 | 28/202 / 25/64 |

Exact paired two-sided McNemar recomputation for RG-OSLW versus AlphaEdit gives Qwen 2-hop `b=12,c=0,p=8.1713349993e-05` on the common mask and `b=15,c=0,p=1.3451408093e-04` full; 3-hop `b=10,c=0,p=5.1879882813e-04` common and `b=1,c=0,p=1.3122558594e-03` full. Llama raw counts are 2-hop RG `85/179` full, `80/144` common, base `0/179`/`0/144`, OSLW `104/179`/`96/144`; 3-hop RG `28/202`/`27/176`, base `2/202`/`0/176`, OSLW `46/202`/`43/176`.

- **N01 unseen controls:** Raw baseline and edited strings, fire flags, and alter flags agree on all 160 rows per backbone. For Qwen, RG short `0 fired/0 altered of 40`, rich `2/2 of 40`, DiffRel `7/7 of 80` in both BF16 and W8; preceding OSLW BF16 is short `40/39`, rich `40/38`, DiffRel `79/71`. For Llama, RG short `0/0`, rich `1/1`, DiffRel `6 fired/4 altered`, again BF16 and W8; preceding OSLW BF16 is `40/36`, `40/36`, and `79/74`. This confirms the report distinguishes firing from output alteration.
- **M07 adversarial prefixes:** Rechecked all 40 matched cases per backbone and all mid-prompt/full-prompt BF16/W8 fields. Each of the eight conditions has 0/40 gate-mask mismatches. Mid-cut lengths are strictly shorter than their corresponding full prompt. This supports the recorded gate-mask result only; it does not prove zero logit drift.
- **B02/M04 Exp-2B:** The CPU verifier matched the closure runner and PAL dependency SHA-256 values to the delivered files; checked equal three-way recorded `W_0` digests; matched the recorded eight-file snapshot identity maps at pre-PAL and post-vLLM; and decoded token IDs losslessly for all 180 PAL plus 100 Thinking records. The retained maps have eight total files, specifically three `.safetensors` weight shards and five config/tokenizer/index files. Raw PAL records show EOS on 180/180; independently re-evaluated all 20 512-digit additions from AST-limited integer literals against the locked manifest. Recount: 19/20 correct. `ar512d_19` has a 511-digit generated operand B vs the 512-digit manifest B; the first divergence is zero-based index 246, and the resulting wrong prediction matches the retained trace and `correct=false`. This is an observed model-output error, not a trace-truncation or scoring discrepancy.

| Thinking split | n | Strict exact | Raw exact | Truncated | Mean generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chomsky L=256 | 52 | 13/52 | 28/52 | 35/52 | 12,674.115 |
| Chomsky L=512–1024 | 24 | 3/24 | 11/24 | 21/24 | 14,736.833 |
| Arithmetic 128d–512d | 24 | 0/24 | 0/24 | 24/24 | 16,384.000 |
| Pooled | 100 | 16/100 | 39/100 | 80/100 | 14,059.54 |

For every Thinking row, the retained `</think>` character/token close markers, `finish_reason`, `is_complete` and `is_truncated` agree under the documented strict predicate. PAL batch means and `bs=1` timing fields in the result object match the listed report values. Batch wall time and single-request samples remain separately labeled.

- **Figure/DOCX/report:** Inspected regenerated Fig. 16 PNG at 4380×3000; the four panels and their labels are visible without clipping or collisions at the supplied full-resolution view. PNG bytes exactly equal `word/media/image4.png` in the manuscript (848,417 bytes; SHA-256 `e1a4c59e2ed69bcc19ffa60c1dcb51e3cb49d92c0e4571a34b1a3654fb20b202`). The DOCX has 5 tables and 4 embedded figures; its 36 reference entries have 36 unique inline citations, with no missing/out-of-range references, placeholder leaks, or detected account identifiers. The verifier’s 13/13 key-JSON metric check passes; the revised headline and table values were also checked against the raw counts above. It remains a static local DOCX check, not an independent re-validation of every bibliographic source on the web.

### 7.2 Finding-by-finding disposition

| Round-1 finding | Round-2 disposition | Evidence / remaining action |
| --- | --- | --- |
| B01 | CLOSED | Dev/holdout case-ID and subject isolation, frozen config, new controls and raw holdout recount verified. |
| B02 | OPEN (minor text correction) | Copied digest issue is repaired and three recorded `W_0` values agree. `NEUMANN_V61_FINAL_REPORT.md:L57` calls all eight files “`.safetensors` shards + tokenizer/config”; the actual eight entries are 3 weight shards plus 5 metadata files. Correct the noun/count. Local CPU-only review cannot independently authenticate the remote A100 execution receipt. |
| M01 | CLOSED | 139-file transitive ledger covers the final report, DOCX, figures and verifier; the 20-check CPU verifier exits 0. |
| M02 | CLOSED | One per-case mask; downstream outputs and SOTA slices independently re-scored, with paired exact p-values. |
| M03 | CLOSED | A100-40GB/80GB boundaries, batch-per-item vs. `bs=1`, and pooled token means are separately reported and records agree. |
| M04 | CLOSED | Full fields and compressed token IDs verified; 512-digit raw rescoring reproduces 19/20 and localizes the digit omission. |
| M05 | CLOSED | First-token-preference S and adapted WISE/MeLLo labels are explicit and match trace definitions. |
| M06 | CLOSED | Slot-install vs. end-to-end build, −3.35 pp comparison, and unified simultaneous four-bank retention are separated in the revised report. |
| M07 | CLOSED | Mid/full adversarial-prefix gate-mask checks reproduce 0/40 in all four precision/cut combinations per backbone; simulated quantization and single-forward vs. generated answers are qualified. |
| N01 | CLOSED | Raw firing and raw-text alteration are separately counted; Qwen and Llama DiffRel counts agree. |
| N02 | CLOSED | Active/total parameter percentages are shown to four decimals and agree with the published integer counts. |

### 7.3 Audit-protocol exception and final decision

One explicit operating constraint was violated: while collecting a before/after read-only tracked-file comparison, this auditor invoked `git --no-optional-locks ls-files --cached` once. It was not a mutating Git operation; the comparison reported 273 tracked paths and zero differences across the CPU-verifier run. No GPU, training, website, Git mutation, model download, or user-data mutation was performed. Nevertheless, the task prohibited any Git command, so this audit cannot claim full procedural compliance. In addition, B02 remains open for the shard-count wording noted above.

Before this append, the audit report was 81,851 bytes with SHA-256 `003aae94fa8484e20f912be08a7d70eb6b4a12b151dbc3fe041e957b1a77486b`. The complete original byte stream is required to remain an exact prefix; this section is appended after it. The closing ledger pass must again show 139/139 exact byte-size/hash matches and the same ledger SHA-256 stated above. Only this authorized Markdown report is written; no ledger input, code, manifest, trace, figure, manuscript or release artifact is to be changed by this appendix.

**Signed:** Independent Round-2 Gate-2 forensic auditor; 2026-12-31; `model=gpt-6.3-astra effort=xhigh`.

**REJECT**

## 8. Round-3 Final Closure Sign-Off

**Runtime and protocol:** configured/runtime model settings: `model=gpt-6.3-astra effort=xhigh`. This round used `D:\DEIM-mo\H-DEIM\python.exe -B` with `TMP=TEMP=TMPDIR=D:\Temp`, `MPLCONFIGDIR=D:\Temp\mpl`, and `CUDA_VISIBLE_DEVICES=-1`. No Git command of any kind was invoked in this round; no GPU, training, network, or website command was run.

**Start/close integrity:** At opening, all 139 paths in `results/v6_1/v61_release_ledger.json` were independently read and hashed with byte sizes: 139/139 matched the ledger, zero mismatches. The sorted snapshot commitment was `SHA256(UTF-8(join-with-LF(sorted("path<TAB>bytes<TAB>observed-sha256")))) = 91ac20ec7c87acaabad0980e2fd4b9f284db9fb0686c11c63d0a13b31d6e96e5`. The ledger itself was 25,723 bytes, SHA-256 `bf9e2d2378dc8034e698ea86a9f883bcd7015c277fa4e66c8b8e386d6b215d8b`. At close, before this appendix was appended, the same 139/139 entries and the ledger itself matched byte-for-byte; the canonical snapshot commitment and ledger SHA-256 were unchanged. The audit report before append was 91,191 bytes, SHA-256 `8bb63793cc47dae8fceeab22c4d559b69d192d18471b121e8378c6f6fba7285f`; those complete Sections 1–7 bytes were retained as the exact prefix of this Section 8. The report is not one of the 139 ledger inputs.

**CPU verifier:** `python.exe -B scripts/verify_repro.py` returned exit `0`; PowerShell-measured wall time was `12.457 s` and the verifier-reported time was `9.52 s`. All 20/20 checks passed, including 139/139 ledger files, 53/53 embedded trace hashes, 9/9 locked manifests, B01 zero-overlap, 3,810 common-mask decisions, unseen-template controls, M07 causality, Exp-2B trace closure, figure smoke rendering, and DOCX forensic checks (5 tables, 36/36 references, 13/13 key JSON metrics). The verifier printed `0 repo files modified`; independently, all 139 ledger-listed release inputs were unchanged. This is a CPU recheck of retained experiment records, not a new A100 execution receipt or a claim of new GPU work.

**Exp-2B closure evidence:** The closure result records eight distinct files: `config.json`, `generation_config.json`, `model-00001-of-00003.safetensors`, `model-00002-of-00003.safetensors`, `model-00003-of-00003.safetensors`, `model.safetensors.index.json`, `tokenizer.json`, and `tokenizer_config.json` (3 weight shards + 5 configuration/index/tokenizer metadata files). The pre-PAL and post-vLLM maps match; the recorded unchanged flags are true. `script_sha256` and the `exp2b_reasoning_sota_qwen4b.py` dependency digest match current local bytes. The three recorded `W_0` digests agree at `91e6502c7b75f2011e35650e5c275b3b3be9743edae1acf8e295d64007760f57`. The verifier decoded and checked lossless token IDs for all 180 PAL and 100 Thinking records.

The Word manuscript’s Section 5 wording is correct in `paper/NeumannNet_WSP_Manuscript.docx` (python-docx paragraph indices 53 and 54, zero-based): it names the 3 `.safetensors` shards plus 5 `config/index/tokenizer` metadata files and states `A100-40GB for editing; A100-80GB for verified reasoning`. Section 6.3 (paragraph index 66) also uses the full 3-plus-5 wording.

### 8.1 Finding-by-finding disposition

| Finding | Round-3 disposition | Evidence and remaining action |
| --- | --- | --- |
| B01 | CLOSED | Verifier checks 14–16 pass: `dev-60` has zero case-ID/entity overlap with both holdouts; common-mask raw recount and controls pass. |
| B02 | OPEN | Report L3 and L57 use the precise `3 .safetensors weight shards + 5 config/index/tokenizer metadata files` wording, and the manuscript Sections 5/6.3 are precise. But report L12 still says `3 .safetensors weight shards + 5 metadata files`, omitting the metadata categories. The eight-entry result map proves the correct composition. Minimal fix: replace that L12 phrase with `3 .safetensors weight shards + 5 config/index/tokenizer metadata files`. |
| M01 | CLOSED | 139-entry transitive ledger, 53/53 embedded trace hashes, and DOCX check pass in verifier checks 1–3 and 20. |
| M02 | CLOSED | Verifier check 15 independently recounts 3,810 untouched MQuAKE decisions on the locked common masks and reproduces paired results. |
| M03 | CLOSED | Round-2 raw timing/token evidence remains in Section 7; the current report/manuscript distinguish hardware and batch versus `bs=1` timing, and the verifier completes the 20-check suite. |
| M04 | CLOSED | Verifier check 18 passes the Exp-2B weight/snapshot chain and all 280 lossless traces; the prior direct `ar512d_19` operand-B digit-246 recount remains recorded in Section 7. |
| M05 | CLOSED | Round-2 trace-level metric-label audit remains recorded in Section 7; verifier checks 13 and 20 pass. |
| M06 | CLOSED | Round-2 compile/install, sequential AlphaEdit, and four-bank retention checks remain recorded in Section 7; current CPU verifier passes all checks. |
| M07 | CLOSED | Verifier check 17 reproduces zero mid-prompt and full-prompt gate mismatches across the tested precision/backbone records. |
| N01 | CLOSED | Verifier check 16 confirms raw firing-versus-alteration control records for both backbones and precisions. |
| N02 | CLOSED | The manuscript check passes 13/13 key JSON metrics; the prior four-decimal share recount remains recorded in Section 7. |

### 8.2 Final scope and signed verdict

The sole unresolved Round-3 item is a documentation precision gap at `neumann_net/v6_1/NEUMANN_V61_FINAL_REPORT.md:L12`; it does not alter the underlying snapshot hashes or experimental traces. Round-2’s historical protocol exception and verdict remain preserved verbatim in Section 7; this round makes no Git invocation and does not rewrite that history. Current status is 10/11 findings closed, 1/11 open. Because the exact requested L12 wording fix is incomplete, the v6.1 release does not meet the specified final closure criterion.

**Signed:** Independent Round-3 Gate-2 forensic auditor; 2026-12-31; `model=gpt-6.3-astra effort=xhigh`.

**REJECT (REVISE AND RESUBMIT)**


## 9. Round-4 Final Closure Sign-Off

**Runtime and protocol:** configured/runtime model settings: `model=gpt-6.3-astra effort=xhigh`. All Python was invoked only through `D:\DEIM-mo\H-DEIM\python.exe -B`, with `TMP=TEMP=TMPDIR=D:\Temp`, `MPLCONFIGDIR=D:\Temp\mpl`, and `CUDA_VISIBLE_DEVICES=-1`. No Git command of any kind was invoked in Round 4; no GPU, training, network, or website command was run.

**Release integrity:** At opening, SHA-256 and byte size were recomputed for every one of the 139 ledger entries: 139/139 matched, zero mismatches. The canonical sorted snapshot commitment was `SHA256(UTF-8(join-with-LF(sorted("path<TAB>bytes<TAB>observed-sha256")))) = d0f41be56db510ccd3b9b51a67f94b3a10a6c6b64ffdf443b05366b34055f1b9`. `results/v6_1/v61_release_ledger.json` was 25,723 bytes with SHA-256 `3851b8c6cba5df8f5a8dabc6159b00349bd974b9e817eaa014ab109b85087ea8`. At close, all 139 entries and the ledger itself were identical to the opening snapshot, with zero mismatches.

**B02 exact wording:** `neumann_net/v6_1/NEUMANN_V61_FINAL_REPORT.md` L3, L12, and L57 each contain the exact phrase `3 .safetensors weight shards + 5 config/index/tokenizer metadata files`. The result JSON contains eight entries: `config.json`, `generation_config.json`, `model-00001-of-00003.safetensors`, `model-00002-of-00003.safetensors`, `model-00003-of-00003.safetensors`, `model.safetensors.index.json`, `tokenizer.json`, and `tokenizer_config.json` (three weight shards and five metadata files). The recorded pre-PAL and post-vLLM maps match, all three snapshot-unchanged flags are true, and the three `W_0` digests agree. The DOCX wording is consistent in Section 5 (paragraphs 53–54, zero-based) and Section 6.3 (paragraph 66); Section 5 explicitly distinguishes `A100-40GB for editing; A100-80GB for verified reasoning`.

**Verifier execution:** `D:\DEIM-mo\H-DEIM\python.exe -B scripts/verify_repro.py` exited `0`; all 20/20 checks passed. Measured wall time was `12.810 s`; the verifier reported `9.98 s`. It independently passed 139/139 file hashes, 53/53 embedded trace hashes, 9/9 manifest locks, the B01/M02/N01/M07 raw-record checks, Exp-2B weight/snapshot and 280 lossless trace checks, and DOCX validation (5 tables, 36/36 references, 13/13 key JSON metrics). The verifier reported `0 repo files modified`; the independent opening/closing hash comparison found zero changes in the 139 ledger-listed release inputs. No new GPU execution is claimed.

### 9.1 Round-4 finding dispositions

| Finding | Disposition | Evidence |
| --- | --- | --- |
| B01 | CLOSED | Verifier checks 14–16: zero dev/holdout case-ID and entity overlap; common-mask and untouched-control recounts pass. |
| B02 | CLOSED | Exact requested phrase now matches on report L3, L12, and L57, agrees with the eight-entry snapshot map, and is present in DOCX Sections 5 and 6.3. |
| M01 | CLOSED | Checks 1–3 and 20 pass: complete 139-file ledger, 53/53 embedded traces, 9/9 manifest locks, DOCX forensic check. |
| M02 | CLOSED | Check 15 passes the 3,810-decision common-mask recount and paired comparison. |
| M03 | CLOSED | Section 7’s detailed evidence remains intact; current report/manuscript labels and verifier checks remain consistent. |
| M04 | CLOSED | Check 18 passes the Exp-2B snapshot/weight chain and all 180 PAL plus 100 Thinking lossless trace checks. |
| M05 | CLOSED | Section 7’s trace-level metric audit remains intact; checks 13 and 20 pass. |
| M06 | CLOSED | Section 7’s compile/install, AlphaEdit and unified four-bank evidence remains intact; current 20-check verifier passes. |
| M07 | CLOSED | Check 17 reproduces zero mid-prompt and full-prompt gate mismatches in the checked records. |
| N01 | CLOSED | Check 16 confirms raw unseen-template firing and alteration counts for both backbones and precisions. |
| N02 | CLOSED | Check 20 validates all 13 key JSON metrics; prior parameter-share recount remains intact in Section 7. |

### 9.2 Prefix integrity and signed verdict

Immediately before this append, Sections 1–8 were the complete 97,199-byte audit file with SHA-256 `3db88a1691a56a91002dcc17c1449e138aa5da41a00c3a8cc202e2ccc369b393`. They are preserved as the exact byte prefix of Section 9. The Round-3 open B02 finding and verdict remain unchanged as historical evidence in Section 8; the Round-4 check records the corrected L12 wording and supersedes that finding for the current disposition. Only this audit Markdown file is appended; no other repository file is modified by this audit.

**Signed:** Independent Round-4 Gate-2 forensic auditor; 2026-12-31; `model=gpt-6.3-astra effort=xhigh`.

**PASS**
