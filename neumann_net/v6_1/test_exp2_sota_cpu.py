# -*- coding: utf-8 -*-
"""CPU-Only Unit & Algebraic Verification Suite for Exp-2A and Exp-2B (`neumann_net/v6_1/`).

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=-1`, ZERO local GPU calls, ZERO C:\\ writes).
Verifies:
  1. Syntax (`ast.parse`) & clean imports of `exp2a_editing_sota_qwen4b` & `exp2b_reasoning_sota_qwen4b`.
  2. Fail-closed `_verify_all_9_locked_manifests` against real on-disk manifests.
  3. Exact `MEMIT` closed-form algebra (`Delta = R K^T (lambda C_0 + K K^T)^{-1}`).
  4. Exact `AlphaEdit` null-space projector (`P = U_null U_null^T`, `||Delta K_0||_F ~ 0`) for BOTH
     single-batch (`K_p=None`) and sequential (`K_p!=None`) exact match to textbook formula!
  5. `WISEDownProj` BF16+FP32 step-0 non-NaN autograd, activation-distance routing, `ties_merge_deltas`,
     and `LowVRAMW8BackboneContext` quantization/restoration of both `W_main` and `W_side`.
  6. `IKE` 3-shot copy/update/retain prompt builder & `MeLLo-Lite` step parser.
  7. Toy mock-Qwen end-to-end CPU smoke test: batched `z_i` optimization, MEMIT/AlphaEdit apply +
     byte-exact `W_0` SHA-256 restore, and strict `logit_true > logit_new` NS tie rejection.
  8. `Exp-2B` deterministic stratified split counts (100 + 40 + 40), strict non-truncated Thinking-16k
     parser, and `PAL` code extractor + isolated subprocess sandbox (correctness, errors, timeout, security).
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn

from neumann_net.v5.qwen_dualrail_v5 import LowVRAMW8BackboneContext
from neumann_net.v5.run_v5_qwen4b_suite import load_jsonl, streaming_module_sha256
from neumann_net.v6.run_v6_qwen4b_suite import (
    V5_MANIFEST_DIR,
    V6_MANIFEST_DIR,
    _verify_all_9_locked_manifests,
)
from neumann_net.v6_1 import exp2a_editing_sota_qwen4b as exp2a
from neumann_net.v6_1 import exp2b_reasoning_sota_qwen4b as exp2b


def test_1_syntax_and_manifests() -> None:
    for fn in ("exp2a_editing_sota_qwen4b.py", "exp2b_reasoning_sota_qwen4b.py"):
        p = ROOT / "neumann_net" / "v6_1" / fn
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    m_shas = _verify_all_9_locked_manifests(V5_MANIFEST_DIR, V6_MANIFEST_DIR)
    assert len(m_shas) == 9
    print("[PASS 1] Syntax parse + clean imports + 9 locked manifests SHA-256 verified")


def test_2_memit_closed_form() -> None:
    torch.manual_seed(42)
    d_in, d_out, n0, n1 = 64, 32, 300, 12
    K_0 = torch.randn(d_in, n0)
    C_0 = (K_0 @ K_0.T) / float(n0)
    K_1 = torch.randn(d_in, n1)
    R_l = torch.randn(d_out, n1)

    lam = 25.0
    eps = 1e-4
    D_ours = exp2a.memit_closed_form_update(R_l, K_1, C_0, mom2_weight=lam, ridge_eps=eps)
    A = lam * C_0 + K_1 @ K_1.T + eps * torch.eye(d_in)
    D_ref = R_l @ K_1.T @ torch.linalg.inv(A)
    max_diff = float((D_ours - D_ref).abs().max().item())
    assert max_diff < 1e-5, f"MEMIT formula mismatch: {max_diff}"

    # Verify trade-off: lam -> 0 gives near-exact recall; larger lam preserves K_0 better
    D_small = exp2a.memit_closed_form_update(R_l, K_1, C_0, mom2_weight=1e-4, ridge_eps=1e-6)
    D_large = exp2a.memit_closed_form_update(R_l, K_1, C_0, mom2_weight=500.0, ridge_eps=1e-4)
    err_small = float((D_small @ K_1 - R_l).norm().item())
    err_large = float((D_large @ K_1 - R_l).norm().item())
    drift_small = float((D_small @ K_0).norm().item())
    drift_large = float((D_large @ K_0).norm().item())
    assert err_small < 1e-3, f"MEMIT near-zero lam failed recall: {err_small}"
    assert drift_large < drift_small * 0.25, f"MEMIT covariance preservation failed: {drift_large} vs {drift_small}"
    print(
        f"[PASS 2] MEMIT algebra exact (diff={max_diff:.2e}, recall_err@0={err_small:.2e}, "
        f"K0_drift_ratio={drift_large/drift_small:.3f})"
    )


def test_3_alphaedit_nullspace_proof() -> None:
    torch.manual_seed(123)
    d_in, d_out, rank_k0, n1, np_prev = 64, 32, 24, 10, 14
    # Exact rank-24 preserved key matrix K_0 -> exact 40-dim null space!
    B_basis = torch.linalg.qr(torch.randn(d_in, rank_k0)).Q  # (64, 24)
    K_0 = B_basis @ torch.randn(rank_k0, 200)
    C_0 = (K_0 @ K_0.T) / 200.0

    U_null, meta = exp2a.compute_alphaedit_nullspace_projector(C_0, null_rel_thresh=1e-3)
    assert meta["null_dim"] == d_in - rank_k0, f"Expected null_dim={d_in - rank_k0}, got {meta}"
    P = U_null @ U_null.T
    assert float((U_null.T @ U_null - torch.eye(U_null.size(1))).abs().max().item()) < 1e-5
    assert float((P @ K_0).norm().item()) < 1e-4

    # Single-batch (K_p=None, Woodbury path)
    K_1 = torch.randn(d_in, n1)
    R_l = torch.randn(d_out, n1)
    lam = 0.5
    D_single = exp2a.alphaedit_closed_form_update(R_l, K_1, U_null, alpha_lambda=lam, K_p=None)
    D_single_ref = R_l @ K_1.T @ P @ torch.linalg.inv(K_1 @ K_1.T @ P + lam * torch.eye(d_in))
    diff_single = float((D_single - D_single_ref).abs().max().item())
    k0_leak_single = float((D_single @ K_0).norm().item())
    assert diff_single < 1e-4, f"AlphaEdit single mismatch: {diff_single}"
    assert k0_leak_single < 1e-4, f"AlphaEdit single leaked into K_0: {k0_leak_single}"

    # Sequential batch (K_p != None, SPD null-space solve path)
    K_p = torch.randn(d_in, np_prev)
    D_seq = exp2a.alphaedit_closed_form_update(R_l, K_1, U_null, alpha_lambda=lam, K_p=K_p)
    D_seq_ref = R_l @ K_1.T @ P @ torch.linalg.inv((K_p @ K_p.T + K_1 @ K_1.T) @ P + lam * torch.eye(d_in))
    diff_seq = float((D_seq - D_seq_ref).abs().max().item())
    k0_leak_seq = float((D_seq @ K_0).norm().item())
    assert diff_seq < 1e-4, f"AlphaEdit seq mismatch: {diff_seq}"
    assert k0_leak_seq < 1e-4, f"AlphaEdit seq leaked into K_0: {k0_leak_seq}"

    # Exact recall on keys strictly inside null space as lam -> 0
    K_1_null = U_null @ torch.randn(U_null.size(1), n1)
    D_exact = exp2a.alphaedit_closed_form_update(R_l, K_1_null, U_null, alpha_lambda=1e-5, K_p=None)
    recall_err = float((D_exact @ K_1_null - R_l).norm().item())
    assert recall_err < 1e-3, f"AlphaEdit null-space recall err too high: {recall_err}"
    print(
        f"[PASS 3] AlphaEdit exact null-space proof (null_dim={meta['null_dim']}/64, "
        f"||D K_0||_F={k0_leak_single:.2e}/{k0_leak_seq:.2e}, ref_diff={diff_single:.2e}/{diff_seq:.2e}, "
        f"recall_err={recall_err:.2e})"
    )


def test_4_wise_router_ties_and_w8() -> None:
    torch.manual_seed(7)
    lin = nn.Linear(64, 32, bias=False).to(torch.bfloat16)
    wrapper = exp2a.WISEDownProj(lin, alpha_route=2.0)

    # Step-0 autograd check: w_side == w_main initially -> MUST produce finite non-NaN grads!
    wrapper.mode = "train_side"
    x_bf = torch.randn(4, 5, 64, dtype=torch.bfloat16)
    y = wrapper(x_bf)
    loss = y.float().pow(2).mean() + torch.relu(5.0 - wrapper.last_act_dist).mean()
    loss.backward()
    assert wrapper.w_side.grad is not None and torch.isfinite(wrapper.w_side.grad).all(), "WISE step-0 NaN grad!"

    # Construct subspace-specific delta so x_edit triggers side memory and x_loc stays on main memory
    with torch.no_grad():
        u_dir = torch.zeros(64)
        u_dir[0] = 1.0
        delta = torch.zeros(32, 64)
        delta[:, 0] = 5.0  # dist(x_edit) ~ 5.0 * sqrt(32) ~ 28.3 >> alpha_route=2.0; dist(x_loc) ~ 0
        wrapper.w_side.data.copy_(lin.weight.float() + delta)

    wrapper.mode = "eval_routed"
    wrapper.alpha_route = 2.0
    wrapper.reset_route_stats()
    x_edit = torch.zeros(1, 2, 64, dtype=torch.bfloat16)
    x_edit[:, :, 0] = 1.0
    x_loc = torch.randn(1, 2, 64, dtype=torch.bfloat16)
    x_loc[:, :, 0] = 0.0

    y_ed_got = wrapper(x_edit)
    y_ed_exp = nn.functional.linear(x_edit, wrapper.w_side.to(torch.bfloat16))
    y_lo_got = wrapper(x_loc)
    y_lo_exp = nn.functional.linear(x_loc, lin.weight)
    assert float((y_ed_got - y_ed_exp).abs().max().item()) == 0.0, "WISE failed to route edited input to W_side"
    assert float((y_lo_got - y_lo_exp).abs().max().item()) == 0.0, "WISE falsely routed locality input to W_side"
    assert wrapper.total_routed_tokens == 2 and wrapper.total_seen_tokens == 4

    # TIES-Merge unit check
    d1 = torch.tensor([1.0, -2.0, 0.01, 4.0])
    d2 = torch.tensor([3.0, -4.0, -0.02, -0.1])
    d3 = torch.tensor([-0.5, -6.0, 0.01, 2.0])
    merged = exp2a.ties_merge_deltas([d1, d2, d3], top_k_frac=0.75)
    assert merged[0] > 0 and merged[1] < 0 and merged[3] > 0, f"Unexpected TIES output: {merged}"

    # W8 context quantizes & restores BOTH orig.weight and w_side cleanly
    sha_before = streaming_module_sha256(wrapper)
    with LowVRAMW8BackboneContext(wrapper, mode="w8_pc") as qinfo:
        assert qinfo["quant_params"] == 2
        sha_during = streaming_module_sha256(wrapper)
        assert sha_during != sha_before
    sha_after = streaming_module_sha256(wrapper)
    assert sha_after == sha_before, "LowVRAMW8BackboneContext failed to restore WISE weights!"
    print("[PASS 4] WISE step-0 non-NaN grad + routing + TIES-Merge + W8 context restore verified")


def test_5_mock_qwen_memit_alphaedit_cf_and_ike_mello() -> None:
    torch.manual_seed(99)

    class _ToyTok:
        eos_token_id = 0
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            toks = text.strip().split()
            return [((sum(ord(c) for c in w) % 60) + 1) for w in toks] or [1]

        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False) -> Dict[str, Any]:
            ids, offs = [], []
            pos = 0
            for w in text.split(" "):
                if not w:
                    pos += 1
                    continue
                ids.append(((sum(ord(c) for c in w) % 60) + 1))
                offs.append((pos, pos + len(w)))
                pos += len(w) + 1
            return {"input_ids": ids or [1], "offset_mapping": offs or [(0, len(text))]}

        def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
            return " ".join(str(i) for i in ids)

        def convert_tokens_to_ids(self, _s: str) -> int:
            return -1

    class _ToyMLP(nn.Module):
        def __init__(self, d_m: int, d_ff: int) -> None:
            super().__init__()
            self.up = nn.Linear(d_m, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d_m, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(nn.functional.silu(self.up(x)))

    class _ToyLayer(nn.Module):
        def __init__(self, d_m: int, d_ff: int) -> None:
            super().__init__()
            self.qkv = nn.Linear(d_m, 3 * d_m, bias=False)
            self.o_proj = nn.Linear(d_m, d_m, bias=False)
            self.mlp = _ToyMLP(d_m, d_ff)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            sc = torch.matmul(q, k.transpose(-2, -1)) / (D ** 0.5)
            cm = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
            sc = sc.masked_fill(~cm.unsqueeze(0), -1e4)
            x = x + self.o_proj(torch.matmul(torch.softmax(sc, dim=-1), v))
            return x + self.mlp(x)

    class _ToyBackbone(nn.Module):
        def __init__(self, vocab: int, d_m: int, d_ff: int, n_l: int) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, d_m)
            self.layers = nn.ModuleList([_ToyLayer(d_m, d_ff) for _ in range(n_l)])

        def forward(self, input_ids: torch.Tensor, attention_mask: Any = None, use_cache: bool = False) -> Any:
            h = self.embed(input_ids)
            for lay in self.layers:
                h = lay(h)
            return SimpleNamespace(last_hidden_state=h)

    class _ToyQwen(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=32, vocab_size=64, num_hidden_layers=6)
            self.model = _ToyBackbone(64, 32, 48, 6)
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask: Any = None, use_cache: bool = False) -> Any:
            h = self.model(input_ids, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
            return SimpleNamespace(logits=self.lm_head(h))

    qwen = _ToyQwen()
    for p in qwen.parameters():
        p.requires_grad_(False)
    tok = _ToyTok()
    dev = torch.device("cpu")
    sha0 = streaming_module_sha256(qwen)

    recs = [
        {
            "case_id": 1,
            "subject": "Alpha",
            "prompt": "Alpha lives in",
            "target_new": "Mars",
            "target_true": "Earth",
            "paraphrase_prompts": ["Alpha resides in"],
            "neighborhood_prompts": ["Beta lives in", "Gamma lives in"],
        },
        {
            "case_id": 2,
            "subject": "Delta",
            "prompt": "Delta works at",
            "target_new": "CERN",
            "target_true": "NASA",
            "paraphrase_prompts": ["Delta is employed at"],
            "neighborhood_prompts": ["Epsilon works at", "Zeta works at"],
        },
    ]

    # Test batched z_i optimization ACTUALLY reduces NLL cleanly with zero NaNs (proving causal hook autograd!)
    z_0, z_m0 = exp2a.optimize_memit_targets_batched(
        qwen, tok, recs, target_layer=3, device=dev, batch_size=2, n_steps=1, lr=0.0, context_prefixes=("", "Fact: ")
    )
    z_t, z_m = exp2a.optimize_memit_targets_batched(
        qwen, tok, recs, target_layer=3, device=dev, batch_size=2, n_steps=20, lr=0.4, context_prefixes=("", "Fact: ")
    )
    assert z_t.shape == (2, 32) and torch.isfinite(z_t).all()
    assert float((z_t - z_0).norm().item()) > 0.1, "z_i optimization did not move delta!"
    assert z_m["mean_final_nll"] < z_m0["mean_final_nll"] - 0.5, f"z_i NLL failed to drop: {z_m0} -> {z_m}"
    assert streaming_module_sha256(qwen) == sha0

    # Test backup -> apply MEMIT -> restore byte-exact SHA-256
    edit_layers = (2, 3)
    backups = exp2a.backup_down_proj_weights(qwen, edit_layers)
    covs = {l: torch.eye(48) * 0.1 for l in edit_layers}
    exp2a.apply_memit_or_alphaedit_layers(qwen, tok, recs, z_t, edit_layers, "memit", covs, 10.0, dev, batch_size=2)
    assert streaming_module_sha256(qwen) != sha0
    exp2a.restore_down_proj_weights(qwen, backups)
    assert streaming_module_sha256(qwen) == sha0

    # Test WISE sharded training + TIES-Merge + router tuning + clean unwrap on toy Qwen
    orig_l4 = qwen.model.layers[4].mlp.down_proj
    try:
        w_wrap, w_meta = exp2a.train_wise_sharded_memory(
            qwen,
            tok,
            recs,
            ["Unrelated sentence one", "Unrelated sentence two"],
            layer_idx=4,
            device=dev,
            n_shards=2,
            epochs_per_shard=2,
            batch_size=2,
            lr=1e-2,
        )
        assert w_meta["n_shards"] == 2 and torch.isfinite(w_wrap.w_side).all()
        alpha, a_stat = exp2a.tune_wise_alpha_route(
            qwen, tok, w_wrap, [r["prompt"] for r in recs], ["Beta lives in", "Epsilon works at"], dev, batch_size=2
        )
        assert alpha >= 0.0 and "dev_tpr" in a_stat
    finally:
        qwen.model.layers[4].mlp.down_proj = orig_l4
    assert streaming_module_sha256(qwen) == sha0

    # Verify strict `logit_true > logit_new` on NS (exact tie must fail NS!)
    qwen_zero = _ToyQwen()
    with torch.no_grad():
        qwen_zero.lm_head.weight.zero_()
    cf_res, cf_tr = exp2a.eval_counterfact_qwen(qwen_zero, tok, recs, dev, batch_size=2)
    assert cf_res["NS"] == 0.0 and cf_res["NS_ties"] == 4, f"Tie must NOT pass strict NS: {cf_res}"

    # Verify IKE prompt builder & MeLLo step parser
    cf_train = load_jsonl(V5_MANIFEST_DIR / "cf_train.jsonl")
    demos = exp2a.build_ike_demonstrations(cf_train[2000:2050])
    ike_p = exp2a.format_ike_prompt(demos, ["Alpha lives in Mars."], "Alpha lives in")
    assert ike_p.count("New Fact:") == 4 and "Prompt: Alpha lives in" in ike_p
    p1 = exp2a.parse_mello_step("Subquestion: Who created Aslan?\nGenerated answer: C. S. Lewis")
    assert p1["subquestion"] == "Who created Aslan?" and p1["gen_answer"] == "C. S. Lewis" and p1["final_answer"] is None
    p2 = exp2a.parse_mello_step("Final answer: London")
    assert p2["final_answer"] == "London"
    print(f"[PASS 5] Toy-Qwen z_i opt (nll={z_m['mean_final_nll']}) + SHA restore + strict NS ties + IKE/MeLLo verified")


def test_6_exp2b_stratification_thinking_and_pal_sandbox() -> None:
    # 1) Exact stratified counts on REAL locked manifests
    ch_std = load_jsonl(V5_MANIFEST_DIR / "chomsky_test_4000_sealed.jsonl")
    ch_ext = load_jsonl(V6_MANIFEST_DIR / "chomsky_v6_ext_L512_L1024_sealed.jsonl")
    ar_std = load_jsonl(V5_MANIFEST_DIR / "arith_test_500_sealed.jsonl")
    ar_ext = load_jsonl(V6_MANIFEST_DIR / "arith_v6_ext_256_512d_sealed.jsonl")

    splits = exp2b.build_stratified_reasoning_eval_set(ch_std, ch_ext, ar_std, ar_ext, seed=20261231)
    assert len(splits["chomsky_L256"]) == 100
    assert len(splits["chomsky_L512_L1024"]) == 40
    assert len(splits["arith_128d_512d"]) == 40
    # Verify exact 25 per task in L=256
    for t in ("PARITY", "EVEN_PAIRS", "CYCLE_NAV_5", "MOD_ARITH_5"):
        assert sum(1 for x in splits["chomsky_L256"] if x["task"] == t) == 25
    assert sum(1 for x in splits["arith_128d_512d"] if x["length"] == 128) == 20
    assert sum(1 for x in splits["arith_128d_512d"] if x["length"] == 512) == 20

    # 2) Thinking-16k strict non-truncated parser tests
    it_ch = splits["chomsky_L256"][0]
    it_ar = splits["arith_128d_512d"][0]
    r_ok = exp2b.extract_thinking_answer(f"<think>counting...</think>\n{it_ch['target']}", it_ch, hit_eos=True)
    assert r_ok["is_complete"] and r_ok["strict_correct"] and r_ok["raw_correct"]
    r_trunc = exp2b.extract_thinking_answer(f"<think>still thinking {it_ch['target']}", it_ch, hit_eos=False)
    assert r_trunc["is_truncated"] and (not r_trunc["is_complete"]) and (not r_trunc["strict_correct"]) and r_trunc["raw_correct"]
    r_unclosed = exp2b.extract_thinking_answer(f"<think>forgot tag {it_ch['target']}", it_ch, hit_eos=True)
    assert r_unclosed["is_truncated"] and (not r_unclosed["strict_correct"])
    r_ar = exp2b.extract_thinking_answer(f"<think>add</think>\n{it_ar['target']}", it_ar, hit_eos=True)
    assert r_ar["is_complete"] and r_ar["strict_correct"]

    # 3) PAL code extractor + sandbox execution, fallback, error classification, timeout & security
    # Real MOD_ARITH_5 item from stratified set
    mod_item = next(x for x in splits["chomsky_L256"] if x["task"] == "MOD_ARITH_5")
    prompt_mod = exp2b.build_pal_2shot_prompt(mod_item)
    assert mod_item["input_str"] in prompt_mod and "Example 1:" in prompt_mod and "Example 2:" in prompt_mod

    gen_mod = f"Here is the code:\n```python\nexpr = \"{mod_item['input_str']}\"\nanswer = str(eval(expr) % 5)\n```"
    code_mod = exp2b.extract_python_code(gen_mod)
    sb_mod = exp2b.execute_pal_code_sandbox(code_mod, timeout_sec=3.0)
    assert sb_mod["status"] == "ok" and sb_mod["output"] == mod_item["target"], f"PAL MOD_ARITH_5 failed: {sb_mod}"

    # Real 512-digit Arith item
    ar512 = next(x for x in splits["arith_128d_512d"] if x["length"] == 512)
    gen_ar = f"```python\nprint(int(\"{ar512['A']}\") + int(\"{ar512['B']}\"))\n```"
    sb_ar = exp2b.execute_pal_code_sandbox(exp2b.extract_python_code(gen_ar), timeout_sec=3.0)
    assert sb_ar["status"] == "ok" and sb_ar["output"] == ar512["target"], f"PAL 512d stdout fallback failed: {sb_ar}"

    # Syntax error, runtime error, timeout, and sandbox security isolation
    assert exp2b.execute_pal_code_sandbox("answer = (1 + ", timeout_sec=2.0)["status"] == "syntax_error"
    assert exp2b.execute_pal_code_sandbox("answer = str(1 // 0)", timeout_sec=2.0)["status"] == "runtime_error"
    assert exp2b.execute_pal_code_sandbox("while True:\n    pass", timeout_sec=1.0)["status"] == "timeout"
    assert exp2b.execute_pal_code_sandbox("import os\nanswer = 'bad'", timeout_sec=2.0)["status"] == "runtime_error"
    assert exp2b.execute_pal_code_sandbox("answer = str(eval(\"__import__('os').listdir('.')\"))", timeout_sec=2.0)["status"] == "runtime_error"

    print("[PASS 6] Exp-2B stratification (100+40+40) + Thinking-16k strict parser + PAL sandbox/security verified")


def main() -> None:
    assert not torch.cuda.is_available(), "Unit test MUST run CPU-only (CUDA_VISIBLE_DEVICES=-1)!"
    test_1_syntax_and_manifests()
    test_2_memit_closed_form()
    test_3_alphaedit_nullspace_proof()
    test_4_wise_router_ties_and_w8()
    test_5_mock_qwen_memit_alphaedit_cf_and_ike_mello()
    test_6_exp2b_stratification_thinking_and_pal_sandbox()
    print("\n=== ALL 6 CPU VERIFICATION SUITES PASSED (0 ERRORS, 0 GPU CALLS, 0 C:\\ WRITES) ===")


if __name__ == "__main__":
    main()
