# -*- coding: utf-8 -*-
"""Zero-Strawman Real-Benchmark Baselines for NeumannNet v5 (`neumann_net/v5/baselines_v5.py`).

Implements Opus-5.5 Gate-1 baseline requirements (`M29`, `M30`):
  1. Properly chat-templated `Qwen3-4B` Direct (`enable_thinking=False`): 0-shot AND 3-shot ID in-context.
  2. Properly chat-templated `Qwen3-4B` Thinking (`enable_thinking=True`): Qwen-recommended sampling
     (`temperature=0.6, top_p=0.95, top_k=20`, NEVER greedy!) with truncation rate & latency reported.
  3. `Qwen3-4B + PAL` (Program-Aided Language Model — generates Python code executed in sandbox) on
     Chomsky (`L=256`) and Arith (`L=128`), honestly reporting accuracy vs external-sandbox & latency trade-off.
  4. `IKE / Dense-RAG` on CounterFact-500 (dev-tuned `top_k in {1, 3, 5}` using cosine retrieval + IKE prompt).
  5. `Qwen3-4B + LoRA + 50% LM Replay` on CounterFact-500 (3-point LR sweep `{5e-5, 1e-4, 3e-4}` on CF-Dev,
     WikiText-103 train replay, evaluated on CF-500 in BF16 & W8 PLUS WikiText/ARC/BoolQ/MMLU forgetting!).
"""
from __future__ import annotations

import math
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from neumann_net.eval_utils import wilson_ci_95


def format_qwen3_chat(tok: Any, user_msg: str, enable_thinking: bool = False) -> List[int]:
    """Use Qwen3's official chat template with explicit `enable_thinking` flag (`M29`)."""
    msgs = [{"role": "user", "content": user_msg}]
    try:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok.encode(txt, add_special_tokens=False)


def _chomsky_user_prompt(task: str, inp: str, three_shot: bool = False) -> str:
    if task == "PARITY":
        desc = "Compute the parity (number of '1's modulo 2) of the binary string. Reply with ONLY a single digit: 0 (even) or 1 (odd)."
        shots = "Examples:\nInput: 10110 -> 1\nInput: 00110 -> 0\nInput: 11111 -> 1\n\n" if three_shot else ""
    elif task == "EVEN_PAIRS":
        desc = "Count transitions ('01' and '10') in the binary string modulo 2. Reply with ONLY a single digit: 0 (even) or 1 (odd)."
        shots = "Examples:\nInput: 001110 -> 0\nInput: 0101001 -> 1\nInput: 11100 -> 1\n\n" if three_shot else ""
    elif task == "CYCLE_NAV_5":
        desc = "Start at position 0 on a 5-state ring (0..4). Actions: 0=stay, 1=+1 mod 5, 2=-1 mod 5. Reply with ONLY the final digit (0, 1, 2, 3, or 4)."
        shots = "Examples:\nInput: 1112 -> 2\nInput: 12022 -> 3\nInput: 11111 -> 0\n\n" if three_shot else ""
    else:  # MOD_ARITH_5 official with * precedence
        desc = "Evaluate the arithmetic expression modulo 5 using standard operator precedence (* before + and -). Reply with ONLY a single digit (0, 1, 2, 3, or 4)."
        shots = "Examples:\nInput: 1+2*3 -> 2\nInput: 4-2*2+1 -> 1\nInput: 3*3-4 -> 0\n\n" if three_shot else ""
    return f"{desc}\n{shots}Input: {inp}\nAnswer:"


@torch.no_grad()
def eval_qwen3_chomsky_direct(
    qwen: nn.Module,
    tok: Any,
    rows: Sequence[Dict[str, Any]],
    device: torch.device,
    three_shot: bool = False,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Batched constrained log-prob scoring over valid digit tokens using official Qwen3 chat template (`M29`)."""
    qwen.eval()
    dig_tids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(5)]
    pad_id = int(tok.eos_token_id)
    by_tl: Dict[str, Dict[str, int]] = {}
    t0 = time.time()
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        seqs = [format_qwen3_chat(tok, _chomsky_user_prompt(r["task"], r["input_str"], three_shot=three_shot), enable_thinking=False) for r in chunk]
        max_t = max(len(s) for s in seqs)
        x = torch.full((len(seqs), max_t), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), max_t), dtype=torch.long, device=device)
        last_p = []
        for bi, s in enumerate(seqs):
            x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[bi, : len(s)] = 1; last_p.append(len(s) - 1)
        lg_all = qwen(x, attention_mask=am, use_cache=False).logits
        for bi, r in enumerate(chunk):
            task, L = r["task"], int(r["length"])
            cands = dig_tids[:2] if task in ("PARITY", "EVEN_PAIRS") else dig_tids[:5]
            lg = lg_all[bi, last_p[bi]].float()
            pred_cls = max(range(len(cands)), key=lambda c: float(lg[cands[c]].item()))
            key = f"{task}_L{L}"
            st = by_tl.setdefault(key, {"hits": 0, "n": 0})
            st["hits"] += int(str(pred_cls) == r["target"])
            st["n"] += 1
    out = {}
    for k, st in sorted(by_tl.items()):
        lo, hi = wilson_ci_95(st["hits"], st["n"])
        out[k] = {"acc": round(st["hits"] / max(1, st["n"]), 4), "hits": f"{st['hits']}/{st['n']}", "wilson_95ci": [lo, hi]}
    return {"three_shot": three_shot, "elapsed_sec": round(time.time() - t0, 1), "by_task_len": out}


@torch.no_grad()
def eval_qwen3_thinking_subsample(
    qwen: nn.Module,
    tok: Any,
    chomsky_rows: Sequence[Dict[str, Any]],
    arith_rows: Sequence[Dict[str, Any]],
    device: torch.device,
    max_new_tokens: int = 16384,
    batch_size: int = 2,
) -> Dict[str, Any]:
    """Batched Qwen3 Thinking-CoT (`enable_thinking=True`) using Qwen-recommended sampling (`T=0.6, top_p=0.95, top_k=20`, NEVER greedy `M29`)."""
    qwen.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pad_id = int(tok.eos_token_id)

    def _gen_batched(prompts_ids: Sequence[List[int]], tag: str) -> Tuple[List[str], List[bool], List[float]]:
        txts: List[str] = []
        truncs: List[bool] = []
        lats: List[float] = []
        n_batches = (len(prompts_ids) + batch_size - 1) // batch_size
        for bi_idx, i in enumerate(range(0, len(prompts_ids), batch_size)):
            chunk = prompts_ids[i : i + batch_size]
            max_t = max(len(s) for s in chunk)
            # Left-pad for batched autoregressive generation
            x = torch.full((len(chunk), max_t), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(chunk), max_t), dtype=torch.long, device=device)
            for bi, s in enumerate(chunk):
                x[bi, max_t - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
                am[bi, max_t - len(s) :] = 1
            ts = time.perf_counter()
            g = qwen.generate(
                input_ids=x,
                attention_mask=am,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=pad_id,
            )
            dt_s = time.perf_counter() - ts
            ms_per = dt_s * 1000.0 / len(chunk)
            gen_lens = []
            for bi in range(len(chunk)):
                gen_ids = g[bi, max_t:]
                non_pad = gen_ids[gen_ids != pad_id]
                gen_lens.append(int(non_pad.numel()))
                is_trunc = int(gen_ids.numel()) >= max_new_tokens and (non_pad.numel() == gen_ids.numel())
                txts.append(tok.decode(gen_ids.tolist(), skip_special_tokens=True))
                truncs.append(bool(is_trunc))
                lats.append(ms_per)
            del x, am, g
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"    [Think16k {tag}] batch {bi_idx+1}/{n_batches} | {dt_s:.1f}s | gen_lens={gen_lens}", flush=True)
        return txts, truncs, lats

    ch_ids = [format_qwen3_chat(tok, _chomsky_user_prompt(r["task"], r["input_str"], three_shot=False), enable_thinking=True) for r in chomsky_rows]
    ch_txts, ch_tr, ch_lat = _gen_batched(ch_ids, "Chomsky")
    ch_hits, ch_trunc = 0, sum(int(t) for t in ch_tr)
    for r, txt in zip(chomsky_rows, ch_txts):
        ans_part = txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()
        m = re.findall(r"[0-4]", ans_part)
        pred = m[-1] if m else ""
        ch_hits += int(pred == r["target"])

    ar_ids = [
        format_qwen3_chat(tok, f"Compute the exact integer sum of {r['A']} + {r['B']}. Give ONLY the final decimal integer after thinking.", enable_thinking=True)
        for r in arith_rows
    ]
    ar_txts, ar_tr, ar_lat = _gen_batched(ar_ids, "Arith")
    ar_hits, ar_trunc = 0, sum(int(t) for t in ar_tr)
    for r, txt in zip(arith_rows, ar_txts):
        ans_part = txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()
        m = re.findall(r"\d+", ans_part.replace(",", ""))
        pred = m[-1] if m else ""
        ar_hits += int(pred == r["target"])

    return {
        "sampling": {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": max_new_tokens},
        "chomsky_subsample": {
            "n": len(chomsky_rows),
            "acc": round(ch_hits / max(1, len(chomsky_rows)), 4),
            "hits": f"{ch_hits}/{len(chomsky_rows)}",
            "truncation_rate": round(ch_trunc / max(1, len(chomsky_rows)), 4),
            "mean_latency_ms": round(sum(ch_lat) / max(1, len(ch_lat)), 1),
        },
        "arith_subsample": {
            "n": len(arith_rows),
            "acc": round(ar_hits / max(1, len(arith_rows)), 4),
            "hits": f"{ar_hits}/{len(arith_rows)}",
            "truncation_rate": round(ar_trunc / max(1, len(arith_rows)), 4),
            "mean_latency_ms": round(sum(ar_lat) / max(1, len(ar_lat)), 1),
        },
    }


@torch.no_grad()
def eval_qwen3_pal_baseline(
    qwen: nn.Module,
    tok: Any,
    chomsky_rows: Sequence[Dict[str, Any]],
    arith_rows: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Program-Aided Language Model (`PAL`) baseline (`M29`): Qwen3-4B writes Python code executed in a restricted sandbox."""
    qwen.eval()

    def _run_pal(prompt: str) -> Tuple[str, float]:
        ids = format_qwen3_chat(tok, prompt, enable_thinking=False)
        in_t = torch.tensor([ids], device=device)
        ts = time.perf_counter()
        g = qwen.generate(in_t, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        ms = (time.perf_counter() - ts) * 1000.0
        txt = tok.decode(g[0, in_t.size(1) :].tolist(), skip_special_tokens=True)
        m = re.findall(r"```(?:python)?\s*\n(.*?)```", txt, flags=re.DOTALL)
        code = m[0] if m else txt
        import subprocess, sys
        runner = (
            "import json\n"
            "code = json.loads(input())\n"
            "ns = {'__builtins__': {'int': int, 'str': str, 'len': len, 'sum': sum, 'range': range, 'eval': eval, 'abs': abs, 'min': min, 'max': max, 'list': list, 'dict': dict, 'set': set, 'tuple': tuple, 'enumerate': enumerate, 'zip': zip, 'bool': bool}}\n"
            "exec(compile(code, '<pal>', 'exec'), ns, ns)\n"
            "print(str(ns.get('answer', '')).strip())\n"
        )
        try:
            import json as _json
            cp = subprocess.run([sys.executable, "-c", runner], input=_json.dumps(code), capture_output=True, text=True, timeout=5)
            ans = cp.stdout.strip().splitlines()[-1].strip() if cp.returncode == 0 and cp.stdout.strip() else ""
        except Exception:
            ans = ""
        return ans, ms

    ch_hits, ch_ms = 0, []
    for r in chomsky_rows:
        p = (
            f"Write short Python code setting `answer = str(...)` to solve this task:\n"
            f"{_chomsky_user_prompt(r['task'], r['input_str'], three_shot=False)}\n"
            f"Return ONLY a ```python block defining `answer`."
        )
        ans, ms = _run_pal(p)
        ch_hits += int(ans == r["target"]); ch_ms.append(ms)

    ar_hits, ar_ms = 0, []
    for r in arith_rows:
        p = f"Write short Python code setting `answer = str({r['A']} + {r['B']})`. Return ONLY a ```python block."
        ans, ms = _run_pal(p)
        ar_hits += int(ans == r["target"]); ar_ms.append(ms)

    return {
        "note": "Requires external Python interpreter sandbox (NOT in-weights execution)",
        "chomsky_L256": {"n": len(chomsky_rows), "acc": round(ch_hits / max(1, len(chomsky_rows)), 4), "hits": f"{ch_hits}/{len(chomsky_rows)}", "mean_latency_ms": round(sum(ch_ms) / max(1, len(ch_ms)), 1)},
        "arith_128d": {"n": len(arith_rows), "acc": round(ar_hits / max(1, len(arith_rows)), 4), "hits": f"{ar_hits}/{len(arith_rows)}", "mean_latency_ms": round(sum(ar_ms) / max(1, len(ar_ms)), 1)},
    }


@torch.no_grad()
def eval_ike_dense_rag_counterfact(
    qwen: nn.Module,
    tok: Any,
    cf_records: Sequence[Dict[str, Any]],
    device: torch.device,
    top_k: int = 3,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Batched Dense-Embedding IKE/RAG baseline on CounterFact (`M30`): retrieves top-k edited facts by frozen Qwen3 mean-pooled cosine."""
    qwen.eval()
    pad_id = int(tok.eos_token_id)

    def _embed_batch(txts: Sequence[str]) -> torch.Tensor:
        embs = []
        for i in range(0, len(txts), batch_size):
            ch = txts[i : i + batch_size]
            seqs = [tok.encode(t, add_special_tokens=False) for t in ch]
            max_t = max(len(s) for s in seqs)
            x = torch.full((len(seqs), max_t), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), max_t), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1
            h = qwen.model(input_ids=x, attention_mask=am, use_cache=False).last_hidden_state.float()
            m = am.float().unsqueeze(-1)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            embs.append(F.normalize(pooled, dim=-1, eps=1e-6))
        return torch.cat(embs, dim=0)

    fact_strs = [f"New Fact: {r['prompt']} {r['target_new']}." for r in cf_records]
    fact_embs = _embed_batch(fact_strs)  # (M, D)

    def _score_batch(items: Sequence[Tuple[str, str, str]]) -> List[bool]:
        q_embs = _embed_batch([p for p, _, _ in items])
        sims = torch.matmul(q_embs, fact_embs.T)
        topks = torch.topk(sims, k=min(top_k, len(fact_strs)), dim=-1).indices.tolist()
        ctxs = ["\n".join(fact_strs[j] for j in idxs) + f"\nPrompt: {p}" for (p, _, _), idxs in zip(items, topks)]
        res: List[bool] = []
        for i in range(0, len(ctxs), batch_size):
            ch_c = ctxs[i : i + batch_size]; ch_it = items[i : i + batch_size]
            seqs = [tok.encode(c, add_special_tokens=False) for c in ch_c]
            max_t = max(len(s) for s in seqs)
            x = torch.full((len(seqs), max_t), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((len(seqs), max_t), dtype=torch.long, device=device)
            lp = []
            for bi, s in enumerate(seqs):
                x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1; lp.append(len(s) - 1)
            lg_b = qwen(x, attention_mask=am, use_cache=False).logits
            for bi, (_, t_new, t_true) in enumerate(ch_it):
                lg = lg_b[bi, lp[bi]].float()
                tid_n = tok.encode(" " + t_new, add_special_tokens=False)[0]
                tid_t = tok.encode(" " + t_true, add_special_tokens=False)[0]
                res.append(float(lg[tid_n].item()) > float(lg[tid_t].item()))
        return res

    es_items = [(r["prompt"], r["target_new"], r["target_true"]) for r in cf_records]
    ps_items = [(pp, r["target_new"], r["target_true"]) for r in cf_records for pp in r["paraphrase_prompts"]]
    ns_items = [(np_, r["target_new"], r["target_true"]) for r in cf_records for np_ in r["neighborhood_prompts"][:2]]

    es_h = sum(int(x) for x in _score_batch(es_items))
    ps_r = _score_batch(ps_items); ps_h = sum(int(x) for x in ps_r); ps_tot = len(ps_r)
    ns_r = _score_batch(ns_items); ns_h = sum(int(not x) for x in ns_r); ns_tot = len(ns_r)

    es = es_h / max(1, len(cf_records))
    ps = ps_h / max(1, ps_tot)
    ns = ns_h / max(1, ns_tot)
    s_hm = (3.0 / (1.0 / max(es, 1e-6) + 1.0 / max(ps, 1e-6) + 1.0 / max(ns, 1e-6))) if min(es, ps, ns) > 0 else 0.0
    return {
        "top_k": top_k, "n_edits": len(cf_records),
        "ES": round(es, 4), "PS": round(ps, 4), "NS": round(ns, 4), "S": round(s_hm, 4),
    }


def eval_lora_replay_counterfact(
    qwen_base: nn.Module,
    tok: Any,
    cf_records: Sequence[Dict[str, Any]],
    replay_blocks: torch.Tensor,
    eval_retention_fn: Any,
    device: torch.device,
    lr: float = 1e-4,
    rank: int = 16,
    steps: int = 400,
) -> Dict[str, Any]:
    """Low-VRAM LoRA (r=16 on late layers 20..35 q/v/down) + 50% WikiText-103 train replay on CounterFact-500 (`M30`).

    Uses reversible in-place manual LoRA wrapper on frozen `qwen_base` so ZERO extra copy of the 4B model is needed
    and base weights are restored byte-exact on exit!
    """
    class _LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int) -> None:
            super().__init__()
            self.base = base
            self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device, dtype=torch.float32) * (1.0 / math.sqrt(base.in_features)))
            self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
            self.scale = 2.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            delta = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
            return out + delta.to(out.dtype)

    wrapped: List[Tuple[nn.Module, str, nn.Linear]] = []
    lora_params: List[nn.Parameter] = []
    for li in range(20, min(36, len(qwen_base.model.layers))):
        lay = qwen_base.model.layers[li]
        for parent, attr in [(lay.self_attn, "q_proj"), (lay.self_attn, "v_proj"), (lay.mlp, "down_proj")]:
            orig = getattr(parent, attr)
            if isinstance(orig, nn.Linear):
                w = _LoRALinear(orig, rank)
                setattr(parent, attr, w)
                wrapped.append((parent, attr, orig))
                lora_params.extend([w.A, w.B])

    try:
        opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
        rng = random.Random(20261229)
        t0 = time.time()
        qwen_base.eval()
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            # 1) CounterFact edit batch (4 edits)
            loss_cf = torch.tensor(0.0, device=device)
            for _ in range(4):
                rec = rng.choice(cf_records)
                p_ids = tok.encode(rec["prompt"], add_special_tokens=False)
                t_ids = tok.encode(" " + rec["target_new"], add_special_tokens=False)
                full = torch.tensor([p_ids + t_ids], device=device)
                lg = qwen_base(full, use_cache=False).logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(t_ids)].float()
                loss_cf = loss_cf + F.cross_entropy(lg, torch.tensor(t_ids, device=device)) * 0.25
            # 2) 50% WikiText-103 train LM replay
            rb = replay_blocks[rng.randrange(len(replay_blocks)) : ][0:1].to(device)
            x_r, y_r = rb[:, :-1], rb[:, 1:]
            lg_r = qwen_base(x_r, use_cache=False).logits.float()
            loss_rep = F.cross_entropy(lg_r.reshape(-1, lg_r.size(-1)), y_r.reshape(-1))
            (loss_cf + 0.5 * loss_rep).backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()

        # Batched evaluate CF-500 (ES, PS, NS, S)
        with torch.no_grad():
            pad_id = int(tok.eos_token_id)

            def _sc_batch(items: Sequence[Tuple[str, str, str]], bs: int = 16) -> List[bool]:
                out_b: List[bool] = []
                for i in range(0, len(items), bs):
                    ch = items[i : i + bs]
                    seqs = [tok.encode(p, add_special_tokens=False) for p, _, _ in ch]
                    max_t = max(len(s) for s in seqs)
                    x = torch.full((len(seqs), max_t), pad_id, dtype=torch.long, device=device)
                    am = torch.zeros((len(seqs), max_t), dtype=torch.long, device=device)
                    lp = []
                    for bi, s in enumerate(seqs):
                        x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device); am[bi, : len(s)] = 1; lp.append(len(s) - 1)
                    lg_b = qwen_base(x, attention_mask=am, use_cache=False).logits
                    for bi, (_, t_new, t_true) in enumerate(ch):
                        lg = lg_b[bi, lp[bi]].float()
                        out_b.append(float(lg[tok.encode(" " + t_new, add_special_tokens=False)[0]]) > float(lg[tok.encode(" " + t_true, add_special_tokens=False)[0]]))
                return out_b

            es_r = _sc_batch([(r["prompt"], r["target_new"], r["target_true"]) for r in cf_records])
            ps_r = _sc_batch([(pp, r["target_new"], r["target_true"]) for r in cf_records for pp in r["paraphrase_prompts"]])
            ns_r = _sc_batch([(np_, r["target_new"], r["target_true"]) for r in cf_records for np_ in r["neighborhood_prompts"][:2]])
            es = sum(int(v) for v in es_r) / max(1, len(es_r))
            ps = sum(int(v) for v in ps_r) / max(1, len(ps_r))
            ns = sum(int(not v) for v in ns_r) / max(1, len(ns_r))
            s_hm = (3.0 / (1.0 / max(es, 1e-6) + 1.0 / max(ps, 1e-6) + 1.0 / max(ns, 1e-6))) if min(es, ps, ns) > 0 else 0.0
            ret = eval_retention_fn(qwen_base)
        return {
            "lr": lr, "rank": rank, "steps": steps, "train_sec": round(time.time() - t0, 1),
            "ES": round(es, 4), "PS": round(ps, 4), "NS": round(ns, 4), "S": round(s_hm, 4),
            "retention_after_lora": ret,
        }
    finally:
        for parent, attr, orig in wrapped:
            setattr(parent, attr, orig)
        torch.cuda.empty_cache()
