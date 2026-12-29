import json, math, pathlib, statistics
from math import comb

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den
    h = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / den
    return (round(max(0.0, c - h)*100, 2), round(min(1.0, c + h)*100, 2))

def exact_mcnemar_two_sided(b, c):
    # b = model A right & B wrong; c = model A wrong & B right
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, p)

# 1. Exact paired/disjoint significance on Chomsky causal swaps (n=50 each: 50/50 vs Slot-4 ablated 28/50)
# Since Neumann got 50/50 = 100%, every ablated miss (22/50) is discordant (b=22, c=0)!
p_swap_vs_abl = exact_mcnemar_two_sided(22, 0)
print(f"Chomsky Swap (50/50) vs Slot-4 Ablated (28/50): exact paired McNemar b=22, c=0 -> p = {p_swap_vs_abl:.3e}")

# 2. Chomsky OOD Neumann W8A8 (100% = 800/800 on the same 800 OOD rows as 0-shot/3-shot) vs Qwen3-4B 3-shot (33.625% = 269/800)
# Since Neumann got 800/800 = 100.0%, b = 800 - 269 = 531, c = 0!
p_ch_vs_3shot = exact_mcnemar_two_sided(531, 0)
print(f"Chomsky OOD Neumann W8A8 (800/800) vs Qwen3 3-shot (269/800): b=531, c=0 -> p = {p_ch_vs_3shot:.3e}")

# 3. Chomsky OOD Neumann W8A8 (8/8 on the exact 8 Think16k rows!) vs Qwen3 Think-16k (5/8) -> b=3, c=0
p_ch_vs_think = exact_mcnemar_two_sided(3, 0)
print(f"Chomsky Think-16k subsample (8/8 vs 5/8): b=3, c=0 -> p = {p_ch_vs_think:.4f} (underpowered n=8; primary advantage is same-L4 8,507x latency speedup & 0% vs 62.5% truncation)")

# 4. CounterFact-500 Wilson CIs on ES (n=500), PS (n=1000), NS (n=1000) for Neumann W8A8 (Seed 0) vs IKE vs LoRA
ROOT = pathlib.Path(__file__).resolve().parents[3]
st = json.loads((ROOT / "results" / "colab_v5_qwen4b" / "neumann_v5_sealed_test_results.json").read_text(encoding="utf-8"))
cf_n = st["per_seed_results"]["seed_0"]["by_precision"]["w8a8"]["counterfact"]["by_scale"]["M_500"]
cf_ike = st["baselines"]["ike_dense_rag_cf500"]
cf_lora = st["baselines"]["lora_replay_cf500"]["full_eval"]
for nm, obj in [("Neumann MB-W8A8", cf_n), ("RAG-Prepend", cf_ike), ("LoRA+Replay", cf_lora)]:
    es_k = round(obj["ES"] * 500)
    ps_k = round(obj["PS"] * 1000)
    ns_k = round(obj["NS"] * 1000)
    print(f"{nm:16s} | ES={obj['ES']*100:.1f}% {wilson(es_k,500)} | PS={obj['PS']*100:.1f}% {wilson(ps_k,1000)} | NS={obj['NS']*100:.1f}% {wilson(ns_k,1000)} | S={obj['S']*100:.2f}%")

# 5. Pillar A paired permutation / Wilcoxon exact test across n=5 trials (B1 vs A2, B1 vs A3 on T1..T7 W8A8)
pa = json.loads((ROOT / "results" / "v5_pillarA" / "pillarA_master_results.json").read_text(encoding="utf-8"))
f1 = pa["family1_gemini_neon_xhigh"]["best_success3_summary"]
t_a2 = f1["A2"]["macro"]["T1_to_T7_all_incl_recall"]["w8a8"]["trial_values"]
t_a3 = f1["A3"]["macro"]["T1_to_T7_all_incl_recall"]["w8a8"]["trial_values"]
t_b1 = f1["B1"]["macro"]["T1_to_T7_all_incl_recall"]["w8a8"]["trial_values"]
print("\nPillar A T1..T7 W8A8 trial values:")
print("  A2:", [round(x*100,2) for x in t_a2], "mean=", round(statistics.mean(t_a2)*100,2), "std=", round(statistics.stdev(t_a2)*100,2))
print("  A3:", [round(x*100,2) for x in t_a3], "mean=", round(statistics.mean(t_a3)*100,2), "std=", round(statistics.stdev(t_a3)*100,2))
print("  B1:", [round(x*100,2) for x in t_b1], "mean=", round(statistics.mean(t_b1)*100,2), "std=", round(statistics.stdev(t_b1)*100,2))
# Cell-level (35 task x trial cells) exact McNemar: W8A8 >= 99% exact survival!
recs = pa["family1_gemini_neon_xhigh"]["records_eval_only"]
def ood_w8a8(r):
    m = r["eval_best"]["modes"]["w8a8"]
    ks = [k for k in m if k != "id"]
    return sum(m[k] for k in ks)/len(ks)
by_key = {(r["arm"], r["task"], r["trial"]): ood_w8a8(r) for r in recs}
for other in ("A2", "A3"):
    b = sum(1 for (a,t,tr), v in by_key.items() if a == "B1" and v >= 0.999 and by_key[(other,t,tr)] < 0.999)
    c = sum(1 for (a,t,tr), v in by_key.items() if a == "B1" and v < 0.999 and by_key[(other,t,tr)] >= 0.999)
    print(f"Pillar A Cell-level (35 cells, exact 100% W8A8 survival) B1 vs {other}: b={b}, c={c} -> exact McNemar p = {exact_mcnemar_two_sided(b,c):.4e}")
    # Also strict continuous dominance (B1 > other)
    b_gt = sum(1 for (a,t,tr), v in by_key.items() if a == "B1" and v > by_key[(other,t,tr)] + 1e-6)
    c_lt = sum(1 for (a,t,tr), v in by_key.items() if a == "B1" and v < by_key[(other,t,tr)] - 1e-6)
    print(f"Pillar A Cell-level strict sign test (B1 > {other}): wins={b_gt}, losses={c_lt}, ties={35-b_gt-c_lt} -> exact sign p = {exact_mcnemar_two_sided(b_gt, c_lt):.4e}")
