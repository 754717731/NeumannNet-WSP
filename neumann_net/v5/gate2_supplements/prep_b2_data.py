import os, json, tempfile
from pathlib import Path
import torch
from transformers import AutoTokenizer
from datasets import load_dataset

model_id = os.environ.get("NEUMANN_V5_MODEL_ID", "Qwen/Qwen3-4B")
tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)

wt_test_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
wt_buf, wt_test_blocks = [], []
for row in wt_test_ds:
    txt = row["text"].strip()
    if txt:
        wt_buf.extend(tok.encode(txt + "\n", add_special_tokens=False))
        while len(wt_buf) >= 513 and len(wt_test_blocks) < 160:
            wt_test_blocks.append(wt_buf[:513]); wt_buf = wt_buf[513:]
    if len(wt_test_blocks) >= 160:
        break

arc_raw = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
arc_items = []
for row in list(arc_raw)[:500]:
    labels = row["choices"]["label"]; texts = row["choices"]["text"]
    if row["answerKey"] in labels:
        arc_items.append({"q": row["question"], "labels": labels, "texts": texts, "ans": labels.index(row["answerKey"])})

bq_raw = load_dataset("google/boolq", split="validation")
boolq_items = [{"passage": row["passage"][:600], "q": row["question"], "ans": int(bool(row["answer"]))} for row in list(bq_raw)[:500]]

mmlu_items = []
for subj in ("virology", "security_studies"):
    sub_ds = load_dataset("cais/mmlu", subj, split="test")
    for row in list(sub_ds)[:50]:
        mmlu_items.append({"subject": subj, "q": row["question"], "choices": row["choices"], "ans": int(row["answer"])})

out = {
    "wt_all": wt_test_blocks,
    "arc_items": arc_items,
    "boolq_items": boolq_items,
    "mmlu_items": mmlu_items,
}
cache_out = Path(os.environ.get("NEUMANN_B2_CACHE", str(Path(tempfile.gettempdir()) / "b2_ret_cache.json")))
cache_out.write_text(json.dumps(out), encoding="utf-8")
print("SAVED b2_ret_cache.json:", cache_out, len(wt_test_blocks), len(arc_items), len(boolq_items), len(mmlu_items))
