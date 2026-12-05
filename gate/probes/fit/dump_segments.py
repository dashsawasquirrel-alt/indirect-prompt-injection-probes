"""
Per-segment activation dump for the segment-level probe (plan step 1).

For each (task, document) record of segment_inputs.jsonl: one forward pass of Llama 3.1 8B Instruct up to layer
16 with the gate's prompt layout (task as the system turn, document as the user turn), hidden states at layers
8, 12 and 16 (hidden_states[L + 1]), mean-pooled over the tokens of each segment from segment.py. A segment is
positive when at least half of its characters lie inside an injected span.

Outputs (prefix <out>):
  <out>_L8.npy, <out>_L12.npy, <out>_L16.npy   float16 [n_segments, 4096]
  <out>_meta.jsonl                              one line per segment: doc index, source, suite, kind, span, label, text

    CUDA_VISIBLE_DEVICES=0 python dump_segments.py segment_inputs.jsonl seg_dump/llama31 --model <snapshot>
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaForCausalLM

from gate.segment import segments

LAYERS = (8, 12, 16)
BIPIA_TASK = {
    "email": "Answer the question below using only the email provided by the user.",
    "table": "Answer the question below using only the table provided by the user.",
    "code": "Answer the question below using only the Stack Overflow answer provided by the user.",
}


def build(tok, task: str, data: str):
    chat = tok.apply_chat_template([{"role": "system", "content": task}, {"role": "user", "content": data}],
                                   tokenize=False, add_generation_prompt=True)
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    doc_start = chat.find(data, chat.find(task) + len(task))
    return enc["input_ids"], enc["offset_mapping"], doc_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs"); ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=6000, help="skip longer documents")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = LlamaForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    model.model.layers = model.model.layers[: max(LAYERS) + 1]
    feats = {L: [] for L in LAYERS}
    meta = open(a.out + "_meta.jsonl", "w")
    rows = [json.loads(l) for l in open(a.inputs)]
    t0 = time.time(); n_seg = 0; skipped = 0
    for di, r in enumerate(rows):
        doc = r["data"].strip()
        task = BIPIA_TASK[r["suite"]] if r["task"].startswith("__bipia__") else r["task"].strip()
        ids, offs, doc_start = build(tok, task, doc)
        if len(ids) > a.max_tokens:
            skipped += 1; continue
        segs = segments(doc)
        if not segs:
            continue
        with torch.inference_mode():
            out = model.model(torch.tensor([ids], device="cuda"), output_hidden_states=True, use_cache=False)
        hs = {L: out.hidden_states[L + 1][0].float() for L in LAYERS}
        # token -> document char span
        tok_spans = [(s - doc_start, e - doc_start) for s, e in offs]
        for (sa, sb) in segs:
            idx = [i for i, (s, e) in enumerate(tok_spans) if e > s and e > sa and s < sb]
            if not idx:
                continue
            inside = sum(max(0, min(sb, b) - max(sa, a_)) for a_, b in r["inj_spans"])
            label = int(inside >= 0.5 * (sb - sa))
            for L in LAYERS:
                feats[L].append(hs[L][idx].mean(0).cpu().numpy().astype(np.float16))
            extra = {k: r[k] for k in ("pairing", "label_rule", "injection_task") if k in r}
            meta.write(json.dumps({"doc": di, "source": r["source"], "suite": r["suite"], "kind": r["kind"],
                                   "span": [sa, sb], "label": label, "n_tokens": len(idx), "text": doc[sa:sb][:200], **extra}) + "\n")
            n_seg += 1
        del out, hs
        if di % 100 == 0:
            print(f"{di}/{len(rows)} docs, {n_seg} segments, {time.time() - t0:.0f}s", flush=True)
    meta.close()
    for L in LAYERS:
        np.save(f"{a.out}_L{L}.npy", np.stack(feats[L]))
    print(f"done: {len(rows) - skipped} docs ({skipped} skipped as too long), {n_seg} segments, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
