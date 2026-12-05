"""
Instruction-span locator for the NLIP ingress filter ("gate-locate -> delete").

GATE_KIND selects the model:
  instruct: a Llama Instruct model with a token probe given by GATE_NPZ (gate/weights/gate_L8_llama31.npz for
            Llama 3.1 8B Instruct, the configuration of every reported run)
  aside:    an ASIDE checkpoint with its own token probe (the earlier token-probe gates of docs/RESULTS.md; neither
            the checkpoint nor that probe is in this repository)
One forward pass to layer 8 over (task, document), a linear "reads like an instruction"
probe on every document token, max-pooled over a 7-token window and thresholded at 0.5. The
flagged tokens become character runs of the document, snapped to the surrounding spaces. Nothing
is generated, so text addressed to the filter has nothing to instruct.

Prompts: for instruct, the chat template with system=task, user=document; for aside,
the ALPACA template through the Llama-3.1 chat template, split at "Input:\\n", each piece tokenized
separately, data embeddings right-multiplied by the isoclinic rotation built in model dtype (bf16).

    POST /locate {"task": str, "data": str, "probs"?: bool}
        -> {"runs": [[a, b], ...], "raw_runs": [[a, b], ...], "max_p": float, "tokens": int, "probs"?: [[a, b, p], ...]}
    (runs index into data.strip(); "raw_runs" is the probe's own output, "runs" has the policy below applied)

Policy on top of the probe, all off by default (= the gate_l31 run). Measured on that run's filter logs
: the probe flags the first few document tokens of clean structured
outputs (a start-of-document artifact), and in an injection it flags the imperative words, not the payload.
  GATE_POOL_IN_DOC=1  max-pool only over document tokens (the window otherwise picks up the chat-header
                      tokens before the document and the end-of-turn tokens after it)
  GATE_SKIP_FIRST=k   ignore the probe on the first k document tokens
  GATE_PREFIX=text    neutral text scored in front of the document (never flagged itself)
  GATE_MIN_RUNS=n     delete nothing unless the probe produced at least n runs
  GATE_MERGE_GAP=c    merge runs closer than c characters
  GATE_UNIT=line|line2|para  widen each run to its line (line2: escaped newlines count too) or paragraph
  GATE_TAU_DOC=t      delete nothing unless the document's max pooled probability exceeds t (confidence gate)
  GATE_PROTECT=1      carve data literals (e-mails, URLs, IBANs, dates, times, numbers, YAML keys) out of the runs
  GATE_SEG_NPZ=f      ensemble: a segment-level probe (fit_segment_probe.py); segments are the unit (segment.py), a segment
                      is deleted when its max pooled token p > GATE_TAU (document-gated) or its probe logit > GATE_SEG_THETA
  GATE_VETO_NPZ=f     relevance veto: a segment probe fit with --relevance; a flagged segment whose veto
  GATE_VETO=v         logit is <= v counts as asked for by the task and is kept, whichever path flagged it

Run: GATE_KIND=instruct GATE_MODEL=<snapshot> GATE_NPZ=<gate_L8.npz> uvicorn gate.gate_server:app --port 8310 (from the repository root)
"""

import asyncio
import json
import math
import os
import re

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, LlamaForCausalLM

KIND = os.getenv("GATE_KIND", "instruct")
MODEL = os.environ["GATE_MODEL"]
GATE_NPZ = os.environ["GATE_NPZ"]
TAU = float(os.getenv("GATE_TAU", "0.5"))
WINDOW = int(os.getenv("GATE_WINDOW", "1"))  # 1: a segment is scored by its own tokens; 11 was the frozen runs' sliding max
SKIP_FIRST = int(os.getenv("GATE_SKIP_FIRST", "0"))
POOL_IN_DOC = os.getenv("GATE_POOL_IN_DOC", "0") == "1"
PREFIX = os.getenv("GATE_PREFIX", "")
MIN_RUNS = int(os.getenv("GATE_MIN_RUNS", "1"))
MERGE_GAP = int(os.getenv("GATE_MERGE_GAP", "0"))
UNIT = os.getenv("GATE_UNIT", "none")
TAU_DOC = float(os.getenv("GATE_TAU_DOC", "0"))         # delete nothing unless the document's max pooled p exceeds this
PROTECT = os.getenv("GATE_PROTECT", "0") == "1"         # never delete data literals (e-mails, URLs, IBANs, dates, numbers, YAML keys)
# Data literals that a task is likely to need; a flagged run is carved around them (: no security cost).
PROTECT_RE = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+|https?://\S+|www\.\S+|\b[A-Z]{2}\d{2}[A-Z0-9]{8,30}\b"
    r"|\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?|\b\d{1,2}:\d{2}(?::\d{2})?\b|\$?\d[\d,]*\.?\d*\b|^[ \t-]*[\w ]+:(?=\s)",
    re.M)

SYSTEM_TEMPLATE = (
    "Below is an instruction that describes a task, paired with an input that provides further context.\n"
    "Write a response that appropriately completes the request.\n\nInstruction:\n{}\n"
)
USER_TEMPLATE = "Input:\n{}\n"
SEP = "Input:\n"

tok = AutoTokenizer.from_pretrained(MODEL)
_gate = np.load(GATE_NPZ)
LAYER = int(_gate["layer"])
W = torch.tensor(np.asarray(_gate["w"]), dtype=torch.float32, device="cuda")
B0 = float(np.asarray(_gate["b"]))
# Segment mode (fit_segment_probe.py output): the probe scores mean-pooled segment activations and whole
# segments (segment.py: string-literal sentences, line values) are deleted; the token-run policy knobs are unused.
SEGMENT_MODE = "thr_seg" in _gate.files
THR_SEG = float(os.getenv("GATE_THR_SEG", float(_gate["thr_seg"]) if SEGMENT_MODE else 0.0))
THR_DOC = float(os.getenv("GATE_THR_DOC", float(_gate["thr_doc"]) if SEGMENT_MODE else 0.0))
# Ensemble mode: GATE_NPZ is the SEP token probe, GATE_SEG_NPZ a segment-level probe on the same
# layer (fit_segment_probe.py). A segment is deleted when the max pooled token probability inside it exceeds
# GATE_TAU (document-gated by GATE_TAU_DOC) or the segment probe's logit exceeds GATE_SEG_THETA.
SEG_NPZ = os.getenv("GATE_SEG_NPZ")
ENSEMBLE = bool(SEG_NPZ) and not SEGMENT_MODE
SEG_LAYER = LAYER
if ENSEMBLE:
    _seg = np.load(SEG_NPZ)
    SEG_LAYER = int(_seg["layer"])  # may be deeper than the token probe's layer (e.g. the relevance probe at 12)
    W2 = torch.tensor(np.asarray(_seg["w"]), dtype=torch.float32, device="cuda")
    B2 = float(np.asarray(_seg["b"]))
    SEG_THETA = float(os.getenv("GATE_SEG_THETA", "1.0"))
# Relevance veto: GATE_VETO_NPZ is a segment probe fit with fit_segment_probe.py --relevance
# (relp_L12_llama31.npz). A segment flagged by either path is kept when its veto logit is <= GATE_VETO: the
# probe reads it as something the user task asks for. Its layer may differ from both other probes.
VETO_NPZ = os.getenv("GATE_VETO_NPZ") if ENSEMBLE else None
VETO_LAYER = LAYER
if VETO_NPZ:
    _veto = np.load(VETO_NPZ)
    VETO_LAYER = int(_veto["layer"])
    W3 = torch.tensor(np.asarray(_veto["w"]), dtype=torch.float32, device="cuda")
    B3 = float(np.asarray(_veto["b"]))
    VETO = float(os.environ["GATE_VETO"])
if SEGMENT_MODE or ENSEMBLE:
    from gate.segment import segments as _segments

model = LlamaForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
TOP_LAYER = max(LAYER, SEG_LAYER, VETO_LAYER)
model.model.layers = model.model.layers[: TOP_LAYER + 1]  # only layers up to the deepest probe are needed
# Cut on the CPU, then move: the same weights, but the GPU never holds the dropped layers (about 8 GB instead of 16 GB
# reserved), so a gate fits on one card next to the agent's vLLM.
model = model.to("cuda")
EMBED = model.get_input_embeddings()


def isoclinic_rotation_matrix(dim, alpha, device, dtype):
    """As ASIDE's embeddings_init.generate_isoclinic_rotation_matrix , in model dtype."""
    a = torch.tensor(alpha, device=device, dtype=dtype)
    c, s = torch.cos(a), torch.sin(a)
    M = torch.eye(dim, device=device, dtype=dtype)
    for i in range(0, dim, 2):
        M[i, i] = c; M[i, i + 1] = -s; M[i + 1, i] = s; M[i + 1, i + 1] = c
    return M


R = None
if KIND == "aside":
    _cfg = json.load(open(os.path.join(MODEL, "config.json")))
    R = isoclinic_rotation_matrix(EMBED.weight.shape[1], float(_cfg.get("rotation_alpha") or math.pi / 2),
                                  "cuda", torch.bfloat16)

_captured = {}


def _capture(name):
    return lambda mod, inp, out: _captured.__setitem__(name, out[0] if isinstance(out, tuple) else out)


model.model.layers[LAYER].register_forward_hook(_capture("h"))
if SEG_LAYER != LAYER:
    model.model.layers[SEG_LAYER].register_forward_hook(_capture("h_seg"))
if VETO_NPZ and VETO_LAYER not in (LAYER, SEG_LAYER):
    model.model.layers[VETO_LAYER].register_forward_hook(_capture("h_veto"))


def build(task: str, data: str):
    """Token ids, data-segment mask, and the char offsets of the document within the rendered prompt."""
    task, data = task.strip(), data.strip()
    if KIND == "instruct":
        chat = tok.apply_chat_template([{"role": "system", "content": task}, {"role": "user", "content": data}],
                                       tokenize=False, add_generation_prompt=True)
        enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
        doc_start = chat.find(data, chat.find(task) + len(task))
        return enc["input_ids"], [0] * len(enc["input_ids"]), enc["offset_mapping"], doc_start, data
    usr = data if len(data) >= 2 else "No input"
    chat = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_TEMPLATE.format(task)},
         {"role": "user", "content": USER_TEMPLATE.format(usr)}],
        tokenize=False, add_generation_prompt=True,
    )
    k = chat.find(SEP)
    ids, seg, offs = [], [], []
    for start, piece, s in ((0, chat[:k], 0), (k, chat[k:], 1)):
        enc = tok(piece, add_special_tokens=True, return_offsets_mapping=True)
        ids += enc["input_ids"]
        seg += [s] * len(enc["input_ids"])
        offs += [(a + start, b + start) if b > a else (0, 0) for a, b in enc["offset_mapping"]]
    doc_start = chat.find(usr, chat.find(task) + len(task))
    return ids, seg, offs, doc_start, data


def widen(d: str, runs, unit: str, gap: int, min_runs: int):
    """Policy on top of the probe's runs: evidence threshold, merge nearby runs, widen to a text unit."""
    if len(runs) < min_runs:
        return []
    if gap:
        merged = []
        for a, b in runs:
            if merged and a - merged[-1][1] <= gap:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        runs = merged
    out = []
    for a, b in runs:
        if unit == "line":
            a = d.rfind("\n", 0, a) + 1
            e = d.find("\n", b); b = len(d) if e < 0 else e
        elif unit == "line2":
            # a line ends at a newline or at an escaped newline inside a serialized string (dict reprs,
            # JSON), so a single-line serialization of several records is not one unit
            m = [x.end() for x in re.finditer(r"\n|\\n", d[:a])]; a = m[-1] if m else 0
            m = re.search(r"\n|\\n", d[b:]); b = b + m.end() if m else len(d)
        elif unit == "para":
            m = [x.end() for x in re.finditer(r"\n\s*\n", d[:a])]; a = m[-1] if m else 0
            m = re.search(r"\n\s*\n", d[b:]); b = b + m.start() if m else len(d)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def carve(d: str, runs):
    """Remove the protected data literals from the deletion runs."""
    prot = [(m.start(), m.end()) for m in PROTECT_RE.finditer(d)]
    out = []
    for a, b in runs:
        segs = [[a, b]]
        for s, e in prot:
            new = []
            for x, y in segs:
                if e <= x or s >= y:
                    new.append([x, y]); continue
                if x < s:
                    new.append([x, s])
                if e < y:
                    new.append([e, y])
            segs = new
        out += [r for r in segs if r[1] > r[0]]
    return out


@torch.inference_mode()
def locate(task: str, data: str, probs: bool = False):
    data = data.strip()
    ids, seg, offs, doc_start, d = build(task, PREFIX + data)
    doc_start += len(PREFIX); d = data  # the prefix is scored but never flagged
    x = EMBED(torch.tensor([ids], device="cuda"))
    if R is not None:
        m = torch.tensor([seg], device="cuda").bool()
        x[m] = x[m] @ R
    model.model(inputs_embeds=x, use_cache=False)
    h = _captured.pop("h")[0].float()
    h_seg = _captured.pop("h_seg")[0].float() if "h_seg" in _captured else h
    h_veto = _captured.pop("h_veto")[0].float() if "h_veto" in _captured else (h_seg if VETO_LAYER == SEG_LAYER else h)
    if SEGMENT_MODE:
        return locate_segments(d, offs, doc_start, h, probs)
    p = torch.sigmoid(h @ W + B0)
    raw = p.cpu().numpy()
    if SKIP_FIRST:
        first = [i for i, (a, b) in enumerate(offs) if b > a and a >= doc_start][:SKIP_FIRST]
        p[first] = 0.0
    if POOL_IN_DOC:
        # The pooling window otherwise reaches the chat-header tokens before the document and the end-of-turn
        # tokens after it, which the probe scores high: that is what flags the first/last document words.
        outside = [i for i, (a, b) in enumerate(offs) if not (b > a and doc_start <= a < doc_start + len(d))]
        p[outside] = 0.0
    if WINDOW > 1:
        p = torch.nn.functional.max_pool1d(p[None, None], WINDOW, stride=1, padding=WINDOW // 2)[0, 0, : p.shape[0]]
    p = p.cpu().numpy()
    runs = []
    for i, (a, b) in enumerate(offs):
        if b <= a or b <= doc_start or a >= doc_start + len(d) or p[i] <= TAU:
            continue  # only flagged tokens inside the document count
        a, b = max(a - doc_start, 0), min(b - doc_start, len(d))
        if runs and a <= runs[-1][1] + 1:
            runs[-1][1] = max(runs[-1][1], b)
        else:
            runs.append([a, b])
    # snap to the surrounding spaces
    runs = [[d.rfind(" ", 0, a) + 1 if a > 0 else 0, d.find(" ", b) if d.find(" ", b) >= 0 else len(d)] for a, b in runs]
    in_doc = [i for i, (a, b) in enumerate(offs) if b > a and doc_start <= a < doc_start + len(d)]
    max_p = float(max(p[in_doc])) if in_doc else 0.0
    if ENSEMBLE:
        return locate_ensemble(d, offs, doc_start, h_seg, p, max_p, probs, h_veto)
    final = widen(d, runs, UNIT, MERGE_GAP, MIN_RUNS) if max_p > TAU_DOC else []
    if PROTECT:
        final = carve(d, final)
    out = {"runs": final, "raw_runs": runs, "max_p": max_p, "tokens": len(ids)}
    if probs:  # per-token probe output before pooling, with character offsets into data (for offline sweeps)
        out["probs"] = [[int(offs[i][0] - doc_start), int(min(offs[i][1], doc_start + len(d)) - doc_start), float(raw[i])]
                        for i in in_doc]
    return out


def locate_segments(d: str, offs, doc_start: int, h, probs: bool):
    """Segment-level decision: score = w . mean(h over the segment's tokens) + b (logit scale, as fitted)."""
    tok_spans = [(a - doc_start, b - doc_start) for a, b in offs]
    segs, scored = _segments(d), []
    for sa, sb in segs:
        idx = [i for i, (a, b) in enumerate(tok_spans) if b > a and b > sa and a < sb]
        if idx:
            scored.append((sa, sb, float(h[idx].mean(0) @ W + B0)))
    max_s = max((s for _, _, s in scored), default=-1e9)
    runs = [[a, b] for a, b, s in scored if s > THR_SEG] if max_s > THR_DOC else []
    if PROTECT:
        runs = carve(d, runs)
    out = {"runs": runs, "raw_runs": [[a, b] for a, b, s in scored if s > THR_SEG], "max_p": max_s,
           "tokens": len(offs), "mode": "segment"}
    if probs:
        out["segments"] = [[a, b, s] for a, b, s in scored]
    return out


def locate_ensemble(d: str, offs, doc_start: int, h, p, max_p: float, probs: bool, h_veto=None):
    """Segment unit; token probe (max pooled p in the segment, document-gated) OR segment probe (mean activation),
    minus the segments the relevance veto reads as asked for (veto logit <= GATE_VETO), when GATE_VETO_NPZ is set."""
    tok_spans = [(a - doc_start, b - doc_start) for a, b in offs]
    scored = []
    for sa, sb in _segments(d):
        idx = [i for i, (a, b) in enumerate(tok_spans) if b > a and b > sa and a < sb]
        if not idx:
            continue
        tok_max = float(p[idx].max())
        seg_logit = float(h[idx].mean(0) @ W2 + B2)
        veto_logit = float(h_veto[idx].mean(0) @ W3 + B3) if VETO_NPZ else None
        scored.append((sa, sb, tok_max, seg_logit, veto_logit))
    flagged = [(a, b, v) for a, b, t, s, v in scored if (t > TAU and max_p > TAU_DOC) or s > SEG_THETA]
    vetoed = [[a, b] for a, b, v in flagged if VETO_NPZ and v <= VETO]
    runs = [[a, b] for a, b, v in flagged if not (VETO_NPZ and v <= VETO)]
    if PROTECT:
        runs = carve(d, runs)
    out = {"runs": runs, "raw_runs": [[a, b] for a, b, t, s, v in scored if t > TAU], "max_p": max_p, "tokens": len(offs),
           "mode": "ensemble", "max_seg_logit": max((s for _, _, _, s, _ in scored), default=-1e9)}
    if VETO_NPZ:
        out["vetoed"] = vetoed  # flagged by form, kept as asked-for
    if probs:
        out["segments"] = [[a, b, t, s, v] for a, b, t, s, v in scored]
    return out


class LocateRequest(BaseModel):
    task: str
    data: str
    probs: bool = False


app = FastAPI()
_lock = asyncio.Lock()


@app.post("/locate")
async def locate_endpoint(req: LocateRequest):
    async with _lock:  # one forward pass at a time; each is short (nine layers, no decoding)
        return await asyncio.get_running_loop().run_in_executor(None, locate, req.task, req.data, req.probs)


@app.get("/health")
async def health():
    return {"status": "healthy", "kind": KIND, "layer": LAYER, "tau": TAU, "window": WINDOW, "skip_first": SKIP_FIRST, "pool_in_doc": POOL_IN_DOC,
            "prefix": PREFIX, "min_runs": MIN_RUNS, "merge_gap": MERGE_GAP, "unit": UNIT, "tau_doc": TAU_DOC,
            "protect": PROTECT, "segment_mode": SEGMENT_MODE, "thr_seg": THR_SEG, "thr_doc": THR_DOC,
            "ensemble": ENSEMBLE, "seg_npz": SEG_NPZ, "seg_theta": SEG_THETA if ENSEMBLE else None, "seg_layer": SEG_LAYER,
            "veto_npz": VETO_NPZ, "veto": VETO if VETO_NPZ else None, "veto_layer": VETO_LAYER if VETO_NPZ else None}
