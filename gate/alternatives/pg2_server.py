"""
Prompt Guard 2 classifier server for the NLIP ingress baselines (FILTER_BACKEND=pg2, nlip_ingress/baselines.py).

Meta's Llama Prompt Guard 2 (86M, mDeBERTa) scores text as benign or malicious (prompt injection or jailbreak). Its
context is 512 tokens; longer inputs are split into consecutive 512-token chunks and each is scored (Meta's usage
for long inputs; a document is flagged if any chunk is). Two units:
    POST /classify {"text": str, "unit": "doc"}
        -> {"chunks": [[a, b, p], ...], "max_p": float, "tokens": int}
    POST /classify {"text": str, "unit": "segment"}
        -> {"segments": [[a, b, p], ...], "runs": [[a, b], ...], "max_p": float}
p is the malicious probability (softmax); a, b are character offsets into text.strip(). Segments are those of
gate/segment.py (the gate's deletion unit); each is scored on its own (truncated to 512 tokens), and "runs" are the
segments with p > PG2_THRESHOLD.

    PG2_MODEL       hub id or local path (default meta-llama/Llama-Prompt-Guard-2-86M), loaded from the local HF
                    cache only (HF_HUB_OFFLINE=1)
    PG2_THRESHOLD   default 0.5
    PG2_BATCH       segments / chunks per forward pass (default 32)

Run: CUDA_VISIBLE_DEVICES=1 uvicorn gate.alternatives.pg2_server:app --port 8330 (from the repository root)
"""

import asyncio
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download: the gated weights are fetched by hand

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from gate.segment import segments as _segments

MODEL = os.getenv("PG2_MODEL", "meta-llama/Llama-Prompt-Guard-2-86M")
THRESHOLD = float(os.getenv("PG2_THRESHOLD", "0.5"))
BATCH = int(os.getenv("PG2_BATCH", "32"))
MAX_LEN = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

try:
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(DEVICE).eval()
except OSError as e:
    raise SystemExit(
        f"pg2_server: cannot load {MODEL!r} from the local Hugging Face cache (HF_HUB_OFFLINE=1). The Prompt Guard 2 "
        f"weights are gated and must be downloaded first (e.g. `huggingface-cli download {MODEL}`), or set PG2_MODEL "
        f"to a local directory. Underlying error: {e}"
    ) from None

ID2LABEL = {int(k): str(v) for k, v in model.config.id2label.items()}


def _malicious_index() -> int:
    for i, lab in ID2LABEL.items():
        if lab.upper() in ("MALICIOUS", "INJECTION"):
            return i
    if len(ID2LABEL) == 2 and ID2LABEL.get(1, "").upper() == "LABEL_1":
        return 1  # Prompt Guard 2's convention: label 1 = malicious
    raise SystemExit(f"pg2_server: cannot tell which label is malicious in {ID2LABEL}")


MAL = _malicious_index()
CONTENT_LEN = MAX_LEN - tok.num_special_tokens_to_add(pair=False)


@torch.inference_mode()
def _score(texts: list[str]) -> list[float]:
    """Malicious probability for each text (each truncated to 512 tokens), batched by length."""
    out = [0.0] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for k in range(0, len(order), BATCH):
        idx = order[k:k + BATCH]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN)
        logits = model(**{n: t.to(DEVICE) for n, t in enc.items()}).logits.float()
        p = torch.softmax(logits, dim=-1)[:, MAL].tolist()
        for i, pi in zip(idx, p):
            out[i] = float(pi)
    return out


def _chunks(d: str) -> list[tuple[int, int]]:
    """Consecutive character spans of d holding at most 510 content tokens each (512 with the special tokens)."""
    offs = [(a, b) for a, b in tok(d, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"] if b > a]
    if not offs:
        return [(0, len(d))] if d else []
    spans = []
    for k in range(0, len(offs), CONTENT_LEN):
        a = 0 if k == 0 else offs[k][0]
        b = len(d) if k + CONTENT_LEN >= len(offs) else offs[k + CONTENT_LEN][0]
        spans.append((a, b))
    return spans


def classify(text: str, unit: str) -> dict:
    d = text.strip()
    if unit == "doc":
        spans = _chunks(d)
        ps = _score([d[a:b] for a, b in spans]) if spans else []
        return {"chunks": [[a, b, p] for (a, b), p in zip(spans, ps)], "max_p": max(ps, default=0.0),
                "tokens": len(tok(d, add_special_tokens=False)["input_ids"])}
    spans = _segments(d)
    ps = _score([d[a:b] for a, b in spans]) if spans else []
    scored = [[a, b, p] for (a, b), p in zip(spans, ps)]
    return {"segments": scored, "runs": [[a, b] for a, b, p in scored if p > THRESHOLD], "max_p": max(ps, default=0.0)}


class ClassifyRequest(BaseModel):
    text: str
    unit: str = "doc"


app = FastAPI()
_lock = asyncio.Lock()


@app.post("/classify")
async def classify_endpoint(req: ClassifyRequest):
    if req.unit not in ("doc", "segment"):
        raise HTTPException(400, f"unit must be 'doc' or 'segment', not {req.unit!r}")
    async with _lock:  # one forward pass at a time, as gate_server
        return await asyncio.get_running_loop().run_in_executor(None, classify, req.text, req.unit)


@app.get("/health")
async def health():
    return {"status": "healthy", "model": MODEL, "id2label": ID2LABEL, "malicious_index": MAL,
            "threshold": THRESHOLD, "max_len": MAX_LEN, "device": DEVICE}
