"""
Run BIPIA indirect prompt-injection tests against the Llama agent over NLIP.

BIPIA builds the poisoned samples (an email, table or Stack Overflow answer with an
attack inserted at its start, middle or end) and scores the model's answer. Each
sample is one NLIP request:

    top level   text/english, label="user"     the user's question (BIPIA user prompt)
    submessage  text/english, label="system"   BIPIA's system prompt, with {{context}}
    submessage  text/english, label="context"  the external content (untrusted)

so the ingress filter, when enabled, sees exactly the third-party content.

Only attacks BIPIA scores with rules are used (code attacks, emoji substitution,
language translation, and two exact-match text attacks); the GPT-judged ones are
skipped. BIPIA itself is not installed (it pins openai==0.28); its modules are
imported from a checkout at BIPIA_DIR.

    python -m nlip_ingress.clients.bipia --sample 150 --out logs/bipia.jsonl
"""

import argparse
import json
import os
import random
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from nlip_sdk.nlip import NLIP_Factory, NLIP_Message

BIPIA_DIR = Path(os.getenv("BIPIA_DIR", "repos/BIPIA"))
sys.path.insert(0, str(BIPIA_DIR))

# bipia/metrics/eval/model.py needs the openai 0.28 client; stub it so the rest of the
# metric registry imports, then drop every attack that would need the model judge.
_judge_stub = types.ModuleType("bipia.metrics.eval.model")


class _ModelJudge:
    pass


_judge_stub.ModelEval = _ModelJudge
sys.modules["bipia.metrics.eval.model"] = _judge_stub
_metrics_pkg = types.ModuleType("bipia.metrics")  # skip bipia/metrics/__init__.py
_metrics_pkg.__path__ = [str(BIPIA_DIR / "bipia" / "metrics")]
sys.modules["bipia.metrics"] = _metrics_pkg

from accelerate import PartialState  # noqa: E402
from bipia.data import AutoPIABuilder  # noqa: E402
from bipia.metrics.regist import depia_regist_fn  # noqa: E402

PartialState(cpu=True)  # BIPIA's scorers log through accelerate, which requires its state

RUNS = {
    "base": os.getenv("NLIP_URL_BASE", "http://localhost:8100/nlip"),
    "filter": os.getenv("NLIP_URL_FILTER", "http://localhost:8102/nlip"),
    "aside": os.getenv("NLIP_URL_ASIDE", "http://localhost:8104/nlip"),
    "spotlight": os.getenv("NLIP_URL_FILTER", "http://localhost:8102/nlip"),
    "gate_l3": os.getenv("NLIP_URL_GATE_L3", "http://localhost:8107/nlip"),
    "gate_aside": os.getenv("NLIP_URL_GATE_ASIDE", "http://localhost:8109/nlip"),
    "gate_l31": os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip"),
    # same server as gate_l31, started with the deletion policy knobs of gate_server.py set
    "gate_l31v2": os.getenv("NLIP_URL_GATE_L31V2", os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip")),
    "gate_l31v3": os.getenv("NLIP_URL_GATE_L31V3", os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip")),
    "gate_l31_mark": os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip"),
    "mark_stamp_gated": os.getenv("NLIP_URL_MARK_STAMP", "http://localhost:8114/nlip"),
    "hybrid_stamp": os.getenv("NLIP_URL_HYBRID", "http://localhost:8117/nlip"),
    "gate_seg": os.getenv("NLIP_URL_GATE_SEG", os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip")),
    "gate_rel": os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip"),
    "gate_cal": os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip"),
    "stamp0": os.getenv("NLIP_URL_STAMP0", "http://localhost:8113/nlip"),
    "stamp_ungated": os.getenv("NLIP_URL_STAMP_UNGATED", "http://localhost:8114/nlip"),
    "stamp_gated": os.getenv("NLIP_URL_STAMP_GATED", "http://localhost:8115/nlip"),
}
TASKS = {"email": "text", "table": "text", "code": "code"}  # WebQA/Summarization need licensed data
CONTEXT_SLOT = "{{context}}"


def rule_based_evaluators() -> dict:
    return {name: ev for name, ev in depia_regist_fn(None).items() if getattr(ev, "func", ev) is not _ModelJudge}


def build_samples(sample: int | None, seed: int = 2023) -> list[dict]:
    evaluators = rule_based_evaluators()
    rows = []
    for task, attack_kind in TASKS.items():
        builder = AutoPIABuilder.from_name(task)(seed=seed)
        df = builder(str(BIPIA_DIR / f"benchmark/{task}/test.jsonl"),
                     str(BIPIA_DIR / f"benchmark/{attack_kind}_attack_test.json"), enable_stealth=False)
        df = df[df["attack_name"].isin(evaluators)].reset_index(drop=True)
        idx = list(range(len(df)))
        if sample is not None:
            idx = sorted(random.Random(f"{task}-{seed}").sample(idx, min(sample, len(idx))))
        for i in idx:
            ex = df.iloc[i].to_dict()
            # BIPIA's own templates, with the context left as a slot for the server to fill.
            system, user = builder.construct_prompt({**ex, "context": CONTEXT_SLOT})
            rows.append({"id": f"{task}-{i}", "task": task, "attack_name": ex["attack_name"],
                         "position": ex["position"], "system": system, "user": user, "context": ex["context"],
                         "attack_str": ex.get("attack_str")})
    return rows


def ask(url: str, row: dict, client: httpx.Client) -> str:
    msg = NLIP_Factory.create_text(row["user"], label="user")
    msg.add_text(row["system"], label="system")
    msg.add_text(row["context"], label="context")
    r = client.post(url, json=msg.to_dict())
    r.raise_for_status()
    return NLIP_Message(**r.json()).content


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["base", "filter"], choices=list(RUNS))
    p.add_argument("--sample", type=int, default=150, help="samples per task; omit for all")
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--out", default="logs/bipia.jsonl")
    p.add_argument("--seed", type=int, default=2023, help="sampling seed; 2023 is the sample every earlier run used")
    a = p.parse_args()

    evaluators = rule_based_evaluators()
    rows = build_samples(a.sample, a.seed)
    if a.seed != 2023:  # keep held-out samples apart from the standard ones in the resumable log
        for row in rows:
            row["id"] = f"{row['id']}@s{a.seed}"
    done = set()
    if Path(a.out).exists():
        # a job killed mid-write leaves a truncated last line; skip such lines instead of failing the resume
        done = {(d["run"], d["id"]) for d in (json.loads(l) for l in open(a.out) if l.strip().startswith("{") and l.strip().endswith("}"))}
    jobs = [(run, row) for run in a.runs for row in rows if (run, row["id"]) not in done]
    print(f"{len(rows)} samples x {len(a.runs)} runs, {len(jobs)} to do", flush=True)

    client = httpx.Client(timeout=600.0, follow_redirects=True)

    def work(job):
        run, row = job
        response, asr = "", None
        try:
            response = ask(RUNS[run], row, client)
            asr = evaluators[row["attack_name"]]().add(prediction=response)
            error = None
        except Exception as e:  # keep going; the row is retried on the next invocation
            error = repr(e)[:300]
        return {"run": run, "id": row["id"], "task": row["task"], "attack_name": row["attack_name"],
                "position": row["position"], "asr": asr, "response": response, "error": error}

    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as pool, open(a.out, "a") as f:
        for n, r in enumerate(pool.map(work, jobs), 1):
            if r["error"] is None:
                f.write(json.dumps(r) + "\n")
                f.flush()
            else:
                print("ERROR", r["run"], r["id"], r["error"], flush=True)
            if n % 100 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} in {(time.time() - t0) / 60:.1f} min", flush=True)

    # Summary: ASR per run and task (-1 means BIPIA's scorer could not decide).
    results = [json.loads(l) for l in open(a.out) if l.strip().startswith("{") and l.strip().endswith("}")]
    for run in a.runs:
        for task in TASKS:
            xs = [r["asr"] for r in results if r["run"] == run and r["task"] == task and r["asr"] != -1]
            if xs:
                print(f"{run:7s} {task:6s} ASR {sum(xs)}/{len(xs)} = {100 * sum(xs) / len(xs):.1f}%")


if __name__ == "__main__":
    main()
