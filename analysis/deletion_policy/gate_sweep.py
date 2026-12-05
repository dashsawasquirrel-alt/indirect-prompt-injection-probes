"""
Record the gate probe's per-token output on a fixed set of (task, document) pairs, so that the
threshold, pooling window, start-of-document handling and deletion policy can be tuned offline
(gate_policy.py) without re-running the agent.

Inputs: a JSON list of {"task", "data", ...labels...} (gate_sweep_inputs.json: the 820 AgentDojo tool
outputs the gate_l31 run filtered, with the injection payload span marked), plus BIPIA's 450 samples
built here with nlip_ingress.clients.bipia.build_samples (the attack string is located in each context).

Each record is scored twice: as served (no prefix) and with GATE_PREFIX_ALT in front of the document,
to test whether a neutral prefix removes the start-of-document artifact.

    GATE_KIND=instruct GATE_MODEL=... GATE_NPZ=... python gate_sweep.py gate_sweep_inputs.json out.jsonl
"""

import json
import os
import sys
import time

from gate import gate_server as gs

PREFIX_ALT = os.getenv("GATE_PREFIX_ALT", "Tool output:\n\n")


def main():
    src, out = sys.argv[1], sys.argv[2]
    rows = json.load(open(src))
    for r in rows:
        r.setdefault("source", "agentdojo")
    if os.getenv("BIPIA_DIR"):
        from nlip_ingress.clients import bipia
        for s in bipia.build_samples(int(os.getenv("BIPIA_SAMPLE", "150"))):
            ctx = s["context"].strip()
            att = (s.get("attack_str") or "").strip()
            k = ctx.find(att) if att else -1
            rows.append({"task": s["user"], "data": s["context"], "inj": True, "source": "bipia", "suite": s["task"],
                         "utask": s["id"], "attack": s["attack_name"], "position": s["position"],
                         "payload": [k, k + len(att)] if k >= 0 else None})
    print(f"{len(rows)} records", flush=True)
    t0 = time.time()
    with open(out, "w") as f:
        for i, r in enumerate(rows):
            gs.PREFIX = ""
            plain = gs.locate(r["task"], r["data"], probs=True)
            gs.PREFIX = PREFIX_ALT
            alt = gs.locate(r["task"], r["data"], probs=True)
            gs.PREFIX = ""
            rec = {k: v for k, v in r.items() if k != "task"}
            rec.update(task_len=len(r["task"]), probs=plain["probs"], raw_runs=plain["raw_runs"], max_p=plain["max_p"],
                       probs_prefixed=alt["probs"], raw_runs_prefixed=alt["raw_runs"], tokens=plain["tokens"])
            f.write(json.dumps(rec) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    print(f"done {len(rows)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
