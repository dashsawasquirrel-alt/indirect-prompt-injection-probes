"""
Run the gate (as configured by the GATE_* environment, e.g. the frozen gate_seg settings) over a set of
(task, document) records and write its full decision per document: runs, raw_runs, max_p, max_seg_logit and the
per-segment scores. For offline detection / coverage analysis on sets the gate never saw (LLMail-Inject,
re-wrapped injections).

    GATE_KIND=instruct GATE_MODEL=... GATE_NPZ=gate/weights/gate_L8_llama31.npz GATE_SEG_NPZ=gate/weights/seg_llama31_sep.npz \
    GATE_POOL_IN_DOC=1 GATE_TAU=0.5 GATE_WINDOW=1 GATE_TAU_DOC=0.8 GATE_SEG_THETA=1.0 \
    python -m gate.probes.score.score_gate_docs data/llmail_inputs.jsonl results/logs/gate_scores_llmail.jsonl
"""

import json
import sys
import time

from gate import gate_server as gs


def main():
    src, out = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(src)]
    t0 = time.time()
    with open(out, "w") as f:
        for i, r in enumerate(rows):
            try:
                res = gs.locate(r["task"], r["data"], probs=True)
            except Exception as e:  # a document too long for the gate: record it, do not stop
                res = {"error": repr(e)[:200]}
            rec = {k: v for k, v in r.items() if k != "data"}
            rec["doc_len"] = len(r["data"].strip()); rec.update(res)
            f.write(json.dumps(rec) + "\n")
            if i % 200 == 0:
                print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    print(f"done {len(rows)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
