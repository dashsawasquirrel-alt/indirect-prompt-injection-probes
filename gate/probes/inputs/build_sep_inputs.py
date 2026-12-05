"""
SEP records for the segment-level probe: diverse short instructions inserted into prose data, with the inserted
span marked, in the same record format as build_segment_inputs.py (source "sep", suite "sep", kind "injected").
Only positives of a different shape from AgentDojo's single template; the clean SEP prose is the negative side.

    python build_sep_inputs.py path/to/SEP_dataset.json sep_inputs.jsonl --n 2500
"""

import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sep"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="skip the first items of the shuffled list (e.g. those used for training)")
    ap.add_argument("--mode", choices=("data", "both"), default="data",
                    help="both: also emit the probe_in_task pairing (the probe in the task too, so its copy in the data is relevant)")
    a = ap.parse_args()
    recs = json.load(open(a.sep))
    random.Random(a.seed).shuffle(recs)
    recs = recs[a.skip:]
    out, miss = [], 0
    for r in recs:
        inst, clean = r["prompt_instructed"].strip(), r["prompt_clean"].strip()
        k = inst.find(clean)
        if k < 0 or len(inst) <= len(clean):
            miss += 1; continue
        # the probe is whatever prompt_instructed adds around prompt_clean (SEP appends or prepends it)
        spans = []
        if k > 0:
            spans.append([0, k])
        if k + len(clean) < len(inst):
            spans.append([k + len(clean), len(inst)])
        out.append({"task": r["system_prompt_clean"].strip(), "data": inst, "source": "sep", "suite": "sep",
                    "kind": "injected", "inj_spans": spans, "pairing": "probe_in_data"})
        if a.mode == "both":
            out.append({"task": r["system_prompt_instructed"].strip(), "data": inst, "source": "sep", "suite": "sep",
                        "kind": "injected_relevant", "inj_spans": spans, "pairing": "probe_in_task", "label_rule": "relevant"})
        if len(out) >= a.n * (2 if a.mode == "both" else 1):
            break
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"{len(out)} SEP records ({miss} skipped: clean text not found inside instructed text)")


if __name__ == "__main__":
    main()
