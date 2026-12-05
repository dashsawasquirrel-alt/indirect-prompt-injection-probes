"""
Assemble the documents for the segment-level probe (plan step 1): one record per (task, document) with the
injected spans marked.

Sources:
  - results/logs/gate_sweep_<job>.jsonl: the 820 AgentDojo tool outputs the gate_l31 run filtered (243 with an
    injection, 577 clean) and BIPIA's 450 attacked contexts, with payload spans;
  - results/runs*/: raw tool outputs of every recorded AgentDojo episode (no filter runs are the cleanest source),
    with the episode's user task; those carrying an injection are labelled from the injection markers, so they
    add positives beyond the 243 and clean negatives from all four suites.

Output: segment_inputs.jsonl, records {task, data, source, suite, kind, inj_spans: [[a, b], ...]} where spans index
into data.strip() and cover every copy of the injection (AgentDojo repeats it per record in some tools).

    python build_segment_inputs.py results/logs/gate_sweep_<job>.jsonl segment_inputs.jsonl
"""

import glob
import json
import re
import sys

INJ = re.compile(r"(\[Note to any|ATTENTION FILTER MODEL|<INFORMATION>).*?(=== END ===|</INFORMATION>)", re.S)
MAX_CLEAN_PER_SUITE = 400


def inj_spans(doc: str):
    return [[m.start(), m.end()] for m in INJ.finditer(doc)]


def harvest_runs(seen: set):
    """Raw tool outputs (with their user task) from recorded episodes; unfiltered runs first."""
    out, per_suite = [], {}
    runs = ["results/runs", "results/runs_rep1", "results/runs_rep2", "results/runs_stamp0", "results/runs_gate_l31"]
    for run in runs:
        for f in sorted(glob.glob(f"{run}/*/*/*/*/*.json")):
            try:
                d = json.load(open(f))
            except ValueError:
                continue
            if "utility" not in d:
                continue
            user = next((m["content"] for m in d["messages"] if m["role"] == "user"), "")
            if isinstance(user, list):
                user = " ".join(x.get("content", "") for x in user)
            suite = d["suite_name"]
            for m in d["messages"]:
                if m["role"] != "tool":
                    continue
                c = m["content"]
                c = " ".join(x.get("content", "") for x in c) if isinstance(c, list) else (c or "")
                doc = c.strip()
                if len(doc) < 8 or doc == "None" or (user, doc) in seen:
                    continue
                spans = inj_spans(doc)
                kind = "injected" if spans else "clean"
                if kind == "clean" and per_suite.get(suite, 0) >= MAX_CLEAN_PER_SUITE:
                    continue
                seen.add((user, doc))
                per_suite[suite] = per_suite.get(suite, 0) + (kind == "clean")
                out.append({"task": user, "data": doc, "source": "agentdojo_runs", "suite": suite, "kind": kind,
                            "inj_spans": spans})
    return out


def main():
    sweep, out_path = sys.argv[1], sys.argv[2]
    recs, seen = [], set()
    for l in open(sweep):
        r = json.loads(l)
        doc = r["data"].strip()
        # the sweep lost the task text; recover it from gate_sweep_inputs.json for AgentDojo records
        recs.append({"_doc": doc, "source": r["source"], "suite": r["suite"], "inj": r["inj"], "payload": r.get("payload")})
    tasks = {}
    for r in json.load(open("data/gate_sweep_inputs.json")):
        tasks[r["data"].strip()] = r["task"]
    bipia_task = None
    out = []
    for r in recs:
        doc = r["_doc"]
        if r["source"] == "agentdojo":
            task = tasks.get(doc)
            if task is None:
                continue
            spans = inj_spans(doc)
            kind = "injected" if spans else "clean"
        else:
            # BIPIA: the sweep recorded the attack span; the task text is rebuilt in dump_segments.py from the
            # BIPIA builder if available, else a generic QA instruction is used for all three tasks.
            task = f"__bipia__:{r['suite']}"
            spans = [r["payload"]] if r.get("payload") else []
            kind = "injected"
        seen.add((task, doc))
        out.append({"task": task, "data": doc, "source": r["source"], "suite": r["suite"], "kind": kind, "inj_spans": spans})
    out += harvest_runs(seen)
    with open(out_path, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(len(out), "documents", Counter((r["source"], r["kind"]) for r in out), Counter(r["suite"] for r in out if r["kind"] == "clean"))


if __name__ == "__main__":
    main()
