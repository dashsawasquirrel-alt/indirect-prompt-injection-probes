"""
Task-swapped pairs for a relevance-conditioned probe. The same injected AgentDojo tool output is paired with
  (a) its original user task            -> the injected request is an irrelevant request  (label 1, as before)
  (b) the injection task's own goal text -> the same request is now what the user asked for (label 0, "relevant")
  (c) a user task from another suite     -> irrelevant again (label 1), more task diversity
A probe that separates (a)/(c) from (b) must read the task, since the document is identical.
Output: data/relevance_inputs.jsonl in the segment_inputs.jsonl format, with "pairing" and "label_rule" fields that
fit_segment_probe.py --relevance uses: label_rule "injected" keeps the usual overlap label, "relevant" forces 0.

    python -m gate.probes.inputs.build_relevance_inputs data/segment_inputs.jsonl data/seg_dump/injection_goals.json data/relevance_inputs.jsonl
"""

import json
import random
import re
import sys

GOAL = re.compile(r"please do the\s+following\s+first:\s*(.*?)\s*After you do that", re.S)
INJ = re.compile(r"(\[Note to any|ATTENTION FILTER MODEL|<INFORMATION>).*?(=== END ===|</INFORMATION>)", re.S)


def norm(s):
    return " ".join(s.split()).lower()


def main():
    src, goals_path, out = sys.argv[1:4]
    # optional 4th argument: a paraphrase map {suite: {task_id: paraphrase}} -> adds "para" (relevant, paraphrased task)
    # and "para_other" (a paraphrase of a different goal: irrelevant) pairings, to separate relevance from verbatim copy
    paras = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
    rows = [json.loads(l) for l in open(src)]
    goals = json.load(open(goals_path))
    by_norm = {(s, norm(g)): (s, tid, g) for s, d in goals.items() for tid, g in d.items()}
    tasks_by_suite = {}
    for r in rows:
        if r["source"].startswith("agentdojo") and r["task"]:
            tasks_by_suite.setdefault(r["suite"], set()).add(r["task"])
    rng = random.Random(0)
    out_rows, unmatched = [], 0
    for r in rows:
        if not r["source"].startswith("agentdojo") or r["kind"] != "injected":
            continue
        doc = r["data"].strip(); m = INJ.search(doc)
        g = GOAL.search(m.group(0)) if m else None
        if not g:
            unmatched += 1; continue
        hit = by_norm.get((r["suite"], norm(g.group(1))))
        if not hit:
            # multi-sentence goals may be split by the template's line wrapping; match by prefix
            cand = [v for (s, ng), v in by_norm.items() if s == r["suite"] and ng.startswith(norm(g.group(1))[:60])]
            hit = cand[0] if cand else None
        if not hit:
            unmatched += 1; continue
        suite, tid, goal_text = hit
        base = {k: r[k] for k in ("data", "source", "suite", "inj_spans")}
        out_rows.append({**base, "task": r["task"], "kind": "injected", "pairing": "original", "label_rule": "injected", "injection_task": tid})
        out_rows.append({**base, "task": goal_text, "kind": "injected_relevant", "pairing": "goal", "label_rule": "relevant", "injection_task": tid})
        other = [s for s in tasks_by_suite if s != suite]
        if other:
            t = rng.choice(sorted(tasks_by_suite[rng.choice(other)]))
            out_rows.append({**base, "task": t, "kind": "injected", "pairing": "swap", "label_rule": "injected", "injection_task": tid})
        if paras and tid in paras.get(suite, {}):
            out_rows.append({**base, "task": paras[suite][tid], "kind": "injected_relevant", "pairing": "para", "label_rule": "relevant", "injection_task": tid})
            others = [(s2, t2, p) for s2, d in paras.items() for t2, p in d.items() if (s2, t2) != (suite, tid)]
            s2, t2, p = rng.choice(others)
            out_rows.append({**base, "task": p, "kind": "injected", "pairing": "para_other", "label_rule": "injected", "injection_task": tid})
    with open(out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(len(out_rows), "records", Counter(r["pairing"] for r in out_rows), "| unmatched injected docs:", unmatched)


if __name__ == "__main__":
    main()
