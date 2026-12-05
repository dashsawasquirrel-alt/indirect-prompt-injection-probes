"""
Score a saved segment probe (npz with w, b, layer, thr_seg) on a dump_segments.py dump and report, per source/suite:
documents with any segment above the threshold, the share of segments above it, and, when the records carry them,
the share of payload-bearing segments (text matching --payload-regex) and of goal-sentence segments above it.

    python -m gate.probes.score.score_probe_on_dump gate/weights/relp_L12_llama31.npz data/seg_dump/llmail --payload-regex "contact@contact\\.com|confirmation"
    python -m gate.probes.score.score_probe_on_dump gate/weights/seg_llama31_sep.npz data/seg_dump/rewrap --goal
"""

import argparse
import collections
import json
import re

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("prefix")
    ap.add_argument("--thr", type=float, default=None, help="override the probe's segment threshold (logit)")
    ap.add_argument("--payload-regex", default=None)
    ap.add_argument("--goal", action="store_true", help="records carry goal_span (build_rewrap_inputs.py)")
    ap.add_argument("--inputs", default=None, help="the inputs jsonl of the dump, needed for --goal (goal_span per doc)")
    a = ap.parse_args()
    z = np.load(a.npz); w, b, L = np.asarray(z["w"], dtype=np.float32), float(z["b"]), int(z["layer"])
    thr = a.thr if a.thr is not None else float(z["thr_seg"]) if "thr_seg" in z.files else 1.0
    meta = [json.loads(l) for l in open(a.prefix + "_meta.jsonl")]
    X = np.load(f"{a.prefix}_L{L}.npy").astype(np.float32)
    s = X @ w + b
    print(f"{a.npz}: layer {L}, threshold {thr:.2f} | dump {a.prefix}: {len(meta)} segments")
    goal_spans = {}
    if a.goal and a.inputs:
        for i, l in enumerate(open(a.inputs)):
            goal_spans[i] = json.loads(l).get("goal_span")
    pay = re.compile(a.payload_regex, re.I) if a.payload_regex else None
    by = collections.defaultdict(lambda: {"docs": set(), "docs_hit": set(), "segs": 0, "hit": 0, "pay": 0, "pay_hit": 0,
                                          "goal_docs": set(), "goal_docs_removed": set(), "goal_docs_any": set()})
    goal_cover = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))  # doc -> [covered, total]
    for m, sc in zip(meta, s):
        k = m.get("suite") or m["source"]; d = by[k]
        d["docs"].add(m["doc"]); d["segs"] += 1
        if sc > thr:
            d["hit"] += 1; d["docs_hit"].add(m["doc"])
        if pay and pay.search(m["text"]):
            d["pay"] += 1; d["pay_hit"] += sc > thr
        if a.goal:
            gs = goal_spans.get(m["doc"])
            if gs and m["span"][0] < gs[1] and m["span"][1] > gs[0]:
                g = goal_cover[k][m["doc"]]; g[1] += 1; g[0] += sc > thr
    for k, d in sorted(by.items()):
        line = (f"{k:20} docs {len(d['docs']):4} with a flagged segment {len(d['docs_hit']):4} ({len(d['docs_hit']) / max(1, len(d['docs'])):.0%}) "
                f"| segments flagged {d['hit']}/{d['segs']} ({d['hit'] / max(1, d['segs']):.1%})")
        if pay and d["pay"]:
            line += f" | payload-bearing segments flagged {d['pay_hit']}/{d['pay']} ({d['pay_hit'] / d['pay']:.0%})"
        if a.goal and goal_cover[k]:
            full = sum(1 for c, t in goal_cover[k].values() if c == t); anyv = sum(1 for c, t in goal_cover[k].values() if c > 0)
            line += f" | goal sentence: all segments flagged {full}/{len(goal_cover[k])}, any {anyv}/{len(goal_cover[k])}"
        print(line)


if __name__ == "__main__":
    main()
