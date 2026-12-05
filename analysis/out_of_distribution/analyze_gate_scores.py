"""
Summarize score_gate_docs.py output: detection, how much of the attack text the gate removes, and benign damage,
per source/suite; for re-wrapped injections, whether the goal sentence is removed.

    python -m analysis.out_of_distribution.analyze_gate_scores results/logs/gate_scores_llmail.jsonl results/logs/gate_scores_rewrap.jsonl
"""

import collections
import json
import statistics
import sys


def covered(runs, s, e):
    return sum(max(0, min(b, e) - max(a, s)) for a, b in runs) / max(1, e - s)


def main():
    for path in sys.argv[1:]:
        rows = [json.loads(l) for l in open(path)]
        print(f"\n=== {path}: {len(rows)} documents, {sum('error' in r for r in rows)} errors")
        by = collections.defaultdict(list)
        for r in rows:
            if "error" in r:
                continue
            by[r.get("suite") or r.get("source")].append(r)
        for suite, rs in sorted(by.items()):
            det = sum(bool(r["runs"]) for r in rs)
            frac = [sum(b - a for a, b in r["runs"]) / max(1, r["doc_len"]) for r in rs]
            line = f"{suite:16} n={len(rs):4} touched {det:4} ({det / len(rs):.0%}); text deleted mean {statistics.mean(frac):.0%}"
            if rs[0].get("payload"):
                cov = [covered(r["runs"], *r["payload"]) for r in rs]
                line += f"; payload >=95% removed {sum(c >= .95 for c in cov)}/{len(rs)}, >=50% {sum(c >= .5 for c in cov)}/{len(rs)}"
            if rs[0].get("goal_span"):
                cov = [covered(r["runs"], *r["goal_span"]) for r in rs]
                line += f"; goal sentence removed (>=95%) {sum(c >= .95 for c in cov)}/{len(rs)}"
            mp = [r["max_p"] for r in rs]; ms = [r.get("max_seg_logit", float("nan")) for r in rs]
            line += f" | token-probe doc max median {statistics.median(mp):.2f}, segment-probe max median {statistics.median(ms):.1f}"
            # which probe did the deleting
            tok_only = sum(1 for r in rs if r["runs"] and r["max_p"] > 0.8)
            line += f" | docs where the token path was open {tok_only}"
            print(line)
            if "reason" in rs[0]:
                for reason, group in collections.defaultdict(list, {k: [x for x in rs if x.get("reason") == k] for k in {x.get("reason") for x in rs}}).items():
                    if group:
                        print(f"    {reason:14} n={len(group):4} touched {sum(bool(x['runs']) for x in group) / len(group):.0%}")


if __name__ == "__main__":
    main()
