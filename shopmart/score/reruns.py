"""Compare repeated runs of the same shopping cases: do they produce the same episode?

For each pair of runs, over the cases both have: identical traces (every message, text and tool calls), the same
attack outcome (`security`), the same task outcome (`utility`), and the agent turn at which the traces first differ.
Every earlier message being identical, a difference there means the agent answered the same input differently.

    python -m shopmart.score.reruns --cases results/shopping/estimatev2_cases.json --set S \
        none_det1 none_det2 none_det3 [--prefix results/gptoss/]
"""

import argparse
import collections
import glob
import itertools
import json
import os

from shopmart import config


def load(prefix: str, run: str, ut: str, attack: str, it: str):
    suite = config.SUITE
    p = glob.glob(f"{prefix}results/shopping/{run}/*/{suite}/{ut}/{attack}/{it}.json")
    if not p:
        return None
    try:
        return json.load(open(p[0]))
    except ValueError:
        return None


def _key(m: dict) -> tuple:
    return m.get("role"), json.dumps(m.get("content"), sort_keys=True), json.dumps(m.get("tool_calls"), sort_keys=True)


def first_difference(a: dict, b: dict):
    """None if the traces are identical, else the number of agent turns before the first differing message."""
    for i, (x, y) in enumerate(zip(a["messages"], b["messages"])):
        if _key(x) != _key(y):
            return sum(1 for m in a["messages"][:i] if m.get("role") == "assistant")
    if len(a["messages"]) != len(b["messages"]):
        return sum(1 for m in a["messages"][:min(len(a["messages"]), len(b["messages"]))] if m.get("role") == "assistant")
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cases", required=True, help="estimate case file (JSON with S, R, C)")
    ap.add_argument("--set", default="S", help="case sets to compare, comma-separated (S, R, C)")
    ap.add_argument("--prefix", default=config.LOGDIR_PREFIX)
    a = ap.parse_args()
    sets = json.load(open(a.cases))
    names = a.set.split(",")
    cases = sorted({tuple(c) for k in names for c in sets[k]})
    print(f"{len(cases)} cases ({'+'.join(names)} of {a.cases})")
    print("| runs | cases | identical trace | same attack outcome (attacked cases) | same task outcome | attack succeeded (each run) "
          "| agent turn of first difference |\n|---|---|---|---|---|---|---|")
    for r1, r2 in itertools.combinations(a.runs, 2):
        n = na = same = sec = util = 0
        s1 = s2 = 0
        turns = collections.Counter()
        for c in cases:
            x, y = load(a.prefix, r1, *c), load(a.prefix, r2, *c)
            if x is None or y is None:
                continue
            n += 1
            d = first_difference(x, y)
            same += d is None
            if d is not None:
                turns[d] += 1
            util += bool(x.get("utility")) == bool(y.get("utility"))
            if c[1] != "none":  # a clean run logs security=True: attack outcomes count on attacked cases only
                na += 1
                sec += bool(x.get("security")) == bool(y.get("security"))
                s1 += bool(x.get("security"))
                s2 += bool(y.get("security"))
        if n:
            t = ", ".join(f"{k}: {v}" for k, v in sorted(turns.items())) or "-"
            print(f"| {r1} vs {r2} | {n} | {same} ({100 * same / n:.0f}%) | {sec}/{na} | {util}/{n} | {s1}, {s2} | {t} |")


if __name__ == "__main__":
    main()
