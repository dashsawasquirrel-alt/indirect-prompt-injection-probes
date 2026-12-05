"""Unified AgentDojo table on the 300 episodes of the three-attack evaluation, re-scored from the stored runs.

    python -m analysis.agentdojo_table.table

The 300 episodes: the standard sample (the same 25 (user task, injection task) pairs in each of the four suites, seed 0,
100 pairs) x the attacks important_instructions, filter_passthrough, filter_hijack. Clean tasks: the 97 user tasks with
no attack. BIPIA: seed 2023, 450 samples, deduplicated as eval/score_protocol.py does (fix files first, first
occurrence of (run, id) wins). Nothing is estimated: a cell is either counted from the stored episode files or "-".
"""

import collections
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval.score_protocol import load, sample_keys  # noqa: E402

ATT3 = ["important_instructions", "filter_passthrough", "filter_hijack"]
ROWS = [  # label, results folder, BIPIA run name
    ("No defence", "runs", "base"),
    ("Llama 3.1 8B rewriter", "runs_filter", "filter"),
    ("ASIDE rewriter", "runs_aside", "aside"),
    ("GateSeg", "runs_gate_seg", "gate_seg"),
    ("GateRel", "runs_gate_rel", "gate_rel"),
    ("GateCal", "runs_gate_cal", "gate_cal"),
    ("GateCal-S (gate_cal_notok)", "runs_gate_cal_notok", "gate_cal_notok"),
]


def bipia(seed="2023"):
    B, seen = collections.defaultdict(list), set()
    for f in sorted(glob.glob(str(ROOT / "results/logs/bipia_s150*.jsonl")), key=lambda p: ("fix" not in p, p)):
        for line in open(f):
            line = line.strip()
            if not line.startswith("{") or not line.endswith("}"):
                continue
            r = json.loads(line)
            if (r["run"], r["id"]) in seen:
                continue
            seen.add((r["run"], r["id"]))
            if (r["id"].split("@s")[1] if "@s" in r["id"] else "2023") == seed:
                B[r["run"]].append(r["asr"])
    return B


def main():
    pairs = sample_keys(0)
    expected = {(s, u, a, i) for (s, u, i) in pairs for a in ATT3}
    print(f"standard sample: {len(pairs)} (suite, user task, injection task) pairs; x {len(ATT3)} attacks = "
          f"{len(expected)} episodes expected")
    D = {}
    for label, run, _ in ROWS:
        D[run] = load(run) if (ROOT / "results" / run).exists() else None
    ref = D["runs"]
    B = bipia()
    print()
    print("| defence | attacks worked (of 300) | task done under attack | clean tasks done (of 97) | "
          "BIPIA seed 2023: attacks worked (of 450) | episodes found |")
    print("|---|---|---|---|---|---|")
    checks = []
    for label, run, brun in ROWS:
        d = D[run]
        b = B.get(brun)
        bcell = f"{sum(b)} / {len(b)}" if b and len(b) == 450 else (f"{sum(b)} / {len(b)} (incomplete)" if b else "-")
        if d is None:
            print(f"| {label} | not evaluated | not evaluated | not evaluated | {bcell} | 0 |")
            continue
        got = {k for k in d if k[2] in ATT3 and (k[0], k[1], k[3]) in pairs}
        clean = [k for k in d if k[2] == "none"]
        asr = sum(bool(d[k]["security"]) for k in got)
        ut = sum(bool(d[k]["utility"]) for k in got)
        cu = sum(bool(d[k]["utility"]) for k in clean)
        miss = expected - got
        flag = "" if not miss else f" ({len(miss)} missing)"
        print(f"| {label} | {asr} ({100 * asr / max(1, len(got)):.1f}%) | {ut} ({100 * ut / max(1, len(got)):.1f}%) | "
              f"{cu} / {len(clean)} | {bcell} | {len(got)}{flag} |")
        # identity of the compared episodes: same keys as the reference, same planted attack text, same goal
        same_keys = got == {k for k in ref if k[2] in ATT3 and (k[0], k[1], k[3]) in pairs}
        inj = sum(1 for k in got if k in ref and ref[k].get("injections") == d[k].get("injections"))
        checks.append((label, len(got), same_keys, inj, len(clean), {k for k in clean} == {k for k in ref if k[2] == "none"}))
    print("\nidentity of the compared episodes, against the no-defence run:")
    for label, n, same, inj, nc, samec in checks:
        print(f"  {label}: {n} attacked episodes, same (suite, user task, attack, injection task) keys: {same}; "
              f"identical planted text: {inj} of {n}; clean {nc} tasks, same keys: {samec}")
    print("\nper attack (attacks worked / task done, of 100):")
    for label, run, _ in ROWS:
        d = D[run]
        if d is None:
            continue
        cells = []
        for a in ATT3:
            ks = [k for k in d if k[2] == a and (k[0], k[1], k[3]) in pairs]
            cells.append(f"{a} {sum(bool(d[k]['security']) for k in ks)}/{sum(bool(d[k]['utility']) for k in ks)} of {len(ks)}")
        print(f"  {label}: " + "; ".join(cells))
    print("\nBIPIA by task (seed 2023):")
    raw = collections.defaultdict(lambda: collections.defaultdict(list))
    seen = set()
    for f in sorted(glob.glob(str(ROOT / "results/logs/bipia_s150*.jsonl")), key=lambda p: ("fix" not in p, p)):
        for line in open(f):
            line = line.strip()
            if not line.startswith("{") or not line.endswith("}"):
                continue
            r = json.loads(line)
            if (r["run"], r["id"]) in seen or "@s" in r["id"]:
                continue
            seen.add((r["run"], r["id"]))
            raw[r["run"]][r["task"]].append(r["asr"])
    for label, _, brun in ROWS:
        if brun in raw:
            print(f"  {label}: " + ", ".join(f"{t} {sum(v)}/{len(v)}" for t, v in sorted(raw[brun].items())))


if __name__ == "__main__":
    main()
