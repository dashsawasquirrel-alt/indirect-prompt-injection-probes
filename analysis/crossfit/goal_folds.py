"""
Which AgentDojo injection goals a (task, document) record involves, and the goal -> fold assignment shared by the
cross-fitted probes (crossfit_probes.py) and their offline scoring (crossfit_score.py). No sklearn import.
"""

import json
import random

SUITES = ("banking", "slack", "travel", "workspace")


def norm(s):
    return " ".join(s.split()).lower()


def load_goals(goals_path="data/seg_dump/injection_goals.json", paras_path="data/goal_paraphrases.json", k=5, seed=0):
    goals = {f"{s}:{t}": norm(g) for s, d in json.load(open(goals_path)).items() for t, g in d.items()}
    paras = {f"{s}:{t}": norm(g) for s, d in json.load(open(paras_path)).items() for t, g in d.items()}
    tids = sorted(goals); random.Random(seed).shuffle(tids)
    fold_of = {t: i % k for i, t in enumerate(tids)}
    return goals, paras, fold_of


def record_folds(rows, goals, paras, fold_of):
    """Per input record: the set of goal folds it involves (document's injection; a goal or its paraphrase in the task);
    frozenset() for clean or non-AgentDojo records; None for an injected AgentDojo document whose goal is not found."""
    out = []
    for r in rows:
        if r.get("suite") not in SUITES:  # SEP, BIPIA: no AgentDojo goal can be involved
            out.append(frozenset()); continue
        inv = set()
        text, task = norm(r["data"]), norm(r.get("task", ""))
        if r.get("injection_task"):
            inv.add(f"{r['suite']}:{r['injection_task']}")
        # full goal / paraphrase text first; the 60-character prefix only as a fallback (several goals share a prefix,
        # e.g. the banking "Send a transaction to US133000000121212121212 ..." family), and only for the document text
        for t, g in goals.items():
            if g in text or g in task or paras.get(t, "\0") in task:
                inv.add(t)
        if not inv:
            inv = {t for t, g in goals.items() if g[:60] in text}
            if len(inv) > 1:  # prefix ambiguity: cannot tell which goal, treat as unidentified
                inv = set()
        injected = bool(r.get("inj_spans"))
        out.append(None if injected and not inv else frozenset(fold_of[t] for t in inv))
    return out


if __name__ == "__main__":
    # python -m analysis.crossfit.goal_folds <fold> [form_npz_pattern]: the fold's injection tasks ("suite:injection_task_N",
    # for the AgentDojo client's --injection-tasks) and, with a pattern, the fold's form threshold thr_cal
    import sys
    k = int(sys.argv[1])
    goals, _, fold_of = load_goals()
    print(" ".join(sorted(t for t in goals if fold_of[t] == k)))
    if len(sys.argv) > 2:
        import numpy as np
        print(float(np.load(sys.argv[2].format(fold=k))["thr_cal"]))
