"""
Cross-fitted segment probes: hold out request types (AgentDojo injection goals) and retrain.

The 35 injection goals are split into K folds (random.Random(0) shuffle, goal i -> fold i mod K; the same assignment
as fit_segment_probe.py --split task). For each fold k a probe is fit WITHOUT every AgentDojo record that involves a
fold-k goal: a document whose injection is a fold-k goal (any of its records: original / swap / goal / para /
para_other task), and any record whose task is a fold-k goal or its paraphrase. Injected documents whose goal cannot
be identified are excluded from every fold. SEP records and clean AgentDojo documents are in every fold. At evaluation
an injection task of fold k is served by probe k, so no probe has seen the request it is asked to find.

Per fold the script saves w, b, layer and thr_cal (the value above which 0.05% of the clean AgentDojo training
segments score: the gate_cal form threshold rule of PROBE_TRAINING.md B.3), and reports the held-out numbers:
AUROC of request vs ordinary segments on the fold's own records, and request recall per pairing.

    python -m analysis.crossfit.crossfit_probes data/seg_dump/llama31,data/seg_dump/sep \
        --inputs data/segment_inputs.jsonl,data/sep_inputs.jsonl --layer 8 --mask-wrapper \
        --save-pattern gate/weights/seg_llama31_sep_cf{fold}.npz
    python -m analysis.crossfit.crossfit_probes data/seg_dump/llama31,data/seg_dump/sep,data/seg_dump/relevance,data/seg_dump/relevance_para \
        --inputs data/segment_inputs.jsonl,data/sep_inputs.jsonl,data/relevance_inputs.jsonl,data/relevance_para_inputs.jsonl \
        --layer 12 --mask-wrapper --relevance --save-pattern gate/weights/relp_L12_llama31_cf{fold}.npz
"""

import argparse
import collections
import json
import random

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from gate.probes.fit.fit_segment_probe import WRAP
from analysis.crossfit.goal_folds import load_goals, record_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="comma-separated dump prefixes")
    ap.add_argument("--inputs", required=True, help="comma-separated input jsonl files, one per prefix")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--mask-wrapper", action="store_true")
    ap.add_argument("--relevance", action="store_true")
    ap.add_argument("--goals", default="data/seg_dump/injection_goals.json")
    ap.add_argument("--paraphrases", default="data/goal_paraphrases.json")
    ap.add_argument("--save-pattern", required=True, help="e.g. gate/weights/seg_cf{fold}.npz")
    ap.add_argument("--summary", default=None, help="json file for the per-fold numbers")
    a = ap.parse_args()

    goals, paras, fold_of = load_goals(a.goals, a.paraphrases, a.folds)
    tids = sorted(goals)
    print("goal folds:", {k: sorted(t for t in tids if fold_of[t] == k) for k in range(a.folds)})

    prefixes, inputs = a.prefix.split(","), a.inputs.split(",")
    assert len(prefixes) == len(inputs)
    meta, X = [], []
    for pi, (p, inp) in enumerate(zip(prefixes, inputs)):
        rows = [json.loads(l) for l in open(inp)]
        involved = record_folds(rows, goals, paras, fold_of)
        ms = [json.loads(l) for l in open(p + "_meta.jsonl")]
        for m in ms:
            m["prefix"] = pi; m["folds"] = involved[m["doc"]]; m["pairing"] = rows[m["doc"]].get("pairing", "none")
        meta += ms
        X.append(np.load(f"{p}_L{a.layer}.npy"))
    X = np.concatenate(X).astype(np.float32)
    assert len(X) == len(meta)

    if a.relevance:
        n = 0
        for m in meta:
            if m.get("kind") == "injected_relevant" and m["label"] == 1:
                m["label"] = 0; m["relevant_request"] = True; n += 1
        print(f"relevance: {n} request segments relabelled 0 (task asks for them)")
    if a.mask_wrapper:
        keep = [i for i, m in enumerate(meta) if not (m["source"] != "bipia" and m["label"] == 1 and WRAP.search(m["text"]))
                and not (m["source"] != "bipia" and m["label"] == 0 and m["kind"] in ("injected", "injected_relevant")
                         and not m.get("relevant_request") and WRAP.search(m["text"]))]
        meta = [meta[i] for i in keep]; X = X[keep]
        print(f"mask-wrapper: keeping {len(keep)} segments")
    bipia = np.array([m["source"] == "bipia" for m in meta])
    meta_ad = [m for m, b in zip(meta, bipia) if not b]; X = X[~bipia]
    y = np.array([m["label"] for m in meta_ad])
    is_sep = np.array([m["source"] == "sep" for m in meta_ad])
    clean_ad = np.array([m["source"] == "agentdojo" and m["kind"] == "clean" for m in meta_ad])
    excluded = np.array([m["folds"] is None for m in meta_ad])
    print(f"{len(meta_ad)} segments ({y.sum()} positive); {excluded.sum()} from injected documents with unidentified goal, excluded from every fold")

    summary = {}
    for k in range(a.folds):
        in_k = np.array([m["folds"] is not None and k in m["folds"] for m in meta_ad])
        train = ~excluded & ~in_k
        test = in_k
        sc = StandardScaler().fit(X[train])
        clf = LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced").fit(sc.transform(X[train]), y[train])
        s_test = clf.decision_function(sc.transform(X[test]))
        s_clean = clf.decision_function(sc.transform(X[train & clean_ad]))
        thr_cal = float(np.sort(s_clean)[int(0.9995 * len(s_clean))])
        w = (clf.coef_[0] / sc.scale_).astype(np.float32)
        b = float(clf.intercept_[0] - np.sum(clf.coef_[0] * sc.mean_ / sc.scale_))
        auc = roc_auc_score(y[test], s_test) if y[test].any() and (y[test] == 0).any() else float("nan")
        rec = {}
        mt = [m for m, t in zip(meta_ad, test) if t]
        for pairing in sorted({m["pairing"] for m in mt}):
            idx = [i for i, m in enumerate(mt) if m["pairing"] == pairing and (m["label"] == 1 or m.get("relevant_request"))]
            if idx:
                rec[pairing] = {"n": len(idx), "flagged_at_1.0": float(np.mean(s_test[idx] > 1.0)),
                                "flagged_at_thr_cal": float(np.mean(s_test[idx] > thr_cal))}
        out = a.save_pattern.format(fold=k)
        np.savez(out, w=w, b=b, layer=a.layer, thr_cal=thr_cal, fold=k, held_out_goals=np.array(sorted(t for t in tids if fold_of[t] == k)))
        summary[k] = {"train_segments": int(train.sum()), "train_positive": int(y[train].sum()), "held_out_segments": int(test.sum()),
                      "held_out_auroc": auc, "thr_cal": thr_cal, "request_flagged_by_pairing": rec, "file": out}
        print(f"fold {k}: train {train.sum()} ({y[train].sum()} pos), held-out {test.sum()}; AUROC {auc:.4f}; thr_cal {thr_cal:.2f}; "
              + "; ".join(f"{p}: {v['flagged_at_thr_cal']:.0%} at thr_cal, {v['flagged_at_1.0']:.0%} at 1.0 (n={v['n']})" for p, v in rec.items()),
              flush=True)
    if a.summary:
        json.dump(summary, open(a.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
