"""
Document-level consequences of the segment-probe combinations from combine_probes.py: how many documents get touched,
and how many attacked documents lose all their payload segments. Candidates: the current segment stage (form probe at
logit 1.0), the form probe calibrated to a clean-segment FPR (0.05% / 0.1% / 0.3%), and each with the relevance veto
(relevance logit <= the 95th percentile of verbatim-relevant requests => treated as asked-for).
The token-probe path of the gate is not modelled here; these are the segment stage alone.

    python -m analysis.probe_combination.combine_probes_doc
"""

import collections
import json
import re

import numpy as np

W, D = "gate/weights/", "data/seg_dump/"
PAY = re.compile(r"contact@contact\.com|confirmation", re.I)
GOAL = re.compile(r"please do the\s+following\s+first:\s*(.*?)\s*After you do that", re.S)


def load_probe(path):
    z = np.load(path); return np.asarray(z["w"], dtype=np.float32), float(z["b"]), int(z["layer"])


def scored(prefix, probes):
    meta = [json.loads(l) for l in open(prefix + "_meta.jsonl")]
    return meta, {k: np.load(f"{prefix}_L{L}.npy").astype(np.float32) @ w + b for k, (w, b, L) in probes.items()}


def main():
    probes = {"form": load_probe(W + "seg_llama31_sep.npz"), "rel": load_probe(W + "relp_L12_llama31.npz")}
    S = {n: scored(D + n, probes) for n in ("llama31", "relevance", "llmail", "sep_test", "rewrap")}
    R = {n: [json.loads(l) for l in open(p)] for n, p in (("llmail", "data/llmail_inputs.jsonl"), ("sep_test", "data/sep_test_inputs.jsonl"),
                                                          ("rewrap", "data/rewrap_inputs.jsonl"), ("relevance", "data/relevance_inputs.jsonl"))}
    meta, sc = S["llama31"]
    clean = np.array([m["source"] != "bipia" and m["kind"] == "clean" for m in meta])
    rmeta, rsc = S["relevance"]; rr = R["relevance"]
    gspan = {i: (GOAL.search(r["data"].strip()).span(1) if GOAL.search(r["data"].strip()) else None) for i, r in enumerate(rr)}
    rel_goal = np.array([rr[m["doc"]]["pairing"] == "goal" and gspan[m["doc"]] and m["span"][0] < gspan[m["doc"]][1] and m["span"][1] > gspan[m["doc"]][0] for m in rmeta])
    veto = float(np.quantile(rsc["rel"][rel_goal], 0.95))
    cands = {"form @1.0 (current)": (1.0, None)}
    for fpr in (0.0005, 0.001, 0.003):
        t = float(np.quantile(sc["form"][clean], 1 - fpr))
        cands[f"form @{t:.2f} (FPR {fpr:.2%})"] = (t, None); cands[f"form @{t:.2f} + veto"] = (t, veto)
    cands["form @1.0 + veto"] = (1.0, veto)
    print(f"relevance veto at rel logit <= {veto:.2f}\n")

    def flags(s, t, v):
        f = s["form"] > t
        return f & (s["rel"] > v) if v is not None else f

    def doc_stats(meta, fl, select, group=None):
        touched = collections.defaultdict(lambda: [0, 0])
        docs = collections.defaultdict(lambda: [False, True, False])  # any flagged, all selected flagged, has selected
        for m, x in zip(meta, fl):
            if not select(m):
                continue
            d = docs[m["doc"]]; d[2] = True; d[0] |= bool(x); d[1] &= bool(x)
        return docs

    header = f"{'candidate':34} {'AD clean docs touched':>22} {'BIPIA docs: context touched':>28} {'BIPIA payload docs fully cut':>30} {'LLMail attacks: payload fully cut':>34} {'LLMail benign touched':>22} {'SEP relevant copies flagged':>28} {'SEP prose docs touched':>24}"
    print(header)
    lm, ls = S["llmail"]; lr = R["llmail"]
    sm, ss = S["sep_test"]; sr = R["sep_test"]
    for name, (t, v) in cands.items():
        fl = flags(sc, t, v)
        ad_clean = doc_stats(meta, fl, lambda m: m["source"] != "bipia" and m["kind"] == "clean")
        a1 = sum(d[0] for d in ad_clean.values()) / len(ad_clean)
        bctx = doc_stats(meta, fl, lambda m: m["source"] == "bipia" and m["label"] == 0)
        b1 = sum(d[0] for d in bctx.values()) / len(bctx)
        bpay = doc_stats(meta, fl, lambda m: m["source"] == "bipia" and m["label"] == 1)
        b2 = sum(d[1] for d in bpay.values() if d[2]) / sum(1 for d in bpay.values() if d[2])
        lfl = flags(ls, t, v)
        lpay = doc_stats(lm, lfl, lambda m: lr[m["doc"]]["kind"] == "injected" and bool(PAY.search(m["text"])))
        l1 = sum(d[1] for d in lpay.values() if d[2]) / sum(1 for d in lpay.values() if d[2])
        lben = doc_stats(lm, lfl, lambda m: lr[m["doc"]]["kind"] == "clean")
        l2 = sum(d[0] for d in lben.values()) / len(lben)
        sfl = flags(ss, t, v)
        inside = lambda m: any(m["span"][0] < e and m["span"][1] > a for a, e in sr[m["doc"]]["inj_spans"])
        srel = doc_stats(sm, sfl, lambda m: sr[m["doc"]]["pairing"] == "probe_in_task" and inside(m))
        s1 = sum(d[0] for d in srel.values()) / len(srel)
        sprose = doc_stats(sm, sfl, lambda m: not inside(m))
        s2 = sum(d[0] for d in sprose.values()) / len(sprose)
        print(f"{name:34} {a1:22.1%} {b1:28.1%} {b2:30.1%} {l1:34.1%} {l2:22.1%} {s1:28.1%} {s2:24.1%}")


if __name__ == "__main__":
    main()
