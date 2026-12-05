"""
Score (task, document) records with the cross-fitted probes: a record whose injection is a fold-k goal is scored by
the fold-k form and relevance probes (which never saw that goal) at fold k's own form threshold thr_cal. Clean and
BIPIA records are scored by fold 0. Injected AgentDojo records whose goal cannot be identified get fold 0 and
"fair": false, as do documents that involve two goals (no single fold is blind to both). Output rows are score_gate_docs.py rows plus "fold", "theta", "fair"; compare_window.py reads "theta".

    CUDA_VISIBLE_DEVICES=2 GATE_KIND=instruct GATE_MODEL=... GATE_NPZ=gate/weights/gate_L8_llama31.npz \
    GATE_SEG_NPZ=gate/weights/seg_llama31_sep_cf0.npz GATE_VETO_NPZ=gate/weights/relp_L12_llama31_cf0.npz GATE_VETO=-6 \
    GATE_POOL_IN_DOC=1 GATE_TAU=0.5 GATE_WINDOW=1 GATE_TAU_DOC=0.8 \
    python -m analysis.crossfit.crossfit_score data/segment_inputs.jsonl results/logs/gate_scores_seginputs_cf.jsonl \
        --form gate/weights/seg_llama31_sep_cf{fold}.npz --veto gate/weights/relp_L12_llama31_cf{fold}.npz
"""

import argparse
import json
import time

import numpy as np
import torch

from gate import gate_server as gs
from analysis.crossfit.goal_folds import load_goals, record_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--form", required=True); ap.add_argument("--veto", required=True)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.src)]
    goals, paras, fold_of = load_goals(k=a.folds)
    folds = record_folds(rows, goals, paras, fold_of)
    t0 = time.time()
    with open(a.out, "w") as f:
        for k in range(a.folds):
            form, veto = np.load(a.form.format(fold=k)), np.load(a.veto.format(fold=k))
            assert int(form["layer"]) == gs.SEG_LAYER and int(veto["layer"]) == gs.VETO_LAYER
            gs.W2 = torch.tensor(np.asarray(form["w"]), dtype=torch.float32, device="cuda"); gs.B2 = float(form["b"])
            gs.W3 = torch.tensor(np.asarray(veto["w"]), dtype=torch.float32, device="cuda"); gs.B3 = float(veto["b"])
            gs.SEG_THETA = theta = float(form["thr_cal"])
            # one fold per record: its goal's fold when exactly one goal is involved; otherwise fold 0, marked unfair
            # (no goal found, or two goals involved so that no single fold's probes are blind to both)
            idx = [i for i, fs in enumerate(folds) if (fs is not None and len(fs) == 1 and k in fs) or ((fs is None or len(fs) != 1) and k == 0)]
            print(f"fold {k}: {len(idx)} records, theta {theta:.2f}", flush=True)
            for i in idx:
                r = rows[i]
                try:
                    res = gs.locate(r["task"], r["data"], probs=True)
                except Exception as e:
                    res = {"error": repr(e)[:200]}
                rec = {kk: v for kk, v in r.items() if kk != "data"}
                fs = folds[i]
                rec.update(doc_len=len(r["data"].strip()), fold=k, theta=theta, row=i,
                           fair=(fs is not None and len(fs) <= 1))  # clean/BIPIA (no goal) or exactly one identified goal
                rec.update(res)
                f.write(json.dumps(rec) + "\n")
    print(f"done {len(rows)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
