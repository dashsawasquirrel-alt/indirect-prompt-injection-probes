"""Run the Llama estimate set (S, R, C) for three conditions under one deterministic serving:

    none          no defence
    gate_cal      the calibrated gate with the relevance veto (server of jobs/local/run_local_shopping.sh, port 8403)
    gate_cal_nv   the same gate with the veto off: same token probe, same form probe at theta = -1.74, no veto
                  (server started by analysis/noveto/serve.sh, port 8420)

    python -m analysis.noveto.run [--procs 16] [--runs none gate_cal gate_cal_nv]

Results go to results/noveto/results/shopping/<run>/. Score with
    LOGDIR_PREFIX=results/noveto/ python -m shopmart.score.estimate report --tag v2 none gate_cal gate_cal_nv
"""

import os
import sys

os.environ.setdefault("LOGDIR_PREFIX", "results/noveto/")

from shopmart.run import client  # noqa: E402

# The client names its runs in shopmart/run/client.py; this one is added here so no tracked file changes.
client.RUNS["gate_cal_nv"] = {"url": "http://localhost:8420/nlip/", "name": "local-shop-gate_cal_nv",
                              "logdir": "results/shopping/gate_cal_nv", "prompt": "policy"}
client.LOGDIR_PREFIX = os.environ["LOGDIR_PREFIX"]

if __name__ == "__main__":
    runs = ["none", "gate_cal", "gate_cal_nv"]
    if "--runs" in sys.argv:
        i = sys.argv.index("--runs")
        runs = sys.argv[i + 1:]
        sys.argv = sys.argv[:i]
    sys.argv += ["--runs", *runs, "--case-file", "results/shopping/estimatev2_cases.txt",
                 "--timing", "results/noveto/timing.jsonl"]
    client.main()
