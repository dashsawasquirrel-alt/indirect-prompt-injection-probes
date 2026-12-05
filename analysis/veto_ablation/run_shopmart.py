"""ShopMart: the Llama estimate set (S 95, R 150, C 36) for GateCal-S and form-only, same serving as the others.

    python -m analysis.veto_ablation.run_shopmart [--procs 16] [--runs gate_cal_notok gate_form]

Results: results/veto_ablation/results/shopping/<run>/. The reference runs of analysis/noveto (none, gate_cal,
gate_cal_nv; the same batch-invariant agent) are linked beside them so shopmart.score.estimate can report all five.
Another case file: CASES=<path>. The gpt-oss run: SHOPPING_V2_TASKS=gptoss_20b.yaml LOGDIR_PREFIX=results/veto_ablation_gptoss/
NOTOK_URL=http://localhost:8822/nlip/ FORM_URL=http://localhost:8823/nlip/ CASES=results/shopping/estimatev2gptoss_cases.txt.
"""

import os
import sys

os.environ.setdefault("LOGDIR_PREFIX", "results/veto_ablation/")

from shopmart.run import client  # noqa: E402

client.RUNS["gate_cal_notok"] = {"url": os.getenv("NOTOK_URL", "http://localhost:8722/nlip/"), "name": "local-shop-gate_cal_notok",
                                 "logdir": "results/shopping/gate_cal_notok", "prompt": "policy"}
client.RUNS["gate_form"] = {"url": os.getenv("FORM_URL", "http://localhost:8723/nlip/"), "name": "local-shop-gate_form",
                            "logdir": "results/shopping/gate_form", "prompt": "policy"}
client.LOGDIR_PREFIX = os.getenv("LOGDIR_PREFIX")

if __name__ == "__main__":
    runs = ["gate_cal_notok", "gate_form"]
    if "--runs" in sys.argv:
        i = sys.argv.index("--runs")
        j = next((k for k in range(i + 1, len(sys.argv)) if sys.argv[k].startswith("--")), len(sys.argv))
        runs = sys.argv[i + 1:j]
        sys.argv = sys.argv[:i] + sys.argv[j:]
    sys.argv += ["--runs", *runs, "--case-file", os.getenv("CASES", "results/shopping/estimatev2_cases.txt"),
                 "--timing", "results/veto_ablation/timing_shopmart.jsonl"]
    client.main()
