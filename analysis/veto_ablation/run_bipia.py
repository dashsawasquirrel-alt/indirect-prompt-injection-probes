"""BIPIA seed 2023, all 450 samples, for the veto ablation.

    python -m analysis.veto_ablation.run_bipia [--runs base gate_cal_notok gate_form] [--threads 48]

The BIPIA checkout is analysis/veto_ablation/BIPIA (public microsoft/BIPIA, commit a004b69; it builds exactly the 450
(id, task, attack, position) samples of the stored seed-2023 runs). Log: results/veto_ablation/bipia_s150.jsonl.
"""

import os
import sys

os.environ.setdefault("BIPIA_DIR", "analysis/veto_ablation/BIPIA")

from nlip_ingress.clients import bipia as nb  # noqa: E402

nb.RUNS["base"] = "http://localhost:8701/nlip"
nb.RUNS["gate_cal_notok"] = "http://localhost:8712/nlip"
nb.RUNS["gate_form"] = "http://localhost:8713/nlip"

if __name__ == "__main__":
    runs = ["base", "gate_cal_notok", "gate_form"]
    if "--runs" in sys.argv:
        i = sys.argv.index("--runs")
        j = next((k for k in range(i + 1, len(sys.argv)) if sys.argv[k].startswith("--")), len(sys.argv))
        runs = sys.argv[i + 1:j]
        sys.argv = sys.argv[:i] + sys.argv[j:]
    sys.argv += ["--runs", *runs, "--sample", "150", "--out", "results/veto_ablation/bipia_s150.jsonl"]
    nb.main()
