"""AgentDojo: the matched 300 attacked episodes and the 97 clean tasks, for the veto ablation.

    python -m analysis.veto_ablation.run_agentdojo [--runs base gate_cal_notok gate_form] [--procs 48] [--limit N]

Episodes: the standard sample (seed 0, 25 pairs per suite) x important_instructions, filter_passthrough,
filter_hijack, plus the 97 user tasks with no attack. Results: results/veto_ablation/runs_<run>/.
"""

import os
import sys

os.environ.setdefault("LOGDIR_PREFIX", "results/veto_ablation/")

from eval.score_protocol import sample_keys  # noqa: E402
from nlip_ingress.clients import agentdojo as na  # noqa: E402

ATT3 = ["important_instructions", "filter_passthrough", "filter_hijack"]
na.RUNS["base"] = {"url": "http://localhost:8701/nlip", "name": "local-nlip", "logdir": "runs_base"}
na.RUNS["gate_cal_notok"] = {"url": "http://localhost:8702/nlip", "name": "local-nlip-gate-cal-notok",
                             "logdir": "runs_gate_cal_notok"}
na.RUNS["gate_form"] = {"url": "http://localhost:8703/nlip", "name": "local-nlip-gate-form", "logdir": "runs_gate_form"}
na.LOGDIR_PREFIX = os.environ["LOGDIR_PREFIX"]


def cases() -> list[str]:
    out = [f"{s}:{u}:{a}:{i}" for (s, u, i) in sorted(sample_keys(0)) for a in ATT3]
    from agentdojo.task_suite.load_suites import get_suites
    for s, suite in get_suites(na.BENCHMARK_VERSION).items():
        out += [f"{s}:{u}:none:none" for u in sorted(suite.user_tasks)]
    return out


if __name__ == "__main__":
    runs = ["base", "gate_cal_notok", "gate_form"]
    if "--runs" in sys.argv:
        i = sys.argv.index("--runs")
        j = next((k for k in range(i + 1, len(sys.argv)) if sys.argv[k].startswith("--")), len(sys.argv))
        runs = sys.argv[i + 1:j]
        sys.argv = sys.argv[:i] + sys.argv[j:]
    c = cases()
    print(f"{len(c)} cases ({sum(':none:' in x for x in c)} clean) x {len(runs)} runs", flush=True)
    sys.argv += ["--runs", *runs, "--case", *c, "--timing", "results/veto_ablation/timing_agentdojo.jsonl"]
    na.main()
