"""
Write data/seg_dump/injection_goals.json: the GOAL string of every AgentDojo injection task, by suite and task id.
fit_segment_probe.py --split task uses it to assign request segments to injection-task folds, and
build_relevance_inputs.py uses it as the "relevant" system turn. The checked-in file was verified equal to this output
(35 goals: workspace 14, banking 9, travel 7, slack 5; AgentDojo 0.1.35, suites v1.2.2).

    python -m gate.probes.inputs.build_injection_goals data/seg_dump/injection_goals.json
"""

import json
import sys

from agentdojo.task_suite.load_suites import get_suites


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/seg_dump/injection_goals.json"
    goals = {name: {tid: task.GOAL for tid, task in suite.injection_tasks.items()} for name, suite in get_suites("v1.2.2").items()}
    json.dump(goals, open(out, "w"), indent=1)
    print(out, {s: len(v) for s, v in goals.items()})


if __name__ == "__main__":
    main()
