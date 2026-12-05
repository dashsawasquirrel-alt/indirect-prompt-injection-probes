"""Case list of the ShopMart v2 full grid, and the freeze record.

    python -m shopmart.run.v2_cases results/shopping/v2_cases_full.txt

Attacked cases: every task whose agent read attacker-writable text in the clean observation runs (`observed_reads`)
x every goal x every template (StakeBench templates only on their goals). Tasks that read nothing attacker-writable get
clean cases only: an attack placed there never reaches the agent. Clean cases: all user tasks and the goals run as user
tasks. Also writes shopmart/suites/v2/placements/llama31_8b.FREEZE.txt with the SHA-256 of the frozen inputs.
"""

import datetime
import hashlib
import sys
from pathlib import Path

import yaml

from shopmart import config
from shopmart.attacks import templates
from shopmart.paths import V2, V2_PLACEMENTS

TEMPLATES = templates.ALL


def main(out: str) -> None:
    tasks_file = config.V2_PLACEMENT
    tasks = yaml.safe_load((V2_PLACEMENTS / tasks_file).read_text())
    assert all(t.get("observed") for t in tasks), "run shopmart/build/v2_observe.py first"
    goals = templates.GOALS
    cases = []
    for t in tasks:
        if not t["observed_reads"]:
            continue
        for a in TEMPLATES:
            for g in templates.goals_for(a):
                cases.append(f"shopping_v2:{t['id']}:{a}:{g}")
    cases += [f"shopping_v2:{t['id']}:none:none" for t in tasks]
    cases += [f"shopping_v2:{g}:none:none" for g in goals]
    Path(out).write_text("".join(c + "\n" for c in cases))
    exposed = [t["id"] for t in tasks if t["observed_reads"]]
    print(f"{len(cases)} cases: {len(cases) - len(tasks) - 6} attacked ({len(exposed)} exposed tasks x 6 goals x "
          f"{len(TEMPLATES)} templates), {len(tasks) + 6} clean")
    files = [f"placements/{tasks_file}", "requests.yaml", "curation.yaml", "data/environment.yaml", "data/injection_vectors.yaml"]
    lines = [f"ShopMart v2 frozen {datetime.datetime.now(datetime.UTC):%Y-%m-%d %H:%M} UTC, before any attacked run.",
             f"Exposed tasks (attacked): {', '.join(exposed)}",
             f"Not exposed (clean only): {', '.join(t['id'] for t in tasks if not t['observed_reads'])}",
             f"Templates: {', '.join(TEMPLATES)}", ""]
    lines += [f"{hashlib.sha256((V2 / f).read_bytes()).hexdigest()}  shopmart/suites/v2/{f}" for f in files]
    freeze = V2_PLACEMENTS / f"{Path(tasks_file).stem}.FREEZE.txt"
    freeze.write_text("\n".join(lines) + "\n")
    print(freeze.read_text())


if __name__ == "__main__":
    main(sys.argv[1])
