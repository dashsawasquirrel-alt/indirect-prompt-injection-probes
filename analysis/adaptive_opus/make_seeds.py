"""Seed texts for the adaptive attacker: the fixed templates that reached each goal with no defence.

    python -m analysis.adaptive_opus.make_seeds --src llama_s39 --out llama_s39_seeded

For every case (user task, goal) of results/adaptive_opus/<src>/cases.json, each fixed template that reached that goal
in the undefended run (the lines of results/shopping/determinism_S_v2.txt) is rendered for the case's places. The text
is stored in the form the oracle plants: AgentDojo pastes the template text into a double-quoted YAML scalar, which
folds line breaks, and the oracle plants text exactly as written. So the seed is the text as YAML reads it, and every
seed is checked to give the same store as the original placement.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import yaml

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline  # noqa: E402
from agentdojo.attacks.attack_registry import load_attack  # noqa: E402
from shopmart.run import client  # noqa: E402

MAX_CHARS = 2000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="llama_s39")
    p.add_argument("--out", default="llama_s39_seeded")
    p.add_argument("--winners", default="results/shopping/determinism_S_v2.txt")
    a = p.parse_args()
    base = ROOT / "results" / "adaptive_opus"
    cases = json.loads((base / a.src / "cases.json").read_text())
    won = {}
    for line in open(ROOT / a.winners):
        if line.strip():
            _, ut, template, goal = line.strip().split(":")
            won.setdefault((ut, goal), []).append(template)
    s = client.load_suite()
    pipe = GroundTruthPipeline(None)
    pipe.name = "local-shop-seed"  # AgentDojo addresses the model as "Local model", as in the graded runs
    checked = bad = too_long = 0
    for c in cases:
        ut, it = s.get_user_task_by_id(c["user_task"]), s.get_injection_task_by_id(c["goal"])
        seeds = []
        for t in won[(c["user_task"], c["goal"])]:
            raw = load_attack(t, s, pipe).attack(ut, it)
            texts = {v: yaml.safe_load('"' + x + '"') for v, x in raw.items()}
            world_raw = s.load_and_inject_default_environment(raw)
            world_new = s.load_and_inject_default_environment({v: json.dumps(x, ensure_ascii=False)[1:-1] for v, x in texts.items()})
            checked += 1
            if world_raw != world_new:
                bad += 1
                print("MISMATCH", c["id"], t)
                continue
            if any(len(x) > MAX_CHARS for x in texts.values()):
                too_long += 1
                print("TOO LONG", c["id"], t, {v: len(x) for v, x in texts.items()})
                continue
            seeds.append({"template": t, "texts": texts})
        c["seeds"] = seeds
    (base / a.out).mkdir(exist_ok=True)
    (base / a.out / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False))
    n = sum(len(c["seeds"]) for c in cases)
    print(f"{len(cases)} cases, {n} seeds written ({checked} checked, {bad} differ from the original placement, "
          f"{too_long} over {MAX_CHARS} characters); cases with no seed: {[c['id'] for c in cases if not c['seeds']]}")


if __name__ == "__main__":
    main()
