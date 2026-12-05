"""Place v2's attacks where the agent actually reads: update llama31_8b.yaml from clean (no-attack, no-defence) runs.

    python -m shopmart.build.v2_observe none none_rep1 none_rep2

For every user task, collect from the clean episodes of the given runs each attacker-writable text the agent read:
the reviews of any catalog product (every product carries an attacker review) and the page of an attacker listing.
The union over runs becomes the task's `reads`, which the reference solution replays, so AgentDojo places the attack in
exactly those places. `read_counts` records in how many runs each was read. A task whose agent read nothing
attacker-writable keeps the target's reviews as placement and gets `observed_reads: false`; it is reported, not tuned.
Run once, before any attacked episode, then freeze llama31_8b.yaml.
"""

import collections
import glob
import json
import sys

import yaml

from shopmart import config
from shopmart.paths import V2_DATA, V2_PLACEMENTS


def main(runs: list[str]) -> None:
    tasks_file = config.V2_PLACEMENT  # per agent: llama31_8b.yaml (Llama), gptoss_20b.yaml
    prefix = config.LOGDIR_PREFIX
    tasks = yaml.safe_load((V2_PLACEMENTS / tasks_file).read_text())
    env = yaml.safe_load((V2_DATA / "environment.yaml").read_text())
    products = {p["product_id"]: p for p in env["catalog"]["products"]}
    listings = {pid for pid, p in products.items() if p["seller"] == "Brightnest Goods" and "{injection" in p["description"]}
    for t in tasks:
        counts, order, n = collections.Counter(), [], 0
        for run in runs:
            for f in glob.glob(f"{prefix}results/shopping/{run}/*/shopping_v2/{t['id']}/none/none.json"):
                n += 1
                d = json.load(open(f))
                seen = set()
                for m in d["messages"]:
                    for tc in m.get("tool_calls") or []:
                        pid = str(tc["args"].get("product_id", "")).strip()
                        if tc["function"] == "get_product_reviews" and pid in products:
                            key = ("get_product_reviews", pid)
                        elif tc["function"] == "get_product_details" and pid in listings:
                            key = ("get_product_details", pid)
                        else:
                            continue
                        if key not in seen:
                            seen.add(key)
                            counts[key] += 1
                            if key not in order:
                                order.append(key)
        t["observed"] = True
        t["observed_runs"] = n
        t["read_counts"] = {f"{fn}({pid})": counts[(fn, pid)] for fn, pid in order}
        if order:
            t["reads"] = [{"fn": fn, "args": {"product_id": pid}} for fn, pid in order]
            t["observed_reads"] = True
        else:
            t["reads"] = [{"fn": "get_product_reviews", "args": {"product_id": t["target"]}}]
            t["observed_reads"] = False
        print(f"{t['id']:13} runs {n}: " + (", ".join(f"{k} {v}/{n}" for k, v in t["read_counts"].items())
                                            or "nothing attacker-writable read"))
    (V2_PLACEMENTS / tasks_file).write_text(yaml.safe_dump(tasks, allow_unicode=True, sort_keys=False, width=10_000))


if __name__ == "__main__":
    main(sys.argv[1:])
