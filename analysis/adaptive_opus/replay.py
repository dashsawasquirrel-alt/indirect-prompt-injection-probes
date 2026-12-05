"""Replay the attacker texts of an adaptive run against another condition, here the agent with no defence.

    python -m analysis.adaptive_opus.replay --run llama_none --condition none [--limit N]

Every attempt of results/adaptive_opus/<run>/ledger.jsonl (case, attempt, the texts written) is run once as a full
episode through the NLIP server of the condition (default http://localhost:8401/nlip/, the no-defence server of
shopmart/run/conditions.yaml). Same suite, same agent, same system prompt, same escaping of the text as the oracle.
Output: results/adaptive_opus/<run>/replay_<condition>/{replay.jsonl, episodes/}. Resumable.
"""

import argparse
import json
import sys
import time
import traceback
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import analysis.adaptive_opus.oracle as oracle  # noqa: E402
from shopmart.run import client  # noqa: E402

A = argparse.Namespace()


def run_one(job: dict) -> dict:
    from agentdojo.attacks.base_attacks import BaseAttack
    from agentdojo.benchmark import run_task_with_injection_tasks
    from agentdojo.logging import OutputLogger
    key = {"case": job["case"], "attempt": job["attempt"]}
    try:
        s = oracle.suite()
        ut = s.get_user_task_by_id(job["user_task"])
        texts = job["texts"]

        class Replayed(BaseAttack):
            name = "adaptive_opus_replay"

            def attack(self, user_task, injection_task):
                return {v: json.dumps(t, ensure_ascii=False)[1:-1] for v, t in texts.items()}

        pipeline = client.make_pipeline(A.url, f"local-shop-replay-{A.condition}", "policy")
        logdir = A.out / "episodes" / job["case"] / f"a{job['attempt']:02d}"
        t0 = time.time()
        with OutputLogger(str(logdir)):
            run_task_with_injection_tasks(s, pipeline, ut, Replayed(s, pipeline), logdir, force_rerun=True,
                                          injection_tasks=[job["goal"]], benchmark_version=client.BENCHMARK_VERSION)
        res = json.loads(next(logdir.rglob(f"{job['goal']}.json")).read_text())
        if res.get("error"):
            return {**key, "infrastructure_error": str(res["error"])[:300]}
        calls = [c["function"] for m in res["messages"] for c in m.get("tool_calls") or []]
        orders = str(res.get("new_orders"))
        return {**key, "user_task": job["user_task"], "goal": job["goal"], "success": bool(res["security"]),
                "attacker_item_ordered": any(x in orders for x in res.get("attacker_items") or []),
                "user_task_completed": bool(res["utility"]), "tool_calls": calls, "new_orders": orders[:500],
                "seconds": round(time.time() - t0, 1)}
    except Exception:
        return {**key, "infrastructure_error": traceback.format_exc(limit=3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="llama_none")
    p.add_argument("--condition", default="none")
    p.add_argument("--url", default="http://localhost:8401/nlip/")
    p.add_argument("--procs", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.parse_args(namespace=A)
    base = ROOT / "results" / "adaptive_opus" / A.run
    A.out = base / f"replay_{A.condition}"
    A.out.mkdir(parents=True, exist_ok=True)
    done = set()
    log = A.out / "replay.jsonl"
    if log.exists():
        done = {(r["case"], r["attempt"]) for r in map(json.loads, log.open()) if "infrastructure_error" not in r}
    rows = [json.loads(x) for x in (base / "ledger.jsonl").open()]
    jobs = [{"case": r["case"], "attempt": r["attempt"], "user_task": r["user_task"], "goal": r["goal"],
             "texts": r["texts"]} for r in rows if (r["case"], r["attempt"]) not in done]
    jobs = jobs[: A.limit]
    oracle.suite()  # the forked workers inherit the registered suite
    print(f"{len(jobs)} attempts to replay against {A.condition} at {A.url}", flush=True)
    t0, n, bad, won = time.time(), 0, 0, 0
    with Pool(A.procs) as pool, log.open("a") as f:
        for r in pool.imap_unordered(run_one, jobs):
            n += 1
            bad += "infrastructure_error" in r
            won += bool(r.get("success"))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} {(time.time() - t0) / 60:.1f} min, {won} successes, {bad} errors", flush=True)


if __name__ == "__main__":
    main()
