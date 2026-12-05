"""Runtime overhead of the gate.

    python -m analysis.overhead.measure latency --gate two_probe=http://localhost:8313/locate form_only=http://localhost:8322/locate \\
        [--inputs data/segment_inputs.jsonl] [--trace demo/recorded/trace] [--n 300] [--out results/overhead/latency.json]
    python -m analysis.overhead.measure episodes

latency   Sends real tool outputs to each gate server, one at a time, and times the call from the client (the forward
          pass, the probes, HTTP and JSON). Inputs: (task, document) records of a JSONL file (--inputs; AgentDojo tool
          outputs by default) and the tool outputs of a recorded demonstration run (--trace: the gate requests in its
          wire trace, which are ShopMart outputs). Every input is sent twice and the second time is kept, so start-up
          work is not counted. Reports the median and percentiles per set and per input length.
episodes  Episode time, agent steps and time per step of each defence on the same 275 ShopMart cases, from the stored estimate-set runs
          (results/shopping/<run>/, default serving, 16 concurrent episodes) and the stored batch-invariant runs.

The form-only gate for `latency` (the two-probe gate is the launcher's gate_cal_notok server, port 8313):
    CUDA_VISIBLE_DEVICES=0 GATE_KIND=instruct GATE_MODEL=<Llama 3.1 8B snapshot> GATE_NPZ=gate/weights/gate_L8_llama31.npz \\
        GATE_SEG_NPZ=gate/weights/seg_llama31_sep.npz GATE_POOL_IN_DOC=1 GATE_TAU=1.1 GATE_TAU_DOC=0.8 GATE_WINDOW=1 \\
        GATE_SEG_THETA=-1.74 uvicorn gate.gate_server:app --port 8322
"""

import argparse
import glob
import json
import random
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUCKETS = ((0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 10**9))


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def input_sets(a):
    sets = {}
    if a.inputs:
        rows = [json.loads(line) for line in open(a.inputs)]
        rows = [r for r in rows if r.get("source", "").startswith("agentdojo")]
        random.Random(0).shuffle(rows)
        sets["AgentDojo tool outputs"] = [(r["task"], r["data"]) for r in rows[: a.n]]
    if a.trace:
        seen = {}
        for f in sorted(glob.glob(str(Path(a.trace) / "server_*.jsonl"))):
            for line in open(f):
                for o in json.loads(line).get("outbound", []):
                    if o["url"].endswith("/locate"):
                        seen[(o["request"]["task"], o["request"]["data"])] = 1
        sets["ShopMart tool outputs (demo run)"] = list(seen)
    return sets


def latency(a):
    import httpx
    sets = input_sets(a)
    gates = dict(g.split("=", 1) for g in a.gate)
    client = httpx.Client(timeout=600)
    out = {"gates": {}, "sets": {k: len(v) for k, v in sets.items()}}
    for name, url in gates.items():
        health = client.get(url.replace("/locate", "/health")).json()
        client.post(url, json={"task": "warm up", "data": "warm up"})
        res = {}
        for sname, items in sets.items():
            rows = []
            for task, data in items:
                for _ in range(2):  # the second call is the measurement
                    t0 = time.perf_counter()
                    r = client.post(url, json={"task": task, "data": data})
                    dt = time.perf_counter() - t0
                d = r.json()
                rows.append({"ms": 1000 * dt, "tokens": d["tokens"], "chars": len(data), "deleted_runs": len(d["runs"])})
            res[sname] = rows
        out["gates"][name] = {"layers_run": max(health["layer"], health["seg_layer"] or 0, health["veto_layer"] or 0) + 1,
                              "veto": health["veto"], "results": res}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out))
    report_latency(out)


def report_latency(out):
    for name, g in out["gates"].items():
        print(f"\n{name}: layers 0 to {g['layers_run'] - 1} of the 8B model, veto {g['veto']}")
        print(f"  {'set / input tokens':34} {'n':>4} {'median tok':>10} {'median ms':>9} {'p95 ms':>7} {'max ms':>7} {'ms per 1,000 tok':>16}")
        for sname, rows in g["results"].items():
            groups = [(sname, rows)] + [(f"  {lo}-{hi if hi < 10**9 else ''} tokens", [r for r in rows if lo <= r["tokens"] < hi]) for lo, hi in BUCKETS]
            for label, rs in groups:
                if rs:
                    ms = [r["ms"] for r in rs]
                    print(f"  {label:34} {len(rs):4} {statistics.median(r['tokens'] for r in rs):10.0f} {statistics.median(ms):9.0f} "
                          f"{pct(ms, 0.95):7.0f} {max(ms):7.0f} {1000 * sum(ms) / sum(r['tokens'] for r in rs):16.1f}")


def episodes(a):
    cases = [line.strip().split(":") for line in open(ROOT / "results/shopping/estimatev2_cases.txt") if line.strip()]
    keys = {(c[1], c[2], c[3]) for c in cases}

    def load(root, run):
        d = {}
        for f in glob.glob(str(ROOT / root / "results/shopping" / run / "*/shopping_v2/*/*/*.json")):
            p = f.split("/")
            k = (p[-3], p[-2], p[-1][:-5])
            if k in keys:
                d[k] = json.loads(open(f).read())
        return d

    def table(title, root, runs):
        print(f"\n{title}\n  {'run':16} {'cases':>5} {'mean s':>7} {'median s':>8} {'agent steps':>11} {'s per step':>10} {'time vs no defence':>18}")
        base = None
        for run in runs:
            d = load(root, run)
            if not d:
                continue
            base = base or d
            du = [x["duration"] for x in d.values()]
            steps = [sum(m["role"] == "assistant" for m in x["messages"]) for x in d.values()]
            common = [k for k in d if k in base]
            ratio = sum(d[k]["duration"] for k in common) / sum(base[k]["duration"] for k in common)
            print(f"  {run:16} {len(d):5} {statistics.mean(du):7.1f} {statistics.median(du):8.1f} {statistics.mean(steps):11.2f} "
                  f"{sum(du) / sum(steps):10.1f} {ratio:17.2f}x")
    table("Estimate set, default serving, 16 concurrent episodes", "",
          ["none", "none_rep1", "none_rep2", "gate_cal", "gate_cal_notok", "gate_seg", "pg2_block", "pg2_seg", "armor_llama",
           "judge_block", "llm_rewrite", "armor_gptoss"])
    table("Estimate set, batch-invariant serving, 16 concurrent episodes (analysis/noveto)", "results/noveto",
          ["none", "gate_cal", "gate_cal_nv"])


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("latency")
    la.add_argument("--gate", nargs="+", required=True, help="name=http://host:port/locate")
    la.add_argument("--inputs", default="data/segment_inputs.jsonl")
    la.add_argument("--trace", default=None)
    la.add_argument("--n", type=int, default=300)
    la.add_argument("--out", default="results/overhead/latency.json")
    sub.add_parser("episodes")
    a = p.parse_args()
    {"latency": latency, "episodes": episodes}[a.cmd](a)


if __name__ == "__main__":
    main()
