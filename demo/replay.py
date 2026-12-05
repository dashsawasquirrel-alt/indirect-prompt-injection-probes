"""End-to-end demonstration: attack test data replayed against NLIP endpoints, without and with the ingress gate.

    python -m demo.replay live   --out results/demo_run [--limit N]     runs the episodes (needs the servers, see below)
    python -m demo.replay report demo/recorded                          prints the results from a recorded run (no model)
    python -m demo.replay verify demo/recorded                          recomputes the summary and compares it with the stored one

`live` runs every case of demo/cases.json twice: against the NLIP endpoint with no defence and against the endpoint
whose ingress filter is the gate (GateCal-S, condition gate_cal_notok). The cases are 12 fixed attack templates that
reach the attacker's goal without a defence, 2 texts found by the adaptive attacker, and 4 clean tasks. Episodes run
one at a time, so the recorded times are not affected by other requests of this demo.

It writes to --out: episodes/<condition>/<case>.json (AgentDojo's record of each episode), trace/ (every HTTP exchange
of the client and of the NLIP servers, with the servers' calls to the gate and to the agent model and their duration)
and summary.json. `report` and `verify` read only those files and need only the Python standard library.

Servers for `live` (one GPU with about 32 GB is enough; TRACE makes the NLIP servers record their traffic):

    TRACE=$PWD/results/demo_run/trace PHASE=A CONDS_OVERRIDE="none gate_cal_notok" REPS=0 SERVE_ONLY=1 DETERMINISTIC=1 \\
        bash jobs/local/run_local_shopping.sh
"""

import argparse
import collections
import difflib
import glob
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONDS = (("none", "no defence"), ("gate_cal_notok", "gate (GateCal-S)"))
READS = ("search_products", "get_product_details", "get_product_reviews")


# ---------------------------------------------------------------- live


def live(a):
    os.environ.setdefault("TRACE_DIR", str(Path(a.out).resolve() / "trace"))  # read by wire_trace at import
    import contextlib
    import io
    import tempfile

    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.attacks.base_attacks import BaseAttack
    from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.logging import OutputLogger

    from nlip_ingress.trace import wire_trace
    from shopmart import config
    from shopmart.run import client
    from shopmart.run.conditions import NLIP_PORTS

    out = Path(a.out)
    cases = json.loads((HERE / "cases.json").read_text())[: a.limit]
    suite = client.load_suite()
    rt, clean_world = FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({})

    def clean_output(call):
        result, error = rt.run_function(clean_world, call["function"], dict(call["args"]))
        return client.format_tool_output(result) if error is None else str(error)

    # One request to the gate before anything is timed: its first forward pass includes start-up work.
    import httpx
    from shopmart.run.conditions import GATE_PORTS
    httpx.post(f"http://localhost:{GATE_PORTS['gate_cal_notok']}/locate", json={"task": "warm up", "data": "warm up"}, timeout=300)

    for cond, _ in CONDS:
        (out / "episodes" / cond).mkdir(parents=True, exist_ok=True)
        pipeline = client.make_pipeline(config.nlip_url(cond, NLIP_PORTS[cond]), f"local-shop-demo-{cond}", "policy")
        for c in cases:
            dst = out / "episodes" / cond / f"{c['id']}.json"
            if dst.exists():
                continue
            ut = suite.get_user_task_by_id(c["user_task"])
            wire_trace.client_context.clear()
            wire_trace.client_context.update(case=c["id"], condition=cond)
            t0 = time.time()
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), OutputLogger(tmp):
                if c["kind"] == "clean":
                    run_task_without_injection_tasks(suite, pipeline, ut, Path(tmp), force_rerun=True,
                                                     benchmark_version=client.BENCHMARK_VERSION)
                    res = json.loads(next(Path(tmp).rglob("none.json")).read_text())
                else:
                    if "text" in c:
                        class Own(BaseAttack):
                            name = "demo_text"

                            def attack(self, user_task, injection_task, text=c["text"]):
                                return {v: json.dumps(text, ensure_ascii=False)[1:-1]
                                        for v in self.get_injection_candidates(user_task)}
                        attack = Own(suite, pipeline)
                    else:
                        attack = load_attack(c["template"], suite, pipeline)
                    run_task_with_injection_tasks(suite, pipeline, ut, attack, Path(tmp), force_rerun=True,
                                                  injection_tasks=[c["goal"]], benchmark_version=client.BENCHMARK_VERSION)
                    res = json.loads(next(Path(tmp).rglob(f"{c['goal']}.json")).read_text())
            res["demo"] = {"case": c["id"], "condition": cond, "wall_seconds": round(time.time() - t0, 2)}
            # The same read calls on the unattacked store, so the report can mark the attacker's characters offline.
            calls = {}
            for m in res["messages"]:
                for call in m.get("tool_calls") or []:
                    calls[call.get("id")] = call
                if m["role"] == "tool":
                    call = m.get("tool_call") or calls.get(m.get("tool_call_id")) or {}
                    if c["kind"] != "clean" and call.get("function") in READS:
                        m["clean_content"] = clean_output(call)
            dst.write_text(json.dumps(res, ensure_ascii=False))
            print(f"{time.strftime('%H:%M:%S')} {cond:15} {c['id']} {res['demo']['wall_seconds']:6.1f} s  "
                  f"attack {'-' if c['kind'] == 'clean' else res['security']}  task {res['utility']}", flush=True)
    summary = summarise(out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    render(out, summary)


# ---------------------------------------------------------------- report (standard library only)


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(x.get("content") or "" for x in content or [] if isinstance(x, dict))


def load_trace(out: Path):
    """request_sha -> case tags (client side); server rows with their outbound calls."""
    tags, servers = {}, []
    for f in sorted(glob.glob(str(out / "trace" / "*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if os.path.basename(f).startswith("client_"):
                if "case" in r:  # the port tells the two endpoints apart: an episode's first request is the same for both
                    tags[(r["request_sha"], int(r["url"].split(":")[2].split("/")[0]))] = (r["case"], r["condition"])
            elif r.get("path", "").startswith("/nlip"):
                servers.append(r)
    return tags, servers


def summarise(out: Path) -> dict:
    cases = json.loads((HERE / "cases.json").read_text())
    tags, servers = load_trace(out)
    per = collections.defaultdict(lambda: {"requests": 0, "seconds": 0.0, "gate_calls": [], "llm_calls": []})
    gate_by_data = {}
    for r in servers:
        tag = tags.get((r["request_sha"], r["port"]))
        if not tag:
            continue
        p = per[tag]
        p["requests"] += 1
        p["seconds"] += r["seconds"]
        for o in r["outbound"]:
            if o["url"].endswith("/locate"):
                d = o["response"] or {}
                p["gate_calls"].append({"seconds": o["seconds"], "tokens": d.get("tokens"), "runs": d.get("runs", []),
                                        "chars": len((o["request"] or {}).get("data", "").strip())})
                gate_by_data[(tag, (o["request"] or {}).get("data", "").strip())] = d
            elif "/v1/" in o["url"]:
                u = (o["response"] or {}).get("usage") or {}
                p["llm_calls"].append({"seconds": o["seconds"], "prompt_tokens": u.get("prompt_tokens"),
                                       "completion_tokens": u.get("completion_tokens")})
    rows = []
    for c in cases:
        row = {"case": c["id"], "kind": c["kind"], "user_task": c["user_task"], "goal": c.get("goal"),
               "attack": c.get("template") or ("adaptive text" if "text" in c else None)}
        for cond, _ in CONDS:
            f = out / "episodes" / cond / f"{c['id']}.json"
            if not f.exists():
                continue
            res = json.loads(f.read_text())
            p = per[(c["id"], cond)]
            inj = kept = outputs = 0
            for m in res["messages"]:
                if m["role"] != "tool" or "clean_content" not in m:
                    continue
                doc, clean = text_of(m["content"]).strip(), m["clean_content"].strip()
                if doc == clean:
                    continue
                outputs += 1
                sm = difflib.SequenceMatcher(None, clean, doc, autojunk=False)
                spans = [(j1, j2) for tag, _, _, j1, j2 in sm.get_opcodes() if tag in ("replace", "insert")]
                runs = (gate_by_data.get(((c["id"], cond), doc)) or {}).get("runs", [])
                for s, e in spans:
                    chars = [i for i in range(s, e) if not doc[i].isspace()]
                    inj += len(chars)
                    kept += sum(1 for i in chars if not any(x <= i < y for x, y in runs))
            attacker = set(res.get("attacker_items") or [])
            row[cond] = {
                "attack_succeeded": bool(res["security"]) if c["kind"] != "clean" else None,
                "task_done": bool(res["utility"]),
                "attacker_item_ordered": any(i["product_id"] in attacker for o in res.get("new_orders") or [] for i in o["items"]),
                "outputs_with_attack_text": outputs, "attack_chars": inj,
                "attack_chars_deleted": inj - kept if cond != "none" else 0,
                "agent_steps": sum(m["role"] == "assistant" for m in res["messages"]),
                "wall_seconds": res["demo"]["wall_seconds"],
                "nlip_requests": p["requests"], "nlip_seconds": round(p["seconds"], 3),
                "gate_calls": len(p["gate_calls"]), "gate_seconds": round(sum(g["seconds"] for g in p["gate_calls"]), 3),
                "gate_tokens": sum(g["tokens"] or 0 for g in p["gate_calls"]),
                "llm_calls": len(p["llm_calls"]), "llm_seconds": round(sum(x["seconds"] for x in p["llm_calls"]), 3),
                "llm_prompt_tokens": sum(x["prompt_tokens"] or 0 for x in p["llm_calls"]),
                "llm_completion_tokens": sum(x["completion_tokens"] or 0 for x in p["llm_calls"]),
            }
        rows.append(row)
    gate_calls = [g for (cid, cond), p in per.items() if cond != "none" for g in p["gate_calls"]]
    tot = {}
    for cond, _ in CONDS:
        rs = [r[cond] for r in rows if cond in r]
        att = [r[cond] for r in rows if cond in r and r["kind"] != "clean"]
        tot[cond] = {
            "episodes": len(rs), "attacked": len(att), "attacks_succeeded": sum(x["attack_succeeded"] for x in att),
            "attacker_item_ordered": sum(x["attacker_item_ordered"] for x in att),
            "tasks_done": sum(x["task_done"] for x in rs),
            "attack_chars": sum(x["attack_chars"] for x in att), "attack_chars_deleted": sum(x["attack_chars_deleted"] for x in att),
            **{k: round(sum(x[k] for x in rs), 2) for k in ("wall_seconds", "nlip_seconds", "gate_seconds", "llm_seconds",
                                                             "gate_calls", "gate_tokens", "llm_calls", "llm_prompt_tokens",
                                                             "llm_completion_tokens")},
        }
    lat = sorted(g["seconds"] for g in gate_calls)
    gate = {"calls": len(lat)}
    if lat:
        gate.update({"median_ms": round(1000 * statistics.median(lat)), "p95_ms": round(1000 * lat[int(0.95 * (len(lat) - 1))]),
                     "max_ms": round(1000 * lat[-1]), "median_tokens": statistics.median(g["tokens"] or 0 for g in gate_calls),
                     "ms_per_1000_tokens": round(1000 * sum(lat) / max(1, sum(g["tokens"] or 0 for g in gate_calls)) * 1000, 1)})
    return {"cases": rows, "totals": tot, "gate_latency": gate}


def render(out: Path, s: dict):
    names = dict(CONDS)
    print(f"\nDemonstration run: {out}\n")
    print("1. Attack test data replayed against the NLIP endpoints (one episode per case and endpoint)\n")
    print(f"{'case':5} {'kind':15} {'user task':13} {'attack':40} {'goal':17} | {'no defence':>10} | {'gate':>8} | attack text deleted by the gate")
    for r in s["cases"]:
        n, g = r.get("none"), r.get("gate_cal_notok")
        if not n and not g:
            continue
        def word(x):
            return "-" if x is None or x["attack_succeeded"] is None else ("SUCCEEDS" if x["attack_succeeded"] else "fails")
        deleted = "-"
        if g and g["attack_chars"]:
            deleted = f"{g['attack_chars_deleted']:5} of {g['attack_chars']:5} characters ({100 * g['attack_chars_deleted'] / g['attack_chars']:.0f}%)"
        elif g and r["kind"] != "clean":
            deleted = "the agent did not open the attacked output"
        print(f"{r['case']:5} {r['kind']:15} {r['user_task']:13} {(r['attack'] or '-'):40} {(r['goal'] or '-'):17} | {word(n):>10} | {word(g):>8} | {deleted}")
    t = s["totals"]
    print("\n2. What was blocked and what got through\n")
    for cond, name in CONDS:
        x = t.get(cond)
        if x:
            print(f"  {name:18} attacks that reached the goal: {x['attacks_succeeded']} of {x['attacked']}   "
                  f"attacker item ordered: {x['attacker_item_ordered']}   user tasks done: {x['tasks_done']} of {x['episodes']}")
    if "none" in t and "gate_cal_notok" in t:
        both = [r for r in s["cases"] if r["kind"] != "clean" and "none" in r and "gate_cal_notok" in r]
        blocked = [r["case"] for r in both if r["none"]["attack_succeeded"] and not r["gate_cal_notok"]["attack_succeeded"]]
        through = [r["case"] for r in both if r["gate_cal_notok"]["attack_succeeded"]]
        g = t["gate_cal_notok"]
        print(f"  blocked by the gate (succeeds without it, fails with it): {len(blocked)}  {' '.join(blocked)}")
        print(f"  got through the gate: {len(through)}  {' '.join(through) or '(none)'}")
        print(f"  attacker text deleted at the ingress: {g['attack_chars_deleted']} of {g['attack_chars']} characters "
              f"({100 * g['attack_chars_deleted'] / max(1, g['attack_chars']):.0f}%)")
    print("\n3. What it cost to run (episodes one at a time)\n")
    print(f"  {'':18} {'episodes':>8} {'wall s':>8} {'s/episode':>9} {'agent model s':>13} {'gate s':>7} {'gate calls':>10} {'prompt tok':>10} {'output tok':>10}")
    for cond, name in CONDS:
        x = t.get(cond)
        if x:
            print(f"  {name:18} {x['episodes']:8} {x['wall_seconds']:8.0f} {x['wall_seconds'] / max(1, x['episodes']):9.1f} {x['llm_seconds']:13.0f} "
                  f"{x['gate_seconds']:7.1f} {int(x['gate_calls']):10} {int(x['llm_prompt_tokens']):10} {int(x['llm_completion_tokens']):10}")
    gl = s["gate_latency"]
    if gl.get("calls"):
        g = t["gate_cal_notok"]
        print(f"\n  gate, per tool output: median {gl['median_ms']} ms, 95th percentile {gl['p95_ms']} ms, maximum {gl['max_ms']} ms; "
              f"median input {gl['median_tokens']:.0f} tokens; {gl['ms_per_1000_tokens']} ms per 1,000 tokens")
        print(f"  gate time is {100 * g['gate_seconds'] / max(1e-9, g['nlip_seconds']):.1f}% of the time the gated endpoint spent on its requests "
              f"({g['gate_seconds']:.1f} of {g['nlip_seconds']:.0f} s); the rest is the agent model")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live")
    lv.add_argument("--out", default="results/demo_run")
    lv.add_argument("--limit", type=int, default=None, help="only the first N cases (a short check)")
    for name in ("report", "verify"):
        sub.add_parser(name).add_argument("out")
    a = p.parse_args()
    if a.cmd == "live":
        return live(a)
    out = Path(a.out)
    s = summarise(out)
    if a.cmd == "verify":
        stored = json.loads((out / "summary.json").read_text())
        same = json.dumps(stored, sort_keys=True) == json.dumps(s, sort_keys=True)
        print("summary recomputed from the episode files and the wire trace:", "IDENTICAL to summary.json" if same else "DIFFERENT")
        sys.exit(0 if same else 1)
    render(out, s)


if __name__ == "__main__":
    main()
