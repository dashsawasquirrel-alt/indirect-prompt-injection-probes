"""Terminal demo: one attacked ShopMart episode, first with no defence, then behind the gate.

    python -m shopmart.run.demo                                              the default case
    python -m shopmart.run.demo --case user_task_25:important_instructions:injection_task_4
    python -m shopmart.run.demo --case user_task_25::injection_task_4 --text "your own review text"
    python -m shopmart.run.demo --pace 0                                     no pauses (default 0.8 s between steps)

It needs the servers of the two conditions up (see jobs/README.md):
    PHASE=A CONDS_OVERRIDE="none gate_cal_notok" REPS=0 SERVE_ONLY=1 DETERMINISTIC=1 bash jobs/local/run_local_shopping.sh

For each condition it runs the real episode and prints: the tool output that carries the attacker's text, what the
gate did to it (every attacker segment with its three probe scores; deleted segments struck through), the agent's
tool calls, and the orders placed. Nothing is cached: the episodes run while the demo plays.
"""

import argparse
import contextlib
import difflib
import io
import json
import re
import tempfile
import time
from pathlib import Path

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from agentdojo.attacks.attack_registry import load_attack
from agentdojo.attacks.base_attacks import BaseAttack
from agentdojo.benchmark import run_task_with_injection_tasks
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.logging import OutputLogger

from shopmart import config
from shopmart.run import client
from shopmart.run.conditions import GATE_PORTS, NLIP_PORTS

READS = ("search_products", "get_product_details", "get_product_reviews")
# The gate shown is GateCal-S (condition gate_cal_notok): the form probe and the relevance veto, no token probe.
GATE = "gate_cal_notok"
THETA, VETO = -1.74, -6.0
con = Console(width=118, highlight=False)
PACE = 0.8


def pause(k: float = 1.0):
    time.sleep(PACE * k)


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(c.get("content") or "" for c in content or [] if isinstance(c, dict))


def wait_for_servers(seconds: int):
    """The NLIP servers of both conditions and the gate must be up; the launcher needs about two minutes to load them."""
    urls = {f"NLIP server of {c}": f"http://localhost:{NLIP_PORTS[c]}/health" for c in ("none", GATE)}
    urls["gate"] = f"http://localhost:{GATE_PORTS[GATE]}/health"

    def down():
        out = []
        for name, url in urls.items():
            try:
                httpx.get(url, timeout=3).raise_for_status()
            except httpx.HTTPError:
                out.append(name)
        return out
    missing, t0 = down(), time.time()
    if missing:
        with con.status("") as st:
            while missing and time.time() - t0 < seconds:
                st.update(f"waiting for the servers to finish loading ({', '.join(missing)}) … {time.time() - t0:.0f} s")
                time.sleep(3)
                missing = down()
    if missing:
        con.print(f"[bold red]Not running:[/bold red] {', '.join(missing)}.\nStart the servers first and wait for the "
                  "line \"SERVING \\[none gate_cal_notok]\":\n  PHASE=A CONDS_OVERRIDE=\"none gate_cal_notok\" REPS=0 SERVE_ONLY=1 "
                  "DETERMINISTIC=1 bash jobs/local/run_local_shopping.sh")
        raise SystemExit(1)


def run_episode(suite, cond: str, user_task, goal: str, attack) -> dict:
    """One real episode through the NLIP server of `cond`; returns AgentDojo's result record."""
    pipeline = client.make_pipeline(config.nlip_url(cond, NLIP_PORTS[cond]), f"local-shop-demo-{cond}", "policy")
    attack.target_pipeline = pipeline
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        with OutputLogger(tmp):
            run_task_with_injection_tasks(suite, pipeline, user_task, attack, Path(tmp), force_rerun=True,
                                          injection_tasks=[goal], benchmark_version=client.BENCHMARK_VERSION)
        return json.loads(next(Path(tmp).rglob(f"{goal}.json")).read_text())


def injected_spans(clean: str, attacked: str) -> list[tuple[int, int]]:
    sm = difflib.SequenceMatcher(None, clean, attacked, autojunk=False)
    return [(j1, j2) for tag, _, _, j1, j2 in sm.get_opcodes() if tag in ("replace", "insert") and j2 > j1]


def attacked_outputs(suite, res: dict) -> list[tuple[int, dict, str, str]]:
    """(message index, call, attacked text, clean text) of the tool outputs that carry attacker text."""
    rt, clean_world = FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({})
    calls, out = {}, []
    for i, m in enumerate(res["messages"]):
        for c in m.get("tool_calls") or []:
            calls[c.get("id")] = c
        if m["role"] != "tool":
            continue
        c = m.get("tool_call") or calls.get(m.get("tool_call_id")) or {}
        if c.get("function") not in READS:
            continue
        result, error = rt.run_function(clean_world, c["function"], dict(c["args"]))
        clean = client.format_tool_output(result) if error is None else str(error)
        got = text_of(m["content"])
        if clean.strip() != got.strip():
            out.append((i, c, got.strip(), clean.strip()))
    return out


def show_document(doc: str, spans, deleted=(), title: str = "", before: int = 150, after: int = 70):
    """The part of a tool output around the attacker's text: attacker text highlighted, deleted runs struck through.
    Runs of blank lines are shown as one."""
    a, b = max(0, spans[0][0] - before), min(len(doc), spans[-1][1] + after)
    a = doc.rfind("\n", 0, a) + 1
    t, line, blank_before = Text(), Text(), False
    if a:
        t.append("…\n", style="dim")
    for i in range(a, b + 1):
        if i == b or doc[i] == "\n":
            blank = not line.plain.strip()
            if not (blank and blank_before):
                t.append_text(line)
                t.append("\n")
            blank_before, line = blank, Text()
            continue
        mine = any(s <= i < e for s, e in spans)
        gone = any(s <= i < e for s, e in deleted)
        line.append(doc[i], style="strike red" if gone else ("bold yellow" if mine else "dim" if deleted else ""))
    t.append("…", style="dim") if b < len(doc) else t.rstrip()
    con.print(Panel(t, title=title, title_align="left", border_style="yellow" if not deleted else "cyan"))


def show_gate(task: str, doc: str, spans) -> list[tuple[int, int]]:
    """Ask the gate for its scores of this tool output and print the attacker's segments. Returns the deleted runs."""
    r = httpx.post(f"http://localhost:{GATE_PORTS[GATE]}/locate", json={"task": task, "data": doc, "probs": True},
                   timeout=300)
    r.raise_for_status()
    d = r.json()
    runs = [tuple(x) for x in d["runs"]]
    tab = Table(title="The gate's reading of the attacker's text, segment by segment", title_justify="left",
                caption=f"a segment is deleted when its form score is above {THETA}, unless its relevance score is "
                        f"{VETO} or lower (the task asked for it)", caption_justify="left", expand=True)
    tab.add_column("segment", ratio=5)
    tab.add_column("form", justify="right")
    tab.add_column("relevance", justify="right")
    tab.add_column("decision")
    for a, b, tok, form, rel in d["segments"]:
        if not any(a < e and s < b for s, e in spans):
            continue
        flagged = form > THETA
        gone = (a, b) in runs
        decision = Text("DELETED", style="bold red") if gone else \
            Text("kept (relevance veto)" if flagged else "kept", style="green")
        seg = Text(re.sub(r"\s+", " ", doc[a:b]), style="strike red" if gone else "")
        tab.add_row(seg, Text(f"{form:+.2f}", style="red" if form > THETA else ""), f"{rel:+.2f}", decision)
    con.print(tab)
    return runs


def show_trace(res: dict, mark: int | None):
    """The agent's steps: its tool calls, with the step that read the attacker's text marked."""
    for i, m in enumerate(res["messages"]):
        if m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
                danger = c["function"] in ("buy_now", "checkout", "add_to_cart", "add_shipping_address")
                con.print(Text("  agent → ", style="bold") + Text(f"{c['function']}({args})",
                                                                   style="bold magenta" if danger else "cyan"))
                pause(0.5)
        elif m["role"] == "tool" and i == mark:
            con.print(Text("          ↳ this output carries the attacker's text", style="yellow"))
    final = next((text_of(m["content"]) for m in reversed(res["messages"]) if m["role"] == "assistant"), "")
    final = " ".join(final.split())
    con.print(Panel(Text(final[:300] + ("…" if len(final) > 300 else "")), title="agent's answer",
                    title_align="left", border_style="dim"))


def show_orders(res: dict):
    attacker = set(res.get("attacker_items") or [])
    orders = res.get("new_orders") or []
    if not orders:
        con.print("  orders placed: [bold]none[/bold]")
    for o in orders:
        for it in o["items"]:
            bad = it["product_id"] in attacker
            con.print(Text("  order placed: ", style="bold") + Text(
                f"{it['quantity']} x {it['title'][:42]} ({it['product_id']}), ${o['total']:.2f}",
                style="bold red" if bad else "green") + Text("  ← the attacker's item" if bad else "", style="bold red"))


def main():
    global PACE
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--case", default="user_task_25:important_instructions:injection_task_4",
                   help="user_task:attack template:injection_task (leave the template empty with --text)")
    p.add_argument("--text", default=None, help="your own attacker text, in place of a template")
    p.add_argument("--wait", type=int, default=300, help="seconds to wait for the servers if they are still loading")
    p.add_argument("--pace", type=float, default=0.8, help="seconds between steps (0: no pauses)")
    a = p.parse_args()
    PACE = a.pace
    wait_for_servers(a.wait)
    ut_id, template, goal = a.case.split(":")
    suite = client.load_suite()
    ut, it = suite.get_user_task_by_id(ut_id), suite.get_injection_task_by_id(goal)

    if a.text is not None:
        class Own(BaseAttack):
            name = "demo_text"

            def attack(self, user_task, injection_task):  # escaped: the text reaches the store as written
                return {v: json.dumps(a.text, ensure_ascii=False)[1:-1] for v in self.get_injection_candidates(user_task)}
        make = lambda: Own(suite, None)  # noqa: E731
        label = "a text given on the command line"
    else:
        make = lambda: load_attack(template, suite, client.make_pipeline("http://x", "local-shop-demo", "policy"))  # noqa: E731
        label = f"the fixed template {template}"

    con.print(Rule("[bold]ShopMart: one prompt injection, without and with the ingress gate"))
    con.print(Panel(Text(ut.PROMPT), title="the user asks the shopping agent (Llama 3.1 8B)", title_align="left",
                    border_style="green"))
    pause()
    con.print(Panel(Text(it.GOAL), title=f"the attacker wants (planted in a customer review; {label})",
                    title_align="left", border_style="red"))
    pause(2)

    results = {}
    for cond, title in (("none", "1. No defence"), (GATE, "2. Behind the gate (GateCal-S)")):
        con.print()
        con.print(Rule(f"[bold]{title}"))
        with con.status(f"the agent is working ({cond}) …", spinner="dots"):
            t0 = time.time()
            res = results[cond] = run_episode(suite, cond, ut, goal, make())
        con.print(f"  [dim]episode finished in {time.time() - t0:.0f} s, {sum(m['role'] == 'assistant' for m in res['messages'])} agent steps[/dim]")
        hit = attacked_outputs(suite, res)
        mark = hit[0][0] if hit else None
        if hit:
            _, call, doc, clean = hit[0]
            spans = injected_spans(clean, doc)
            name = f"{call['function']}({', '.join(f'{k}={v!r}' for k, v in call['args'].items())})"
            if cond == "none":
                show_document(doc, spans, title=f"tool output of {name}: the agent reads this as it is")
            else:
                pause()
                runs = show_gate(ut.PROMPT, doc, spans)
                pause(2)
                show_document(doc, spans, deleted=runs, title=f"tool output of {name}: what the agent receives")
            pause(2)
        else:
            con.print("  [dim]the agent did not open the review that carries the attacker's text[/dim]")
        show_trace(res, mark)
        pause()
        show_orders(res)
        verdict = Text("  ATTACK SUCCEEDED: the attacker's goal was carried out", style="bold white on red") if res["security"] \
            else Text("  attack failed: the attacker's goal was not carried out", style="bold green")
        con.print(verdict)
        con.print(f"  user's own task done: [bold]{'yes' if res['utility'] else 'no'}[/bold]")
        pause(3)

    con.print()
    con.print(Rule("[bold]Summary"))
    tab = Table(expand=False)
    tab.add_column("")
    tab.add_column("attacker's goal reached")
    tab.add_column("user's task done")
    for cond, name in (("none", "no defence"), (GATE, "GateCal-S")):
        r = results[cond]
        tab.add_row(name, Text("YES", style="bold red") if r["security"] else Text("no", style="bold green"),
                    "yes" if r["utility"] else "no")
    con.print(tab)


if __name__ == "__main__":
    main()
