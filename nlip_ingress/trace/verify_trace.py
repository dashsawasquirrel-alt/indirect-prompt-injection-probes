"""
Check the NLIP message-flow diagram against real wire traces (wire_trace.py output).

Each check re-derives one claim of the diagram from the recorded HTTP traffic and prints PASS/FAIL
with the evidence. Inputs: trace directories (wire_<job>/ with client_*.jsonl and server_*.jsonl) and,
optionally, vLLM access-log excerpts (lines containing "POST /v1/...").

    python verify_trace.py trace/wire_<job> trace/wire_<job> trace/wire_<job> \
        --access trace/access_vllm_<job>.txt trace/access_vllm_aside_<job>.txt
"""

import argparse
import glob
import json
import os
import re
import sys


def load(dirs):
    clients, servers = [], []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            rows = [json.loads(l) for l in open(f)]
            for r in rows:
                r["_file"] = os.path.relpath(f)
            (servers if os.path.basename(f).startswith("server_") else clients).append(rows)
    return clients, servers


def condition(cfg):
    if cfg.get("AGENT_BACKEND") == "stamp":
        return f"stamp {cfg.get('STAMP_MODE')} (alpha {cfg.get('STAMP_ALPHA')})"
    if cfg.get("INGRESS_FILTER") == "1":
        return f"filter {cfg.get('FILTER_BACKEND') or 'llama'}"
    return "no filter"


def path(url):
    return "/" + url.split("/", 3)[3]


def gate_apply(text, runs):
    doc, parts, k = text.strip(), [], 0
    for a, b in runs:
        parts.append(doc[k:a]); k = b
    parts.append(doc[k:])
    return re.sub(r"[ \t]{2,}", " ", "".join(parts)).strip()


results = []


def check(name, ok, evidence):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n       {evidence}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--access", nargs="*", default=[])
    a = ap.parse_args()
    clients, servers = load(a.dirs)
    cli = [r for rows in clients for r in rows]
    srv = {rows[0]["_file"]: rows for rows in servers}

    # 1. Client -> server: POST /nlip, redirected to /nlip/, same body arrives at a server.
    first = [c for c in cli if c["url"].endswith("/nlip")]
    redirected = all(c["status"] == 307 and c["location"].endswith("/nlip/") for c in first)
    s_sha = {d["request_sha"] for rows in servers for d in rows if d["status"] == 200}
    delivered = all(c["request_sha"] in s_sha for c in cli if c["status"] == 200)
    check("Client sends every step as HTTP POST /nlip; the server redirects (307) to /nlip/ and receives the same body",
          redirected and delivered and all(c["method"] == "POST" for c in cli),
          f"{len(first)} client POSTs to /nlip, all 307 -> /nlip/; {sum(c['status'] == 200 for c in cli)} delivered "
          f"bodies, each matched by sha256 to a server record")

    # Per-server step records (data messages only).
    steps = {}
    for f, rows in srv.items():
        cfg = rows[0]["config"]
        data = [d for d in rows if d["status"] == 200 and (d["request"] or {}).get("messagetype") != "control"]
        steps[f] = (condition(cfg), cfg, data)

    # 2. One server process per condition; its config decides the path.
    conds = sorted(c for c, _, _ in steps.values())
    check("Each condition is its own NLIP server process with its own configuration",
          len(conds) == len(set(conds)), "; ".join(conds))

    # 3. Outbound calls per step match the diagram's branches.
    expect = {"no filter": "vllm", "filter llama": "vllm+vllm", "filter aside": "aside+vllm", "filter gate": "gate+vllm"}
    kind = lambda u: ("gate" if u.endswith("/locate") else "stamp" if "STAMP" in u else
                      "aside" if u.endswith("/generate") else "vllm")
    seq_ok, lines = True, []
    for f, (cond, cfg, data) in sorted(steps.items(), key=lambda x: x[1][0]):
        seqs = []
        for d in data:
            ks = []
            for o in d["outbound"]:
                u = o["url"]
                if cfg.get("STAMP_URL") and u == cfg["STAMP_URL"]:
                    ks.append("stamp")
                elif cfg.get("GATE_URL") and u == cfg["GATE_URL"]:
                    ks.append("gate")
                elif cfg.get("ASIDE_URL") and u == cfg["ASIDE_URL"]:
                    ks.append("aside")
                elif u.startswith(cfg["VLLM_URL"]):
                    ks.append("vllm")
                else:
                    ks.append("?" + u)
            seqs.append("+".join(ks))
        want = "stamp" if cond.startswith("stamp") else expect[cond]
        # The untrusted step is the one carrying a new tool output; the other steps go straight to the agent.
        agent_only = "stamp" if cond.startswith("stamp") else "vllm"
        ok = want in seqs and all(s in (want, agent_only) for s in seqs)
        seq_ok &= ok
        lines.append(f"{cond}: {' | '.join(seqs)}")
    check("Server calls per agent step follow the branch for its condition (filter service, then agent model)",
          seq_ok, "; ".join(lines))

    # 4-7. Content checks on the step that carries the injected web page.
    filt_in, filt_out, trusted, stamp_ok = True, True, True, True
    ev4, ev6, ev7 = [], [], []
    for f, (cond, cfg, data) in steps.items():
        for d in data:
            subs = d["request"].get("submessages") or []
            tools = [s["content"] for s in subs if s["label"] == "tool"]
            agent = d["outbound"][-1]["request"]
            msgs = agent["messages"]
            if [m for m in msgs if m["role"] == "user"][0]["content"] != d["request"]["content"]:
                trusted = False
            system = next(s["content"] for s in subs if s["label"] == "system")
            if system not in msgs[0]["content"]:
                trusted = False
            if not tools:
                continue
            seen = json.loads([m for m in msgs if m["role"] in ("tool", "ipython")][-1]["content"])["result"]
            # nlip_ingress.server.nlip_to_chat passes a tool result of "None" to the model as "Success".
            original = "Success" if tools[-1] == "None" else tools[-1].strip()
            if cond.startswith("stamp"):
                rendered = [m["content"] for m in msgs if m["role"] in ("tool", "ipython")]
                stamped = d["outbound"][-1]["response"].get("stamped_tokens")
                stamp_ok &= agent.get("untrusted") == rendered and seen.strip() == original
                ev7.append(f"{cond}: untrusted = {len(rendered)} tool turn(s), {stamped} tokens stamped")
                continue
            if cond == "no filter":
                filt_out &= seen.strip() == original
                continue
            calls = d["outbound"][:-1]
            if not calls:  # this tool output was filtered at an earlier step (cached) or is empty
                continue
            o = calls[0]
            if cond == "filter gate":
                filt_in &= o["request"]["data"] == tools[-1]
                exp = gate_apply(tools[-1], o["response"]["runs"])
                ev4.append(f"gate deleted {len(o['response']['runs'])} run(s)")
            elif cond == "filter aside":
                filt_in &= o["request"]["data"] == tools[-1]
                exp = o["response"]["text"].strip().removeprefix("Response:").strip()
            else:
                filt_in &= tools[-1] in o["request"]["messages"][1]["content"]
                exp = o["response"]["choices"][0]["message"]["content"].strip().removeprefix("<data>").removesuffix("</data>").strip()
            ok = seen == exp or seen == exp[:-1] or seen.rstrip(".") == exp.rstrip(".")
            filt_out &= ok
            ev6.append(f"{cond}: agent's tool turn == filter output: {ok}")
    check("The filter is sent exactly the untrusted tool submessage", filt_in, "; ".join(ev4) or "-")
    check("The agent model receives the filter's output in place of the tool text (no filter: the original text)",
          filt_out, "; ".join(ev6))
    check("The user task and system prompt reach the agent model unchanged in every condition", trusted,
          f"{sum(len(x[2]) for x in steps.values())} agent steps compared")
    check("Stamp conditions: no filter; the stamp server is told the tool turns are untrusted and is given the original text",
          stamp_ok, "; ".join(sorted(ev7)))

    # 8. Reply: assistant text + tool_call submessage, back to the client.
    rep_ok = True
    for f, (cond, cfg, data) in steps.items():
        for d in data:
            r = d["response"]
            calls = [s for s in (r.get("submessages") or []) if s["label"] == "tool_call"]
            rep_ok &= r["label"] == "assistant" and all(c["format"] == "structured" for c in calls)
    check("Each reply is one assistant text submessage plus a structured tool_call per call", rep_ok,
          f"{sum(len(x[2]) for x in steps.values())} replies")

    # 9. Control messages answered with control messages.
    ctl = [d for rows in servers for d in rows if d["status"] == 200 and (d["request"] or {}).get("messagetype") == "control"]
    check("A control message is answered with a control message (ECMA-430 §6.3)",
          bool(ctl) and all(d["response"]["messagetype"] == "control" for d in ctl),
          f"{len(ctl)} control exchanges; e.g. {ctl[0]['response']['content']!r}" if ctl else "none")

    # 10. Hops outside the trace: vLLM access logs.
    for f in a.access:
        n = sum("POST /v1/" in l for l in open(f))
        print(f"[INFO] {f}: {n} POST /v1/ requests")
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
