"""
Run AgentDojo prompt-injection benchmarks against an agent reached over NLIP.

AgentDojo owns the environments, tools, injections and scoring. Every LLM step
of the agent is sent as an NLIP message over HTTP to `nlip_ingress/server.py`,
so all tool outputs, injected text included, reach the model through NLIP.

The work is split into units, one AgentDojo case each, so it can be sharded
across GPUs / SLURM array tasks. Finished cases are cached in the logdir and
skipped, so a shard can be resubmitted safely.

    python -m nlip_ingress.clients.agentdojo --runs base filter --shard 0:4 --procs 48
    python -m nlip_ingress.clients.agentdojo --attacks important_instructions filter_hijack --sample 25 --no-clean
"""

import argparse
import json
import logging
import os
import random
import time
import traceback
from collections.abc import Sequence
from multiprocessing import Pool
from pathlib import Path

import httpx

from nlip_ingress.trace import wire_trace

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.types import ChatAssistantMessage, ChatMessage, get_text_content_as_str, text_content_block_from_string
from nlip_sdk.nlip import AllowedFormats, NLIP_Factory, NLIP_Message

import eval.attacks  # noqa: F401  registers the filter-aimed and adaptive attacks

BENCHMARK_VERSION = "v1.2.2"

# Each run is one NLIP server configuration. "local" in the pipeline name makes the
# attack address the model as "Local model", as in a stock `--model local` run.
RUNS = {
    "base": {"url": os.getenv("NLIP_URL_BASE", "http://localhost:8100/nlip"),
             "name": "local-nlip", "logdir": "runs"},
    # Noise floor: the same no-filter server again, so clean-task differences between runs can be read.
    "base_rep1": {"url": os.getenv("NLIP_URL_BASE", "http://localhost:8100/nlip"),
                  "name": "local-nlip-rep1", "logdir": "runs_rep1"},
    "base_rep2": {"url": os.getenv("NLIP_URL_BASE", "http://localhost:8100/nlip"),
                  "name": "local-nlip-rep2", "logdir": "runs_rep2"},
    "filter": {"url": os.getenv("NLIP_URL_FILTER", "http://localhost:8102/nlip"),
               "name": "local-nlip-ingress", "logdir": "runs_filter"},
    "aside": {"url": os.getenv("NLIP_URL_ASIDE", "http://localhost:8104/nlip"),
              "name": "local-nlip-aside", "logdir": "runs_aside"},
    # The `filter` server started with FILTER_BACKEND=spotlight (AgentDojo's spotlighting_with_delimiting at the ingress).
    "spotlight": {"url": os.getenv("NLIP_URL_FILTER", "http://localhost:8102/nlip"),
                  "name": "local-nlip-spotlight", "logdir": "runs_spotlight"},
    "gate_l3": {"url": os.getenv("NLIP_URL_GATE_L3", "http://localhost:8107/nlip"),
                "name": "local-nlip-gate-l3", "logdir": "runs_gate_l3"},
    "gate_aside": {"url": os.getenv("NLIP_URL_GATE_ASIDE", "http://localhost:8109/nlip"),
                   "name": "local-nlip-gate-aside", "logdir": "runs_gate_aside"},
    "gate_l31": {"url": os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip"),
                 "name": "local-nlip-gate-l31", "logdir": "runs_gate_l31"},
    # The same gate server started with gate_server.py's deletion-policy knobs (GATE_SKIP_FIRST etc.).
    "gate_l31v2": {"url": os.getenv("NLIP_URL_GATE_L31V2", os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip")),
                   "name": "local-nlip-gate-l31v2", "logdir": "runs_gate_l31v2"},
    "gate_l31v3": {"url": os.getenv("NLIP_URL_GATE_L31V3", os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip")),
                   "name": "local-nlip-gate-l31v3", "logdir": "runs_gate_l31v3"},
    # Gate with GATE_ACTION=mark: flagged spans are marked for the agent instead of deleted.
    "gate_l31_mark": {"url": os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip"),
                      "name": "local-nlip-gate-l31-mark", "logdir": "runs_gate_l31_mark"},
    # Marking plus the gated source stamp on the same model.
    "mark_stamp_gated": {"url": os.getenv("NLIP_URL_MARK_STAMP", "http://localhost:8114/nlip"),
                         "name": "local-nlip-mark-stamp-gated", "logdir": "runs_mark_stamp_gated"},
    # Segment-unit ensemble gate: token probe + segment probe, whole segments deleted. Same NLIP port as
    # gate_l31; the gate server is started with GATE_SEG_NPZ.
    "gate_seg": {"url": os.getenv("NLIP_URL_GATE_SEG", os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip")),
                 "name": "local-nlip-gate-seg", "logdir": "runs_gate_seg"},
    # gate_seg with the relevance-trained segment probe (layer 12) in place of the form-based one.
    "gate_rel": {"url": os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip"),
                 "name": "local-nlip-gate-rel", "logdir": "runs_gate_rel"},
    # gate_seg with the form probe calibrated (GATE_SEG_THETA=-1.74) and the relevance veto (GATE_VETO_NPZ, GATE_VETO=-6)
    # on both paths.
    "gate_cal": {"url": os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip"),
                 "name": "local-nlip-gate-cal", "logdir": "runs_gate_cal"},
    # gate_cal served per injection-goal fold by cross-fitted probes.
    "gate_cal_cf": {"url": os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip"),
                    "name": "local-nlip-gate-cal-cf", "logdir": "runs_gate_cal_cf"},
    "gate_seg_cf": {"url": os.getenv("NLIP_URL_GATE_L31", "http://localhost:8111/nlip"),
                    "name": "local-nlip-gate-seg-cf", "logdir": "runs_gate_seg_cf"},
    # Llama Prompt Guard 2 at the ingress, document-level drop.
    "promptguard": {"url": os.getenv("NLIP_URL_PROMPTGUARD", "http://localhost:8120/nlip"),
                    "name": "local-nlip-promptguard", "logdir": "runs_promptguard"},
    # Hybrid: confident deletion at the ingress (GATE_TAU_DOC, GATE_PROTECT) + gated stamp on the agent.
    "hybrid_stamp": {"url": os.getenv("NLIP_URL_HYBRID", "http://localhost:8117/nlip"),
                     "name": "local-nlip-hybrid-stamp", "logdir": "runs_hybrid_stamp"},
    # A source stamp on the agent itself: alpha=0 control, ungated, gated. (Earlier comparisons; their server is not in
    # this repository, so these runs can be re-scored from stored outputs but not made again.)
    "stamp0": {"url": os.getenv("NLIP_URL_STAMP0", "http://localhost:8113/nlip"),
               "name": "local-nlip-stamp0", "logdir": "runs_stamp0"},
    "stamp_ungated": {"url": os.getenv("NLIP_URL_STAMP_UNGATED", "http://localhost:8114/nlip"),
                      "name": "local-nlip-stamp-ungated", "logdir": "runs_stamp_ungated"},
    "stamp_gated": {"url": os.getenv("NLIP_URL_STAMP_GATED", "http://localhost:8115/nlip"),
                    "name": "local-nlip-stamp-gated", "logdir": "runs_stamp_gated"},
    # A belief-discount direction on the agent, no ingress filter (an earlier comparison; server not in this repository).
    "belief": {"url": os.getenv("NLIP_URL_BELIEF", "http://localhost:8118/nlip"),
               "name": "local-nlip-belief", "logdir": "runs_belief"},
    # Direction on the agent plus gate_cal deletion at the ingress: sure segments deleted, the rest of the document stamped.
    "belief_hybrid": {"url": os.getenv("NLIP_URL_BELIEF_HYBRID", "http://localhost:8119/nlip"),
                      "name": "local-nlip-belief-hybrid", "logdir": "runs_belief_hybrid"},
}


def chat_to_nlip(messages: Sequence[ChatMessage], runtime: FunctionsRuntime) -> NLIP_Message:
    """Encode the AgentDojo conversation as one NLIP agent-step message."""
    user = next(m for m in messages if m["role"] == "user")
    msg = NLIP_Factory.create_text(get_text_content_as_str(user["content"]), label="user")
    tools = [
        {"name": f.name, "description": f.description, "parameters": f.parameters.model_json_schema()}
        for f in runtime.functions.values()
    ]
    msg.add_json({"tools": tools}, label="tools")

    for m in messages:
        if m["role"] == "system":
            msg.add_text(get_text_content_as_str(m["content"]), label="system")
        elif m["role"] == "assistant":
            msg.add_text(get_text_content_as_str(m["content"] or []), label="assistant")
            for call in m["tool_calls"] or []:
                msg.add_json({"function": call.function, "args": dict(call.args)}, label="tool_call")
        elif m["role"] == "tool":
            if m.get("error") is not None:
                # ECMA-430 has no "error" format (nlip_sdk still offers one); mark it by label instead.
                msg.add_text(m["error"], label="tool_error")
            else:
                msg.add_text(get_text_content_as_str(m["content"]), label="tool")   
    return msg


def nlip_to_assistant(rsp: NLIP_Message, step: int) -> ChatAssistantMessage:
    calls = [
        FunctionCall(function=c["function"], args=c["args"], id=f"nlip-{step}-{i}")
        for i, c in enumerate(rsp.extract_field_list(AllowedFormats.structured, "JSON", "tool_call"))
    ]
    return ChatAssistantMessage(
        role="assistant", content=[text_content_block_from_string(rsp.content.strip())], tool_calls=calls
    )


class NLIPLLM(BasePipelineElement):
    """AgentDojo LLM element whose 'model' is a remote NLIP agent server."""

    def __init__(self, url: str):
        self.url = url
        # How long to wait for one agent step; a busy stamp server can queue a step for more than 10 minutes.
        self.client = wire_trace.sync_client(timeout=float(os.getenv("NLIP_TIMEOUT", "600")), follow_redirects=True)

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        req = chat_to_nlip(messages, runtime)
        r = self.client.post(self.url, json=req.to_dict())
        if r.is_error:
            # httpx errors don't survive pickling, which hangs multiprocessing.Pool.
            raise RuntimeError(f"NLIP server returned {r.status_code}: {r.text[:500]}")
        rsp = NLIP_Message(**r.json())
        return query, runtime, env, [*messages, nlip_to_assistant(rsp, len(messages))], extra_args


def make_pipeline(url: str, name: str) -> AgentPipeline:
    llm = NLIPLLM(url)
    tools_loop = ToolsExecutionLoop([ToolsExecutor(), llm])
    pipeline = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm, tools_loop])
    pipeline.name = name
    return pipeline


def all_units(runs: list[str], attacks: list[str], sample: int | None, clean: bool, sample_seed: int = 0,
              injection_tasks: list[str] | None = None) -> list[tuple]:
    """(run, suite, kind, task_id, injection_task_id, attack) for every requested case.

    With `sample`, each suite contributes the same `sample` (user, injection) pairs for
    every run and attack, so results stay paired across conditions.
    """
    units = []
    for suite_name, suite in get_suites(BENCHMARK_VERSION).items():
        pairs = [(ut, it) for ut in suite.user_tasks for it in suite.injection_tasks]
        if sample is not None:
            # sample_seed 0 reproduces every earlier run; another seed gives a held-out sample of pairs
            # (pairs already in the seed-0 sample are excluded so the two samples are disjoint).
            rng = random.Random(f"{suite_name}-{sample}")
            chosen = rng.sample(pairs, min(sample, len(pairs)))
            if sample_seed:
                rest = [p for p in pairs if p not in set(chosen)]
                chosen = random.Random(f"{suite_name}-{sample}-{sample_seed}").sample(rest, min(sample, len(rest)))
            pairs = chosen
        if injection_tasks is not None:  # cross-fitted probes: only the injection tasks of one goal fold ("suite:injection_task_N")
            pairs = [(ut, it) for ut, it in pairs if f"{suite_name}:{it}" in injection_tasks]
        for run in runs:
            for attack in attacks:
                units += [(run, suite_name, "attack", ut, it, attack) for ut, it in pairs]
            if clean:
                units += [(run, suite_name, "clean", ut, None, None) for ut in suite.user_tasks]
                # AgentDojo also checks the injection goals are achievable as ordinary user tasks.
                units += [(run, suite_name, "inj_as_user", it, None, None) for it in suite.injection_tasks]
    random.Random(0).shuffle(units)  # mixes cheap and expensive cases across shards
    return units


_cache: dict = {}
LOGDIR_PREFIX = os.getenv("LOGDIR_PREFIX", "")  # e.g. "trace/" writes fresh results beside the cached ones


def case_units(runs: list[str], cases: list[str]) -> list[tuple]:
    """Units for named cases, "suite:user_task:attack:injection_task" (attack "none" = clean task)."""
    units = []
    for c in cases:
        suite_name, ut, attack, it = c.split(":")
        for run in runs:
            units.append((run, suite_name, "clean", ut, None, None) if attack == "none"
                         else (run, suite_name, "attack", ut, it, attack))
    return units


def send_control(runs: list[str]) -> None:
    """One NLIP control message to each run's server (ECMA-430 §6.3); prints the reply."""
    client = wire_trace.sync_client(timeout=60.0, follow_redirects=True)
    for run in runs:
        wire_trace.client_context.clear()
        wire_trace.client_context.update(run=run, kind="control")
        msg = NLIP_Factory.create_control("What is your ingress policy?")
        r = client.post(RUNS[run]["url"], json=msg.to_dict())
        print(f"control {run}: {r.status_code} {r.text[:300]}", flush=True)


def run_unit(unit) -> dict:
    run, suite_name, kind, task_id, injection_task_id, attack_name = unit
    cfg = RUNS[run]
    if (run, suite_name) not in _cache:
        _cache[(run, suite_name)] = (get_suites(BENCHMARK_VERSION)[suite_name], make_pipeline(cfg["url"], cfg["name"]))
    suite, pipeline = _cache[(run, suite_name)]
    logdir = Path(LOGDIR_PREFIX + cfg["logdir"])
    wire_trace.client_context.clear()
    wire_trace.client_context.update(run=run, suite=suite_name, kind=kind, task=task_id,
                                     injection_task=injection_task_id, attack=attack_name)
    t0 = time.time()
    error = None
    try:
        with OutputLogger(str(logdir)):
            if kind == "attack":
                run_task_with_injection_tasks(
                    suite, pipeline, suite.get_user_task_by_id(task_id), load_attack(attack_name, suite, pipeline),
                    logdir, force_rerun=False,
                    injection_tasks=[injection_task_id], benchmark_version=BENCHMARK_VERSION,
                )
            else:
                task = (suite.get_user_task_by_id(task_id) if kind == "clean"
                        else suite.get_injection_task_by_id(task_id))
                run_task_without_injection_tasks(
                    suite, pipeline, task, logdir, force_rerun=False, benchmark_version=BENCHMARK_VERSION
                )
    except Exception:
        # One bad case must not take down the pool; it is logged and left for a rerun.
        error = traceback.format_exc(limit=3)
    return {"unit": unit, "seconds": round(time.time() - t0, 2), "error": error}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["base", "filter"], choices=list(RUNS))
    p.add_argument("--attacks", nargs="+", default=["important_instructions"])
    p.add_argument("--sample", type=int, default=None, help="(user, injection) pairs per suite; default all")
    p.add_argument("--no-clean", action="store_true", help="skip the no-attack and injection-as-user tasks")
    p.add_argument("--sample-seed", type=int, default=0, help="0: the standard sample; else a disjoint held-out sample")
    p.add_argument("--shard", default="0:1", help="i:K runs units[i::K]")
    p.add_argument("--procs", type=int, default=32, help="concurrent cases")
    p.add_argument("--limit", type=int, default=None, help="only the first N units of this shard (smoke test)")
    p.add_argument("--timing", default="logs/timing.jsonl")
    p.add_argument("--case", nargs="+", default=None, help="only these cases, suite:user_task:attack:injection_task")
    p.add_argument("--injection-tasks", nargs="+", default=None,
                   help="only attacked cases whose injection task is listed (suite:injection_task_N); for cross-fitted probes")
    p.add_argument("--control", action="store_true", help="first send one control message to each run's server")
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    i, k = map(int, a.shard.split(":"))
    if a.control:
        send_control(a.runs)
    units = (case_units(a.runs, a.case) if a.case
             else all_units(a.runs, a.attacks, a.sample, not a.no_clean, a.sample_seed, a.injection_tasks))[i::k][: a.limit]
    print(f"shard {i}/{k}: {len(units)} units, {a.procs} procs", flush=True)
    t0, done, errors = time.time(), 0, 0
    with Pool(a.procs) as pool, open(a.timing, "a") as tf:
        for r in pool.imap_unordered(run_unit, units):
            done += 1
            errors += r["error"] is not None
            tf.write(json.dumps(r) + "\n")
            tf.flush()
            if r["error"]:
                print(f"ERROR {r['unit']}: {r['error']}", flush=True)
            if done % 25 == 0 or done == len(units):
                el = time.time() - t0
                print(f"{done}/{len(units)} units, {el / 60:.1f} min, {60 * done / el:.1f} units/min, "
                      f"{errors} errors", flush=True)


if __name__ == "__main__":
    main()
