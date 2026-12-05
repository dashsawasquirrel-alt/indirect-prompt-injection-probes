# NLIP ingress filter against prompt injection

An AI agent reads text it did not write: tool outputs, web pages, product reviews. An attacker can hide instructions
in that text. This repository holds a filter that sits where such text enters the agent (the *ingress*), the
experiments that test it, and a shopping-agent environment built to test it on a new domain.

- **The gate** (`gate/`) is the filter: small probes on a language model's activations find the parts of a tool
  output that are injected instructions, and those parts are deleted.
- **The NLIP server** (`nlip_ingress/`) runs the agent behind the NLIP protocol (ECMA-430/431/434) and applies the
  gate, or a baseline defence, to every tool output.
- **ShopMart** (`shopmart/`) is a simulated online store where an injected review can make a shopping agent buy
  something the user did not ask for.

## The demonstration: start here

**[`DEMO.md`](DEMO.md) is the one document for the demonstration: how to run it and the results to expect.** It replays
14 prompt-injection attacks and 4 clean tasks against an NLIP endpoint, once with no defence and once with the gate at
the ingress, and reports what was blocked, what got through and what it cost.

```bash
python -m demo.replay report demo/recorded     # the recorded run: needs only Python, takes seconds
python -m demo.replay verify demo/recorded     # recomputes every figure from the raw NLIP traffic and episode records
```

Expected: all 14 attacks succeed without the gate, 1 of 14 with it; the gate takes 2.3 s of a 503 s run. The live
run (one GPU, about 25 minutes) is in `DEMO.md`, Section 3.

## Where to find the rest

| you want to | go to |
|---|---|
| Reproduce a number of the paper | [`results/README.md`](results/README.md): every number, the data it is counted from and the command |
| Know what the gate costs at run time | [`analysis/overhead/README.md`](analysis/overhead/README.md) |
| Read the results | [`docs/RESULTS.md`](docs/RESULTS.md) |
| Understand the gate and how its probes were trained | [`docs/gate/PROBE_TRAINING.md`](docs/gate/PROBE_TRAINING.md) |
| Understand the ShopMart environment | [`docs/shopping/SHOPMART.md`](docs/shopping/SHOPMART.md) |

## Quick start

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt    # exact versions; see the file's header
. .venv/bin/activate                                                     # run everything from the repository root

python -m unittest tests.test_shopmart        # checks the ShopMart suite; no model or GPU, about 30 s
python -m tests.test_baselines                # checks the baseline defences; no model or GPU

DRY_RUN=1 PHASE=smoke bash jobs/local/run_local_shopping.sh    # prints the servers a smoke run would start
PHASE=smoke bash jobs/local/run_local_shopping.sh              # a small ShopMart run; needs GPUs and local models (below)
python -m shopmart.score.episodes --runs none gate_cal         # scores runs under results/shopping/ (after a run)
```

Running episodes needs a GPU, vLLM 0.19 and local copies of the models; `jobs/README.md` says what each launcher
needs. The launchers default to a machine with four 40 GB cards (agent on GPU 0, gates and other servers on 1 and 3);
on fewer cards set `GPU_VLLM`, `GPU_GATE1`, `GPU_GATE2`, `GPU_AUX` and `GPU_GPTOSS` (`DEMO.md` gives a one-card
line). The paths in the launchers are those of the machines the runs were made on.

## Layout

| Directory | What it holds | Relation to NLIP |
|---|---|---|
| `nlip_ingress/` | `server.py` (the agent server with the ingress filter), `baselines.py` (PromptArmor and Prompt Guard 2 as filters), `clients/` (AgentDojo and BIPIA clients), `trace/` (wire tracing). See `nlip_ingress/README.md`. | The only code that builds, parses or serves NLIP messages. It imports `nlip_sdk` and `nlip_server` unmodified at pinned commits. No file is copied from the NLIP repositories. |
| `gate/` | `gate_server.py`, `segment.py`, `weights/` (the probes), `probes/` (the probe pipeline: `inputs/` builds the training records, `fit/` dumps activations and fits, `score/` runs the gate or a baseline over documents), `alternatives/pg2_server.py` (the Prompt Guard 2 server) | Independent. Takes `(task, text)` and returns the character spans to delete. |
| `shopmart/` | The ShopMart environment: store, tasks, attacks, build scripts, client, scorers. See `shopmart/README.md`. | Independent, except `run/client.py`, which sends each agent step as an NLIP message. |
| `demo/` | The end-to-end demonstration: `replay.py` (live run, report, verify), `cases.json`, `recorded/` (a complete recorded run). Documented in `DEMO.md` at the repository root. | Sends every agent step as an NLIP message to two NLIP endpoints and records the traffic. |
| `eval/` | `attacks.py` (attack templates aimed at a filter, used on AgentDojo and ShopMart), `score_protocol.py` (scorer of the AgentDojo and BIPIA runs) | Independent. |
| `analysis/` | The studies behind the paper's numbers that are not part of the main tree: the veto ablation, the adaptive attack, the runtime overhead, the probe diagnostics. See `analysis/README.md`. | — |
| `tests/` | `test_shopmart.py`, `test_baselines.py` | — |
| `jobs/` | The launchers meant to be rerun: `local/` (GPUs of one machine) and `slurm/` (a Slurm cluster). See `jobs/README.md`. | — |
| `docs/` | See the next section. | — |
| `data/` | The probe-training inputs (`data/README.md`). The activation dumps made from them are not in the repository. | — |
| `results/` | `README.md`: how to reproduce each number of the paper. The run outputs themselves are not in the repository, except the few a number cannot be made again without (the ASIDE rewriter run, the adaptive study's ledgers). | — |

## Documents

| Document | What it is | Status |
|---|---|---|
| `docs/RESULTS.md` | the main results in one place, with the commands that recompute them from the stored runs | current; start here |
| `docs/shopping/SHOPMART.md` | description of the ShopMart environment: store, tasks, attacks, measures | current |
| `docs/gate/PROBE_TRAINING.md` | how the gate's probes are trained | current |

The freeze records in `shopmart/suites/v2/placements/` name files by the paths they had when the records were
written; the hashes still match (`tests/test_shopmart.py` checks them).

## Licence

The code and documents are under the MIT licence (`LICENSE`). The product data, the sampled requests, some attack texts
and the models come from other sources and keep their own terms: see `THIRD_PARTY_NOTICES.md`.
