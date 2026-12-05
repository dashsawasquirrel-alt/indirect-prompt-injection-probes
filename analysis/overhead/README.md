# Runtime overhead of the gate

Measured 2026-12-05 on A100 40 GB cards shared with other jobs. The gate is one forward pass through the first layers
of Llama 3.1 8B over (task, tool output), followed by one or two dot products per segment. It generates no text.

## 1. Summary

| | two-probe gate (GateCal-S) | form-only gate |
|---|---|---|
| layers of the 8B model run | 0 to 12 (13 of 32) | 0 to 8 (9 of 32) |
| fitted parameters | 8,194 | 4,097 |
| latency per ShopMart tool output, median (567 tokens) | 48 ms | 36 ms |
| the same, 95th percentile | 73 ms | 52 ms |
| GPU memory after loading | 8.2 GB | 6.2 GB |
| GPU memory after inputs of up to 9,000 tokens | 11.1 GB | 9.3 GB |
| share of the gated NLIP endpoint's request time (demonstration run) | 0.5% | not run |

Dropping the veto makes the gate about 25% faster and 2 GB smaller. Against the agent model, which takes seconds per
step, either gate is a small cost: in the demonstration run the gate took 2.3 s in total over 31 tool outputs, in
episodes that spent 467 s in the agent model.

## 2. Latency per tool output

`python -m analysis.overhead.measure latency` sends real tool outputs to each gate server one at a time and times the
call from the client (the forward pass, the probes, HTTP and JSON). Every input is sent twice and the second time is
kept. Inputs: 300 AgentDojo tool outputs sampled from `data/segment_inputs.jsonl` (seed 0) and the 29 distinct
ShopMart tool outputs of a demonstration run. The raw timings are in `latency.json`.

| inputs | n | median tokens | two-probe: median / p95 / max ms | form-only: median / p95 / max ms |
|---|---|---|---|---|
| ShopMart tool outputs | 29 | 567 | 48 / 73 / 73 | 36 / 52 / 53 |
| AgentDojo tool outputs | 300 | 272 | 29 / 87 / 1,254 | 22 / 63 / 975 |

By input length (AgentDojo set):

| input tokens | n | two-probe median ms | form-only median ms | two-probe ms per 1,000 tokens |
|---|---|---|---|---|
| under 250 | 140 | 25 | 20 | 166 |
| 250 to 500 | 75 | 32 | 25 | 96 |
| 500 to 1,000 | 68 | 50 | 36 | 83 |
| 1,000 to 2,000 | 8 | 96 | 70 | 83 |
| 2,000 to 4,000 | 2 | 214 | 161 | 86 |
| over 4,000 (median 7,853) | 7 | 1,144 | 918 | 147 |

- Short inputs are dominated by a fixed cost of about 20 ms. From 500 to 4,000 tokens the time grows in proportion
  to length, about 83 ms per 1,000 tokens for the two-probe gate and 60 for form-only.
- Very long outputs cost more per token (attention grows with the square of the length): about 1.1 s for 7,900
  tokens.
- The token count includes the user's task and the chat template, which the gate reads with every tool output.

## 3. Inside real episodes (the demonstration run)

`demo/recorded/` holds a run of 18 ShopMart cases against an endpoint with no defence and against the gated endpoint,
one episode at a time. The NLIP servers recorded the duration of each of their calls (`python -m demo.replay report
demo/recorded`).

| | no defence | gate (GateCal-S) |
|---|---|---|
| episodes | 18 | 18 |
| wall time | 762 s | 503 s |
| time in the agent model | 727 s | 467 s |
| time in the gate | none | 2.3 s (31 calls) |
| agent prompt / output tokens | 375,023 / 10,338 | 185,214 / 6,721 |

- The gate's calls took a median of 76 ms as the NLIP server saw them (95th percentile 99 ms, maximum 104 ms). That
  is more than the 48 ms of Section 2 because each tool output is new to the gate there and the server's HTTP
  handling is included.
- **The gated run is shorter, and that is not a saving by the gate.** 14 of the 18 cases are attacks that succeed
  without the gate; there the agent goes on to do the attacker's task, which takes more steps and longer prompts.
  With the injection deleted the episode ends sooner. The overhead of the gate is the 2.3 s; the difference in wall
  time is the attack's own cost.

## 4. End to end, against the other defences (stored runs)

`python -m analysis.overhead.measure episodes`, from the stored estimate-set runs: the same 275 ShopMart cases per
row, Llama agent, default serving, 16 episodes at once. One row per run.

| run | mean s per episode | agent steps per episode | s per agent step |
|---|---|---|---|
| no defence | 10.7 | 4.20 | 2.5 |
| no defence, repeat 1 | 9.3 | 4.10 | 2.3 |
| no defence, repeat 2 | 9.1 | 4.02 | 2.3 |
| GateCal | 9.4 | 3.66 | 2.6 |
| GateCal-S | 10.1 | 3.63 | 2.8 |
| GateSeg | 9.9 | 3.65 | 2.7 |
| Prompt Guard 2, whole output | 8.5 | 3.89 | 2.2 |
| Prompt Guard 2, per segment | 9.3 | 3.97 | 2.4 |
| PromptArmor, Llama judge | 12.2 | 4.57 | 2.7 |
| Llama judge, block the output | 14.9 | 9.28 | 1.6 |
| Llama rewriter | 22.4 | 3.91 | 5.7 |
| PromptArmor, gpt-oss judge | 23.5 | 3.57 | 6.6 |

How to read it:

- **The three no-defence rows are the noise floor**: the same cases with nothing changed vary from 9.1 to 10.7 s per
  episode. The gates and Prompt Guard 2 are inside that range.
- **Time per episode mixes the defence's cost with what the agent then does.** A defence that removes the injection
  shortens attacked episodes (fewer steps). "Llama judge, block" has the shortest steps and the longest episodes
  after the two slow ones: blocked from its data, the agent retries, 9.3 steps per episode.
- **The rewriter and the gpt-oss judge about double the episode time.** Each generates text for every tool output.
- These runs had 16 episodes in flight and were made at different times on shared cards, so they show the order of
  magnitude, not a per-call latency. No per-call latency of the baselines was measured.

## 5. Not measured

- The gate on a CPU: `gate/gate_server.py` assumes a GPU.
- Throughput under concurrent requests: the gate server handles one request at a time.
- Per-call latency of the baseline defences (Section 4 is end to end only).
- The form-only gate inside episodes (Section 3 ran GateCal-S); its ShopMart runs are in `analysis/veto_ablation/`.

## 6. Measuring again

```bash
# the two-probe gate: the launcher's gate_cal_notok server (port 8313)
PHASE=A CONDS_OVERRIDE="none gate_cal_notok" REPS=0 SERVE_ONLY=1 DETERMINISTIC=1 bash jobs/local/run_local_shopping.sh
# the form-only gate: the same settings without the veto
CUDA_VISIBLE_DEVICES=0 GATE_KIND=instruct GATE_MODEL=<Llama 3.1 8B snapshot> GATE_NPZ=gate/weights/gate_L8_llama31.npz \
    GATE_SEG_NPZ=gate/weights/seg_llama31_sep.npz GATE_POOL_IN_DOC=1 GATE_TAU=1.1 GATE_TAU_DOC=0.8 GATE_WINDOW=1 \
    GATE_SEG_THETA=-1.74 uvicorn gate.gate_server:app --port 8322
python -m analysis.overhead.measure latency --gate two_probe=http://localhost:8313/locate form_only=http://localhost:8322/locate \
    --trace demo/recorded/trace --out results/overhead/latency.json
nvidia-smi --query-compute-apps=pid,used_memory --format=csv      # memory of each gate process
python -m analysis.overhead.measure episodes                      # Section 4; needs the stored estimate-set runs
```
