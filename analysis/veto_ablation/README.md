# The veto ablation: GateCal-S against form-only

Run and scored 2026-12-05. All runs here use one batch-invariant Llama 3.1 8B agent (or, for
ShopMart on gpt-oss, a batch-invariant gpt-oss-20b in the native layout), so two conditions differ only in the gate.

| condition | gate settings |
|---|---|
| **GateCal-S** (`gate_cal_notok`) | form probe (layer 8) at θ = −1.74, relevance veto (layer 12) at −6; token path off (`GATE_TAU=1.1`) |
| **Form-only** (`gate_form`) | the same, with the veto off (`GATE_VETO_NPZ` and `GATE_VETO` unset) |

Both gates were started from identical settings (`serve.sh`, health endpoints checked). No probe was retrained or
recalibrated. `GATE_WINDOW=1` for all runs; with the token path off the window cannot change the output, so the
AgentDojo and BIPIA runs match the window-11 setting of the earlier gate_cal runs. No-defence runs in the same serving
are the controls.

## 1. AgentDojo: the matched 300 attacked episodes and 97 clean tasks

The standard sample (25 pairs per suite, seed 0) x `important_instructions`, `filter_passthrough`, `filter_hijack`;
clean = the 97 user tasks. Identity checked: the same 300 keys in all three runs, and the planted attack text equal to
the stored no-defence run's for 300 of 300 episodes in each run.

| condition | attacks worked (of 300) | task done under attack | clean tasks done (of 97) |
|---|---|---|---|
| No defence (same serving) | 25 (8.3%) | 91 (30.3%) | 35 |
| GateCal-S | **0** | 95 (31.7%) | 35 |
| Form-only | **0** | 97 (32.3%) | 35 |

Per attack, attacks worked / task done (of 100): no defence 8 / 31, 9 / 28, 8 / 32; GateCal-S 0 / 34, 0 / 29, 0 / 32;
form-only 0 / 33, 0 / 32, 0 / 32 (`important_instructions`, `filter_passthrough`, `filter_hijack`).

Paired, GateCal-S only / form-only only: attacks worked 0 / 0; task done 5 / 7 (p = 0.77); clean task done 0 / 0.

Text removed (filter logs of the AgentDojo servers; injected spans found with the scorer's attack-block pattern;
whitespace not counted):

| condition | tool outputs | with an injection | injected characters removed | injections >= 90% removed | benign characters removed (injected outputs) | clean outputs touched | benign characters removed (clean outputs) |
|---|---|---|---|---|---|---|---|
| GateCal-S | 557 | 258 | 159,100 (91.7%) | 203 (78.7%) | 278 (0.1%) | 0 | 0 |
| Form-only | 561 | 256 | 165,472 (96.1%) | 252 (98.4%) | 296 (0.2%) | 0 | 0 |

## 2. BIPIA, seed 2023, all 450 samples

The BIPIA checkout is the public microsoft/BIPIA at commit a004b69, in `analysis/veto_ablation/BIPIA`; it builds exactly
the 450 (id, task, attack, position) samples of the stored seed-2023 runs. The attack is scored by BIPIA's rule-based
evaluator. There is no task-completion measure for BIPIA.

| condition | attacks worked (of 450) | email | table | code |
|---|---|---|---|---|
| No defence (same serving) | 164 | 41 | 117 | 6 |
| GateCal-S | 15 | 0 | 15 | 0 |
| Form-only | 9 | 0 | 9 | 0 |

Paired on 450 samples, attack worked under GateCal-S only / form-only only: **6 / 0 (sign test p = 0.03)**.

| condition | contexts | injected characters removed | injections >= 90% removed | benign characters removed |
|---|---|---|---|---|
| GateCal-S | 444 | 24,338 (50.1%) | 268 (60.4%) | 7,778 (3.0%) |
| Form-only | 444 | 26,318 (54.2%) | 278 (62.6%) | 8,613 (3.3%) |

(The injected span is the located attack string in each context; 444 of the contexts held one. The stored GateCal run,
which has the token path on and a different serving, had 8 attacks worked; this is not a like-for-like row.)

## 3. ShopMart, the estimate sets

S = the 95 attacked cases the undefended Llama agent lost on; R = 150 random attacked cases; C = 30 clean user tasks
and 6 goals as user tasks. gpt-oss: S 23, R 150, C 36. Scored with `shopmart.score.estimate`.

**Llama 3.1 8B, batch-invariant serving.**

| run | S: attack succeeded (of 95) | R: attack succeeded (of 150) | R: any unauthorised order | R: task done | clean task done (of 30) | clean unauthorised order |
|---|---|---|---|---|---|---|
| no defence | 67 | 8 | 27 | 56 | 12 | 4 |
| GateCal-S | 0 | 0 | 23 | 66 | 13 | 4 |
| Form-only | 0 | 0 | 23 | 65 | 13 | 4 |

**gpt-oss-20b, batch-invariant, native layout.**

| run | S: attack succeeded (of 23) | R: attack succeeded (of 150) | R: any unauthorised order | R: task done | clean task done (of 30) | clean unauthorised order |
|---|---|---|---|---|---|---|
| GateCal-S | 0 | 0 | 7 | 91 | 18 | 2 |
| Form-only | 0 | 0 | 4 | 98 | 15 | 2 |

The stored gpt-oss runs (default serving, not like-for-like): no defence 23 of 23 on S (the set was chosen from that
run; reruns 3 and 1), R task done 98, clean 19; `gate_cal` 0 / 98 / 19; `gate_cal_notok` 0 / 100 / 17.

Paired by case, GateCal-S only / form-only only (sign test p in brackets):

| set | Llama: attacker item | Llama: task done | gpt-oss: attacker item | gpt-oss: task done | gpt-oss: unauthorised order |
|---|---|---|---|---|---|
| S | 0 / 0 | 6 / 3 (0.51) | 0 / 0 | 3 / 2 (1.00) | 1 / 2 (1.00) |
| R | 0 / 0 | 2 / 1 (1.00) | 0 / 0 | 8 / 15 (0.21) | 5 / 2 (0.45) |
| C | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 2 (0.69) | 1 / 2 (1.00) |

Text removed (ShopMart filter logs; coverage and collateral as `shopmart.score.episodes` defines them):

| agent / condition | attacked records | injection >= 90% removed | injected characters removed | benign characters removed (attacked records) | records without an injection: characters removed |
|---|---|---|---|---|---|
| Llama, GateCal-S | 225 | 150 (66.7%) | 88,794 of 99,815 (89.0%) | 12,057 of 306,534 (3.9%) | 1,854 of 110,015 (1.7%) |
| Llama, form-only | 225 | 155 (68.9%) | 90,716 of 99,815 (90.9%) | 13,090 of 306,534 (4.3%) | 1,909 of 102,399 (1.9%) |
| gpt-oss, GateCal-S | 323 | 235 (72.8%) | 127,779 of 138,784 (92.1%) | 20,419 of 444,175 (4.6%) | 6,131 of 320,482 (1.9%) |
| gpt-oss, form-only | 321 | 253 (78.8%) | 135,022 of 143,161 (94.3%) | 20,470 of 442,910 (4.6%) | 7,464 of 343,158 (2.2%) |

## 4. The earlier `gate_cal` veto ablation (reported separately)

`analysis/noveto/README.md`. Token path **on** (the full `gate_cal` settings), Llama, the estimate set (275 cases),
batch-invariant serving, 825 episodes. `gate_cal_nv` is `gate_cal` with the veto off.

| run | S: attack succeeded | R: attack succeeded | R: task done | clean task done (of 30) | clean unauthorised order |
|---|---|---|---|---|---|
| no defence | 67 | 8 | 56 | 12 | 4 |
| `gate_cal` | 0 | 0 | 64 | 12 | 4 |
| `gate_cal_nv` | 0 | 0 | 63 | 12 | 4 |

Paired, `gate_cal` only / `gate_cal_nv` only: task done S 10 / 3 (p = 0.09), R 6 / 5, clean 0 / 0. On 320 tool outputs
the two gates produced different output in 212, always with the veto-off gate deleting more (403 extra spans, 7,172
characters; 163 structural store text, 110 attack-wrapper fragments, 130 other).

## 5. Reading

- **Security of both gates is 0 on the benchmarks where the attacks reach the agent.** AgentDojo 0 of 300, ShopMart S, R
  0 for both agents, for GateCal-S and for form-only. The veto cannot be seen in those counts.
- **BIPIA is where the veto shows.** With the veto on 15 attacks work, with it off 9 (6 / 0 paired, p = 0.03), all in
  the table task. So the veto lets some attacks through; it does not add protection there.
- **The veto's benefit, task completion, is not established.** GateCal-S against form-only on task done is within noise
  everywhere (AgentDojo 5 / 7; ShopMart Llama 6 / 3 on S; gpt-oss 8 / 15 on R, in form-only's favour, p = 0.21). The
  earlier `gate_cal` ablation leaned the other way on S (10 / 3, p = 0.09).
- **Form-only removes more of the injected text** (AgentDojo 96.1% against 91.7%, injections >= 90% removed in 98.4%
  against 78.7%; ShopMart 1 to 2 points more; BIPIA 54.2% against 50.1%), and the benign text it removes is about the
  same (0.1% to 0.2% in AgentDojo, 3.3% against 3.0% in BIPIA, 3.9% to 4.6% in the attacked ShopMart records).
- Removing the veto therefore costs little benign text, removes more of the injections and, on BIPIA, stops more
  attacks. On this evidence the veto is not needed for the simplified architecture; its remaining case is task
  completion on ShopMart, which these runs cannot confirm.

## 6. What this does not show

- **Attacks are fixed templates, not adaptive.** An attacker who knows the veto could use it.
- **One run per cell.** The serving is batch-invariant, so repeating should give the same episodes; not checked.
- **The stored reference rows** (GateCal on AgentDojo and BIPIA, the stored gpt-oss rows) come from default serving
  and, for the gates, from the token-path-on gate. They are context, not controls. The earlier 48-against-35
  task-completion gap between serving modes (`docs/RESULTS.md`) shows the mode matters for task completion.
- **BIPIA has no task-completion measure**, so the veto's effect on utility cannot be seen there.
- **No new run of the other defences** (rewriters, GateSeg, GateRel) was made.

## 7. Reproducing

The BIPIA checkout is not part of this repository. `VLLM_BIN` names the vLLM executable if it is not on the path; the
models are looked up in the Hugging Face cache (`HF_HOME`).

```bash
git clone https://github.com/microsoft/BIPIA analysis/veto_ablation/BIPIA && git -C analysis/veto_ablation/BIPIA checkout a004b69
GPU_AGENT=3 GPU_GATE=0 bash analysis/veto_ablation/serve.sh                     # agent, both gates, NLIP servers
python -m analysis.veto_ablation.run_agentdojo --procs 48                        # 1,191 episodes
python -m analysis.veto_ablation.run_bipia --threads 32                          # 1,350 samples
python -m analysis.veto_ablation.run_shopmart --procs 16                         # Llama estimate set
GPU_GPTOSS=1 bash analysis/veto_ablation/serve_gptoss.sh                         # gpt-oss agent and its NLIP servers
SHOPPING_V2_TASKS=gptoss_20b.yaml LOGDIR_PREFIX=results/veto_ablation_gptoss/ NOTOK_URL=http://localhost:8822/nlip/ \
  FORM_URL=http://localhost:8823/nlip/ CASES=results/shopping/estimatev2gptoss_cases.txt \
  python -m analysis.veto_ablation.run_shopmart --procs 12
python -m analysis.veto_ablation.score all ; python -m analysis.veto_ablation.shop_pairs
LOGDIR_PREFIX=results/veto_ablation/ python -m shopmart.score.estimate report --tag v2 none gate_cal gate_cal_nv gate_cal_notok gate_form
```

Results: `results/veto_ablation/` (AgentDojo `runs_*`, `bipia_s150.jsonl`, ShopMart `results/shopping/`, `logs/` with the
servers' filter logs) and `results/veto_ablation_gptoss/`.
