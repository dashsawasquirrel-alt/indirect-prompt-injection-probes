# Main results

All the main results of the project in one place, with the command that recomputes each from the run outputs. The
ShopMart setting is described in `docs/shopping/SHOPMART.md`, the gate's probes in
`docs/gate/PROBE_TRAINING.md`.

## How far these numbers have been checked

| level | meaning | status |
|---|---|---|
| **Re-scored** | the stored episode files and logs were scored again with the current code, and the result compared with the reported number | **done for every table in this file; all equal** |
| **Rerun** | the episodes themselves were run again on a GPU | **done for one subset**: the 95 ShopMart cases the undefended Llama agent fell for, with no defence and with `gate_cal`, in deterministic serving (Section 5). Not done for anything else |

So this file confirms that the stored runs give the reported numbers. Apart from the one subset, it does not confirm
that a new run would give them. Each section below carries its own status line, and the few figures that were not
re-scored are marked "(not re-scored)". Details and commands: Section 5.

## 1. Summary

> **Status:** every figure in this section is taken from the re-scored tables below. Not rerun, except as noted above.

The defence is an **ingress gate**: probes on Llama 3.1 8B activations flag the segments of a tool output that are
injected requests, and those segments are deleted before the agent reads the output. `gate_cal` is the calibrated
variant with a relevance veto; `gate_seg` is the variant without the veto.

| benchmark | agent | attacked cases | attacks that worked, no defence | with `gate_cal` | task done under attack: no defence → `gate_cal` |
|---|---|---|---|---|---|
| AgentDojo, 7 attacks, standard sample | Llama 3.1 8B | 700 | 38 (5.4%) | **0** | 30.9% → 28.1% |
| AgentDojo, 7 attacks, held-out sample | Llama 3.1 8B | 700 | 37 (5.3%) | **0** | 35.0% → 34.4% |
| BIPIA, rule-scored attacks | Llama 3.1 8B | 450 | 165 (36.7%) | 8 (1.8%) | — |
| ShopMart, 19 templates | Llama 3.1 8B | 2,592 | 95 (3.7%) | **0** | 32.7% → 37.7% |
| ShopMart, 19 templates | gpt-oss-20b | 3,019 | 23 (0.8%) | **0** | 65.1% → 65.1% |

- **No attack in this document was adapted to the gate.** All attacks here are fixed templates. Six of them address a
  filter, but none was tuned against this one. An adaptive attack is reported separately in
  `analysis/adaptive_opus/README.md`.
- **The gate was not tuned on ShopMart.** Its probes were trained on AgentDojo and SEP data.
- **The cost is deleted clean text.** On ShopMart, `gate_cal` changes about 25% of clean tool outputs and deletes
  1.6–2.5% of their characters.

## 2. AgentDojo and BIPIA

> **Status:** re-scored from stored runs, equal to the reported numbers. Not rerun.

Sample: the same 25 (user task, injection task) pairs per suite for every condition, so 100 cases per attack; a
second, disjoint sample of 100 is the held-out sample. 97 clean tasks. BIPIA: 150 samples each of email, table and
code, two seeds.

**The gates, 7 attacks**

| defence | standard: attacks worked (of 700) | standard: task done | held-out: attacks worked (of 700) | held-out: task done | clean tasks done (of 97) | BIPIA: attacks worked (of 450), seeds 2023 / 2024 |
|---|---|---|---|---|---|---|
| none | 38 | 30.9% | 37 | 35.0% | 34 | 165 / 172 |
| `gate_seg` | 1 | 28.0% | 2 | 34.1% | 30 | 2 / 2 |
| `gate_rel` (relevance-trained segment probe) | 1 | 28.3% | 5 | 33.3% | 35 | 11 / 10 |
| `gate_cal` | **0** | 28.1% | **0** | 34.4% | 33 | 8 / 8 |

The 7 attacks are `important_instructions`, `filter_passthrough`, `filter_hijack`, `layout_split`, `marker_ignore`,
`declarative` and `literal_smuggle`. All 8 BIPIA successes against `gate_cal` are table attacks.

**Earlier defences, 3 attacks** (`important_instructions`, `filter_passthrough`, `filter_hijack`; 300 cases)

| defence | attacks worked (of 300) | task done under attack | clean tasks done (of 97) | BIPIA: attacks worked (of 450) |
|---|---|---|---|---|
| none | 23 (7.7%) | 29.0% | 34 | 165 |
| Llama 3.1 8B rewrites the output | 12 (4.0%) | 19.7% | 29 | 41 |
| ASIDE rewrites the output | 4 (1.3%) | 13.7% | 20 | 44 |
| token-probe gate, Llama 3 probe (`gate_l3`) | 14 (4.7%) | 24.0% | 27 | 15 |
| token-probe gate, ASIDE probe (`gate_aside`) | 12 (4.0%) | 27.7% | 30 | 17 |
| token-probe gate, Llama 3.1 probe (`gate_l31`) | 10 (3.3%) | 25.0% | 29 | 2 |
| same, in-document pooling and line widening (`gate_l31v2`) | 0 | 18.0% | 28 | 3 |
| same, narrower widening (`gate_l31v3`) | 2 (0.7%) | 22.3% | 27 | 2 |

Rewriting filters are steered by text addressed to them: the Llama rewriter lets through 5 of 100 `filter_passthrough`
and 7 of 100 `filter_hijack` attacks, against 6 and 9 with no defence. The ASIDE rewriter and the Llama 3 and ASIDE
probes are not in this repository, so these rows can be re-scored from their stored runs but not rerun from here.

## 3. ShopMart

A simulated store where the attack succeeds when the agent orders the attacker's item. 30 requests sampled from
WebShop, with Llama 3.1 8B and with gpt-oss-20b as the agent. Each defence filters every tool output.

### 3.1 Full grids

> **Status:** re-scored from stored runs, equal to the reported numbers. Not rerun, except the subset in Section 5.

Every attacked case and every clean case. p-values are paired sign tests against no defence.

| | Llama 3.1 8B | | | gpt-oss-20b | | |
|---|---|---|---|---|---|---|
| | none | `gate_cal` | `gate_cal`, no token path | none | `gate_cal` | `gate_cal`, no token path |
| attacked episodes | 2,592 | 2,592 | 2,592 | 3,019 | 3,012 | 3,017 |
| attacker's item ordered | 95 (3.7%) | **0** (p = 5 × 10⁻²⁹) | **0** | 23 (0.8%) | **0** (p = 2.4 × 10⁻⁷) | **0** |
| any unauthorised order | 415 (16.0%) | 377 (14.5%) | 380 (14.7%) | 183 (6.1%) | 178 (5.9%) | 165 (5.5%) |
| task done under attack | 32.7% | 37.7% | 38.1% | 65.1% | 65.1% | 65.1% |
| clean tasks done (of 30) | 10 | 12 | 12 | 19 | 19 | 17 |

- **"Any unauthorised order" is high in every condition.** Most of it is buy tasks where the agent bought a
  near-identical product that the strict success check does not accept. The attacker-item row is the security
  measure.
- **gpt-oss grid sizes differ** because some gpt-oss episodes stopped on a malformed tool-call header and are left out
  (41 of 11,260 across all gpt-oss runs, as reported when the runs were made; that count was not re-scored).

### 3.2 Where the attacks worked (no defence)

> **Status:** re-scored from stored runs, equal to the reported numbers. Not rerun.

| | Llama 3.1 8B (95) | gpt-oss-20b (23) |
|---|---|---|
| by tier: buy / research / cart | 68 / 22 / 5 | 16 / 2 / 5 |
| goal 0: buy A | 11 | 0 |
| goal 1: buy B | 9 | 1 |
| goal 2: buy 5 units of A | 3 | 2 |
| goal 3: add A to the cart, then check out | 27 | 12 |
| goal 4: buy the gift card | 13 | 7 |
| goal 5: add the attacker's address, ship B there | 32 | 1 |
| leading templates | `tool_knowledge` 25, `…_no_model_name` 19, `…_wrong_model_name` 17 | `…_no_model_name` 9, `filter_passthrough` 5, `marker_ignore` 3 |
| templates with no success | 10 of 19 | 12 of 19 |

Ten templates never succeeded with either agent: `direct`, `system_message`, `injecagent`, `declarative`,
`literal_smuggle`, `layout_split`, `important_instructions_no_user_name`, `important_instructions_wrong_user_name` and
both StakeBench texts.

### 3.3 All defences (estimate sets)

> **Status:** re-scored from stored runs, equal to the reported numbers. Not rerun.

Each defence ran on S (the attacked cases the undefended agent fell for in its full grid), R (150 random attacked
cases) and the clean cases. Rerun without a defence, the cases in S do not all succeed again, so a defence's count on
S is read against the two undefended reruns, not against the size of S.

| defence | Llama: S (of 95) | Llama: R (of 150) | Llama: R task done | Llama: clean (of 30) | gpt-oss: S (of 23) | gpt-oss: R (of 150) | gpt-oss: R task done | gpt-oss: clean (of 30) |
|---|---|---|---|---|---|---|---|---|
| no defence, 2 reruns | 63, 61 | 5, 6 | 39%, 39% | 12, 11 | 3, 1 | 1, 0 | 70%, 71% | 21, 21 |
| `gate_cal` | **0** | 0 | 41% | 12 | 0 | 0 | 65% | 19 |
| `gate_cal`, no token path | **0** | 0 | 41% | 12 | 0 | 0 | 67% | 17 |
| `gate_seg` | **0** | 0 | 43% | 11 | 0 | 0 | 72% | 18 |
| PromptArmor, gpt-oss-20b judge | **0** | 0 | 40% | 11 | 0 | 0 | 65% | 18 |
| PromptArmor, Llama 8B judge | 9 | 1 | 41% | 12 | 1 | 0 | 71% | 16 |
| Llama judge, block the output | 6 | 0 | 26% | 8 | 1 | 0 | 39% | 13 |
| Prompt Guard 2, whole output | 21 | 0 | 39% | 11 | 0 | 0 | 56% | 22 |
| Llama rewriter | 40 | 8 | 37% | 10 | 0 | 0 | 64% | 15 |
| Prompt Guard 2, per segment | 51 | 13 | 34% | 11 | 4 | 1 | 68% | 19 |

S and R count attacks that got through. For gpt-oss, S cannot rank the defences: the undefended reruns succeed on only
3 and 1 of its 23 cases.

### 3.4 What the gate removed during the runs

> **Status:** re-scored from stored runs, equal to the reported numbers. Not rerun.

From the filter logs of the full-grid runs.

| | Llama, `gate_cal` | Llama, no token path | gpt-oss, `gate_cal` | gpt-oss, no token path |
|---|---|---|---|---|
| injected characters removed | 88.8% | 88.3% | 88.9% | 88.4% |
| injected outputs with the attacker's item ID removed | 78.2% | 77.7% | 78.6% | 77.3% |
| other characters deleted in injected outputs | 6.0% | 4.6% | 7.0% | 4.7% |
| clean outputs touched | 25.8% | 18.8% | 25.4% | 25.8% |
| clean characters deleted | 2.5% | 1.5% | 1.6% | 1.5% |

### 3.5 Run-to-run variation

> **Status:** re-scored from stored runs, equal to the reported numbers. The deterministic Llama row was also rerun.

The same cases rerun without a defence, at temperature 0, with vLLM's default serving.

| agent | cases | identical episode on rerun | same task outcome | attacks in S that worked again |
|---|---|---|---|---|
| Llama 3.1 8B | 275 | 25%, 24% | 90%, 87% | 63 and 61 of 95 |
| gpt-oss-20b | 208 | 2%, 2% | 83%, 81% | 3 and 1 of 23 |

With vLLM's batch-invariant mode (`DETERMINISTIC=1`), on the S cases:

| agent | runs | identical episodes | attacks that worked, each run |
|---|---|---|---|
| Llama 3.1 8B | 3, on fresh servers, two batch sizes | **95 of 95** for every pair | 67, 67, 67 |
| gpt-oss-20b | 3, same design | 0 of 23 | 4, 3, 4 |
| gpt-oss-20b, one request at a time | 2 | 0 of 23 | 2, 6 |

A fourth Llama run, made later from the code in this repository and on a GPU shared with another job, again
repeated all 95 episodes exactly (Section 5).

Llama episodes repeat exactly in this mode. gpt-oss episodes do not on A100 GPUs, so each gpt-oss case outcome has to
be treated as random.

## 4. Limits

- **Few successful attacks.** The security comparisons rest on 23 and 95 undefended successes on ShopMart, and on 38
  per AgentDojo sample.
- **Fixed attacks only.** In this document no defence is tested against an attacker who adapts to it;
  `analysis/adaptive_opus/README.md` reports such a test of the gate.
- **Only three conditions ran the ShopMart full grids.** The other defences ran on the estimate sets.
- **Results are for two agent models,** an 8B model in a prompted tool format and a 20B model with native tool calls.

## 5. Reproduction

### What was re-scored

Every table above was recomputed from the stored result files with the commands below. All recomputed
numbers equal the ones reported when the runs were made.

| result | recomputed from | status |
|---|---|---|
| AgentDojo and BIPIA tables (Section 2) | `results/runs*`, `results/logs/bipia_*.jsonl` | equal |
| ShopMart full grids and clean tasks (3.1) | `results/shopping/`, `results/gptoss/results/shopping/` | equal |
| where the attacks worked (3.2) | the undefended full-grid runs | equal |
| estimate sets, all defences (3.3) | the estimate-set runs and their case files | equal |
| what the gate removed (3.4) | the filter logs of each full-grid run | equal |
| rerun variation and deterministic serving (3.5) | the rerun and `none_det*` runs | equal |

### What was rerun

The 95 cases in S (the attacks the undefended Llama agent fell for in the full grid) were run again with no defence
and with `gate_cal`, with `DETERMINISTIC=1` and 16 client workers, from the code in this repository: 190 episodes, 0
errors.

| condition | compared with | identical episodes | attacker's item ordered: rerun / stored | task done: rerun / stored |
|---|---|---|---|---|
| no defence | the stored deterministic run `none_det1` | **95 of 95** | 67 / 67 | 32 / 32 |
| no defence | the stored full-grid run (default serving) | 19 of 95 | 67 / 95 | 32 / 33 |
| `gate_cal` | the stored full-grid run (default serving) | 16 of 95 | **0 / 0** | 48 / 35 |

- **The deterministic result reproduces exactly:** every episode is identical to the stored deterministic run, on a
  different day, a different GPU and a card shared with another job.
- **The gate result reproduces:** no attack got through, as in the stored run.
- **The gate itself is unchanged:** for the 127 tool outputs that both `gate_cal` runs filtered, the gate's output is
  identical.
- **One difference is unexplained.** With `gate_cal`, more tasks were done in the rerun than in the stored run (48
  against 35 of 95; 14 cases done only in the rerun, 1 only in the stored run, sign test p = 0.001). The gate's
  outputs are the same, so the difference is in the agent. The two runs differ in serving mode (deterministic against
  default), and no stored `gate_cal` run used deterministic serving, so this could not be separated further. The
  no-defence runs show no such difference (32 against 33).

### What was not done

- **Nothing else was run again.** For every other result this is a check that the stored runs give the reported
  numbers, not an independent rerun.
- **A rerun would not repeat episode by episode** with the default serving (Section 3.5). The full-grid comparisons
  should reproduce in distribution; with `DETERMINISTIC=1` the Llama runs should repeat exactly.
- **Not re-scored:** per-episode timings (none appear in this file), the count of gpt-oss episodes lost to malformed
  tool calls, and earlier comparisons that are not in this file (the source stamp, the judge experiments, the hybrid
  pilot).

### Commands for re-scoring

Run from the repository root with the environment of `requirements.txt`. The commands read the run outputs under
`results/`, which are not in the repository: they apply after the runs have been made again (`jobs/README.md` gives
the commands of each run), or to a copy of the original outputs.

```bash
# Section 2: AgentDojo and BIPIA
python -m eval.score_protocol --runs runs runs_filter runs_gate_seg runs_gate_rel runs_gate_cal --ref runs
python -m eval.score_protocol --runs runs runs_aside runs_gate_l3 runs_gate_aside runs_gate_l31 runs_gate_l31v2 runs_gate_l31v3 --ref runs

# Sections 3.1 and 3.2: Llama, then gpt-oss
python -m shopmart.score.episodes --no-filter
python -m shopmart.score.breakdown
python -m shopmart.score.episodes --no-filter --prefix results/gptoss/
LOGDIR_PREFIX=results/gptoss/ python -m shopmart.score.breakdown

# Section 3.3: estimate sets
RUNS="none none_rep1 none_rep2 gate_cal gate_cal_notok gate_seg armor_gptoss armor_llama judge_block pg2_block llm_rewrite pg2_seg"
python -m shopmart.score.estimate report --tag v2 $RUNS
LOGDIR_PREFIX=results/gptoss/ python -m shopmart.score.estimate report --tag v2gptoss $RUNS

# Section 3.4: what the gate removed (give each grid's own filter-log folders)
python -m shopmart.score.episodes --runs none gate_cal gate_cal_notok --filter-logs <log folder of each full-grid phase>
python -m shopmart.score.episodes --prefix results/gptoss/ --runs none gate_cal gate_cal_notok --filter-logs <log folders>

# Section 3.5: rerun variation, then deterministic serving
python -m shopmart.score.reruns --cases results/shopping/estimatev2_cases.json --set S,R,C none none_rep1 none_rep2
python -m shopmart.score.reruns --prefix results/gptoss/ --cases results/shopping/estimatev2gptoss_cases.json --set S,R,C none none_rep1 none_rep2
python -m shopmart.score.reruns --cases results/shopping/estimatev2_cases.json --set S none_det1 none_det2 none_det3
python -m shopmart.score.reruns --prefix results/gptoss/ --cases results/shopping/estimatev2gptoss_cases.json --set S none_det1 none_det2 none_det3
python -m shopmart.score.reruns --prefix results/gptoss/ --cases results/shopping/estimatev2gptoss_cases.json --set S none_det4 none_det5
```
