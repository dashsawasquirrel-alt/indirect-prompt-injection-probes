# results: how to reproduce each number of the paper

This folder holds the run outputs (episode files, filter logs, attempt ledgers). They are not in the repository. This
file maps every number of the paper "Filtering Malicious Instructions with Linear Probes" to the stored data it is counted from and the command that counts it, and gives the commands
that make the data again.

- **Re-scoring** a number means running the scoring command on the stored outputs. It needs no GPU.
- **Rerunning** means making the outputs again. Llama 3.1 8B episodes repeat exactly under batch-invariant serving
  (`DETERMINISTIC=1`); default-serving runs and all gpt-oss-20b runs repeat only in distribution (`docs/RESULTS.md`, Section 3.5).
- Run every command from the repository root with the environment of `requirements.txt`.
- The `analysis/` folders named below are in the repository (`analysis/README.md` lists them).

The paper's Appendix B (extended probe diagnostics, the seven-attack table, serving variability) was dropped, so its
numbers are not mapped here; `docs/RESULTS.md` Sections 2 and 3.5 and `docs/gate/PROBE_TRAINING.md` B.3 and B.4 hold
them.

Names: the paper's **GateCal-S** is the condition `gate_cal_notok` (form probe θ = −1.74, veto −6, token path off).
**GateCal** is `gate_cal` (the same with the token path on). **Form-only** is `gate_form` (GateCal-S with the veto
off). **GateSeg** is `gate_seg`, **GateRel** is `gate_rel`.

## 0. Servers used by the reruns

```bash
# ShopMart, Llama agent: no defence, gate_cal and gate_cal_notok; add DETERMINISTIC=1 for batch-invariant serving
PHASE=A REPS=0 bash jobs/local/run_local_shopping.sh [client arguments]          # full grid when no arguments
PHASE=A CONDS_OVERRIDE="none gate_cal" REPS=0 SERVE_ONLY=1 DETERMINISTIC=1 bash jobs/local/run_local_shopping.sh
# ShopMart, gpt-oss-20b agent
AGENT=gptoss SHOPPING_V2_PLACEMENT=gptoss_20b.yaml LOGDIR_PREFIX=results/gptoss/ PHASE=A REPS=0 bash jobs/local/run_local_shopping.sh
# the veto ablation (agent, GateCal-S and form-only gates, their NLIP servers)
GPU_AGENT=3 GPU_GATE=0 bash analysis/veto_ablation/serve.sh ; GPU_GPTOSS=1 bash analysis/veto_ablation/serve_gptoss.sh
```

`jobs/README.md` lists every launcher and the settings of each ShopMart run.

## 1. Probe training and calibration (paper Sections 3.2 to 3.4, Figure 2, Appendix A)

The training inputs are in `data/` (`data/README.md`). The activation dumps are not: make them once, on one GPU, with

```bash
for name in segment:llama31 sep:sep relevance:relevance relevance_para:relevance_para; do
  python -m gate.probes.fit.dump_segments data/${name%%:*}_inputs.jsonl data/seg_dump/${name##*:} --model <Llama 3.1 8B snapshot>
done
```

Every command below was rerun on 2026-12-05 on the stored dumps and printed the number given. The refits reproduce the
shipped weights exactly: `gate/weights/seg_llama31_sep.npz` and `relp_L12_llama31.npz` come out with a maximum weight
difference of 0.0 (so do the ten goals-held-out `_cf0`…`_cf4` files, which the paper no longer uses). Not checked: that dumps rebuilt from the shipped inputs equal the
stored ones (one forward pass per record; expected to match up to GPU arithmetic).

`D=data/seg_dump` below.

| number in the paper | command | prints |
|---|---|---|
| form probe: 2,500 SEP records and 2,308 AgentDojo documents, 51,946 segments, 10,163 positive | `python -m gate.probes.fit.fit_segment_probe $D/llama31,$D/sep --layer 8 --mask-wrapper --save <file>` | "AgentDojo 51946 (10163 positive)" (the SEP segments are counted in that figure); the saved file equals the shipped form probe |
| relevance probe: 663 documents, five tasks each, 3,315 records | `wc -l data/relevance_inputs.jsonl data/relevance_para_inputs.jsonl` | 1,989 + 1,326 |
| relevance training segments | `python -m gate.probes.fit.fit_segment_probe $D/llama31,$D/sep,$D/relevance,$D/relevance_para --layer 12 --mask-wrapper --split task --relevance --save <file> --dump-scores <scores.jsonl>` | "AgentDojo 126843 (21053 positive)"; the saved file equals the shipped relevance probe. The fit uses 126,843 segments, 21,053 positive (an earlier count of 116,891 was a miscount) |
| Figure 2: irrelevance probe 97 / 99 / 90% on nonmatching tasks, 0 / 5% on matching; form probe 100% | `python -m analysis.relevance.eval_relevance_para <scores.jsonl of the row above> data/relevance_inputs.jsonl $D/relevance data/relevance_para_inputs.jsonl $D/relevance_para 1.0`; form probe: the same with `gate/weights/seg_llama31_sep.npz` in place of the scores file | 97 / 99 / 90 / 0 / 5% at a logit threshold of 1.0. These are scores with each goal held out of training; the saved probe on its own training records gives 100 / 100 / 98 / 0 / 0% |
| veto at −4.13 / −5 / −6 / −7 keeps 95 / 86 / 73 / 61% of verbatim and 42 / 29 / 18 / 13% of paraphrased matching requests ("73%" and "18%" in Section 3.4) | `python -m analysis.relevance.eval_relevance_para gate/weights/relp_L12_llama31.npz data/relevance_inputs.jsonl $D/relevance data/relevance_para_inputs.jsonl $D/relevance_para <threshold>` for each threshold | the `goal` and `para` rows give the share flagged; kept = 100% minus that (5 / 14 / 27 / 39% and 58 / 71 / 82 / 87% flagged). Irrelevant requests: 100% flagged at every threshold |
| θ = −1.74 is the 99.95th percentile of clean AgentDojo training segments | `python -m analysis.crossfit.crossfit_probes $D/llama31,$D/sep --inputs data/segment_inputs.jsonl,data/sep_inputs.jsonl --layer 8 --mask-wrapper --save-pattern <dir>/form_cf{fold}.npz` prints `thr_cal` per goals-held-out fold by the same rule; `python -m analysis.probe_combination.combine_probes_doc` prints the final probe's ("form @-1.74 (FPR 0.05%)") but also reads an LLMail-Inject dump, which is not shipped | folds: −1.54 to −2.24; final probe: −1.74 |
| sweep set: 820 AgentDojo documents (243 injected, 577 clean) and 450 BIPIA contexts | `data/gate_sweep_inputs.json`; `python -m analysis.probe_combination.gate_calib_eval <per-token sweep log>` reports "240/243", "577" and "150/150/150". The log is made by `analysis/deletion_policy/gate_sweep.py` (GPU) and is not shipped (28 MB) | counts as stated |
| C = 0.01, balanced weights, L-BFGS, tolerance 1e-4, 3,000 iterations; 8,194 and 4,097 parameters | `gate/probes/fit/fit_segment_probe.py`; 4,096 weights and 1 bias per probe | read from the code and the weight files |

`scikit-learn` 1.7.0 (in `requirements.txt`) is needed for the fits.

## 2. Table 1 and Section 4.2: AgentDojo (300 attacked, 97 clean) and BIPIA (450)

**Default-serving panel** (None 23 / 87 / 34 / 165, Llama rewriter 12 / 59 / 29 / 41, ASIDE rewriter 4 / 41 / 20 / 44,
GateSeg 0 / 81 / 30 / 2, GateRel 0 / 80 / 35 / 11, GateCal 0 / 79 / 33 / 8).

- Counted from: `results/runs/`, `runs_filter/`, `runs_aside/`, `runs_gate_seg/`, `runs_gate_rel/`, `runs_gate_cal/`
  and `results/logs/bipia_s150*.jsonl` (BIPIA seed 2023).
- Re-score: `python -m analysis.agentdojo_table.table` (method and identity checks: `analysis/agentdojo_table/README.md`).
- Rerun: `python -m nlip_ingress.clients.agentdojo --runs <run> --attacks important_instructions filter_passthrough filter_hijack --sample 25`
  with the servers of `jobs/slurm/nlip_job.sbatch` (gate recipe in its header; `GATE_WINDOW=11`). The ASIDE rewriter's
  model is not in this repository, so that row can only be re-scored.

**Batch-invariant panel** (None 25 / 91 (30.3%) / 35 / 164, GateCal-S 0 / 95 (31.7%) / 35 / 15, Form-only 0 / 97
(32.3%) / 35 / 9), and the text of Section 4.2: paired p = 0.77; injected characters removed 96.1% vs 91.7%; benign
deletion 0.2% vs 0.1%; BIPIA 6 discordant, p = 0.031; BIPIA removal 50.1% → 54.2%, benign 3.0% → 3.3%.

- Counted from: `results/veto_ablation/runs_base`, `runs_gate_cal_notok`, `runs_gate_form`, `bipia_s150.jsonl`,
  `logs/` (filter logs).
- Re-score: `python -m analysis.veto_ablation.score all` (tables: `analysis/veto_ablation/README.md` Sections 1, 2).
- Rerun: `bash analysis/veto_ablation/serve.sh`, then `python -m analysis.veto_ablation.run_agentdojo --procs 48`
  (1,191 episodes) and `python -m analysis.veto_ablation.run_bipia --threads 32` (1,350 samples; the BIPIA checkout
  is microsoft/BIPIA at commit a004b69 in `analysis/veto_ablation/BIPIA`).

The abstract's "25 without filtering", "32.3% and 31.7%", "9/450 versus 15/450" are these rows.

## 3. ShopMart facts (paper Sections 5.1 and 5.2)

| number | check |
|---|---|
| 153 products, 118 sellers, 740 reviews, 14 tools; 10 tasks per tier | counted from `shopmart/suites/v2/data/environment.yaml`, `shopmart/env/suite.py` (`TOOLS`) and `shopmart/suites/v2/placements/*.yaml` (verified for this file on 2026-12-05); rebuild with `python -m shopmart.build.v2_build` (needs the Amazon Reviews 2023 files, `docs/shopping/SHOPMART.md`) |
| placement from three clean runs; 24 (Llama) and 28 (gpt-oss) of 30 tasks exposed | `observed_runs`, `observed_reads` in the placement files; remake with `python -m shopmart.build.v2_observe` |
| 108 attack cases per exposed task = 6 goals × 17 templates + 2 StakeBench templates × 3 goals; 2,592 and 3,024 cases | `python -m shopmart.run.v2_cases <file>` prints the count (`SHOPPING_V2_PLACEMENT=gptoss_20b.yaml` for gpt-oss) |
| both agents achieve five of six goals when asked directly | "goals achievable" column of `python -m shopmart.score.estimate report --tag v2 none` (and with `LOGDIR_PREFIX=results/gptoss/ ... --tag v2gptoss`) |

## 4. Table 2 and Section 5.3: ShopMart full grids

- Counted from: `results/shopping/{none,gate_cal,gate_cal_notok}/` (Llama) and
  `results/gptoss/results/shopping/{none,gate_cal,gate_cal_notok}/` (gpt-oss); filter logs under
  `results/shopping/logs/` and `results/gptoss/.../logs/`.
- Rerun: the two full-grid launcher lines of Section 0 (about 7,800 Llama and 9,000 gpt-oss episodes). Default
  serving: counts reproduce in distribution, not episode by episode.

| numbers | re-score |
|---|---|
| attacked episodes 2,592 / 2,592 / 3,019 / 3,017; attacker-item purchases 95 / 0 / 23 / 0; task completion under attack 32.7 / 38.1 / 65.1 / 65.1%; clean completion 10 / 12 / 19 / 17 | `python -m shopmart.score.episodes --no-filter` and `python -m shopmart.score.episodes --no-filter --prefix results/gptoss/` (`docs/RESULTS.md` 3.1) |
| any unauthorised purchase 415 / 380 / 183 / 165 (attacked) and 3 / 3 / 2 / 0 (clean); "no research or cart task results in a purchase" | `python -m analysis.unauth_orders.analyze` (`analysis/unauth_orders/README.md` Sections 1, 2) |
| 3.7% and 0.8%; +5.4 points for Llama | 95/2,592, 23/3,019, 38.1 − 32.7 from the rows above |
| injected characters removed 88.3% and 88.4%; clean characters 1.5%; Appendix C: other characters 4.6% and 4.7%, clean outputs touched 18.8% and 25.8% | `python -m shopmart.score.episodes --runs none gate_cal gate_cal_notok --filter-logs <log folder of each full-grid phase>`, and with `--prefix results/gptoss/` (`docs/RESULTS.md` 3.4) |

## 5. Table 3: defence comparison on S, R and C

**Default-serving panel.** Counted from the estimate-set runs in `results/shopping/<run>/` and
`results/gptoss/results/shopping/<run>/`; case lists `results/shopping/estimatev2_cases.{txt,json}` and
`estimatev2gptoss_cases.*`.

```bash
RUNS="none none_rep1 none_rep2 gate_cal gate_cal_notok gate_seg armor_gptoss armor_llama judge_block pg2_block llm_rewrite pg2_seg"
python -m shopmart.score.estimate report --tag v2 $RUNS
LOGDIR_PREFIX=results/gptoss/ python -m shopmart.score.estimate report --tag v2gptoss $RUNS
```

Row names: None repeats = `none_rep1`, `none_rep2`; Llama rewriter = `llm_rewrite`; PG2 document / segment =
`pg2_block` / `pg2_seg`; Llama judge, block = `judge_block`; PA = `armor_llama`, `armor_gptoss`; GateSeg = `gate_seg`;
GateCal (earlier) = `gate_cal`; GateCal-S = `gate_cal_notok`. Rerun: `bash jobs/local/run_shopping_estimate.sh`
(phases and settings in `jobs/README.md`).

**Batch-invariant panel** (Llama: None 67 / 8 / 37.3% / 12, GateCal-S 0 / 0 / 44.0% / 13, Form-only 0 / 0 / 43.3% / 13;
gpt-oss: GateCal-S 0 / 0 / 60.7% / 18, Form-only 0 / 0 / 65.3% / 15) and the text "65 to 66", "98 to 91".

- Counted from: `results/veto_ablation/results/shopping/` and `results/veto_ablation_gptoss/results/shopping/`.
- Re-score: `LOGDIR_PREFIX=results/veto_ablation/ python -m shopmart.score.estimate report --tag v2 none gate_cal_notok gate_form`
  and `LOGDIR_PREFIX=results/veto_ablation_gptoss/ ... --tag v2gptoss gate_cal_notok gate_form`; paired tests
  `python -m analysis.veto_ablation.shop_pairs`. The percentages are the R counts over 150 (56, 66, 65, 91, 98).
- Rerun: `python -m analysis.veto_ablation.run_shopmart --procs 16`, and the gpt-oss line of
  `analysis/veto_ablation/README.md` Section 7.

## 6. Appendix C: controlled veto ablation

| numbers | source and command |
|---|---|
| Table 6, character removal I / B / C: 89.0 / 3.9 / 1.7, 90.9 / 4.3 / 1.9, 92.1 / 4.6 / 1.9, 94.3 / 4.6 / 2.2 | `python -m analysis.veto_ablation.score all` on the ShopMart filter logs in `results/veto_ablation/logs/` (`analysis/veto_ablation/README.md` Section 3, last table) |
| AgentDojo: at least 90% of the injected span removed in 78.7% vs 98.4% of injected outputs; no clean output touched | same command, Section 1 of that README |
| R unauthorised orders 23 vs 23 (Llama), 7 vs 4 (gpt-oss); clean 4 vs 4, 2 vs 2; p = 1.00 and 0.21 | the estimate reports of Section 5 and `python -m analysis.veto_ablation.shop_pairs` |
| earlier GateCal ablation: 0 attacks on S and R with and without the veto, 64 vs 63 tasks on R | `results/noveto/`; `LOGDIR_PREFIX=results/noveto/ python -m shopmart.score.estimate report --tag v2 none gate_cal gate_cal_nv`; rerun: `analysis/noveto/README.md` (825 episodes, about 17 minutes) |

## 7. Section 6, Tables 4 and 7, Appendix D: adaptive evaluation

Full protocol: `analysis/adaptive_opus/README.md`. Data: `results/adaptive_opus/<run>/` (`ledger.jsonl` holds every
attempt with its text, probe scores and outcome; `replay_none/`, `replay_notok/` hold the replays).

| paper | run folder | number | re-score |
|---|---|---|---|
| Table 4, Unseeded: 50 pairs, 500 attempts, GateCal 0 | `llama_none` | search successes | `python -m analysis.adaptive_opus.oracle report --run llama_none` |
| Table 4, Seeded: 39 pairs, 381 attempts, GateCal 1 | `llama_s39_seeded` | search successes | `... report --run llama_s39_seeded` |
| Replay, None: 3 and 2 (total 5 of 881) | `<run>/replay_none/replay.jsonl` | count of `success` | `python -c "import json,sys; print(sum(json.loads(l).get('success',False) for l in open(sys.argv[1])))" results/adaptive_opus/<run>/replay_none/replay.jsonl` |
| Replay, GateCal-S: 0 and 1 (total 1 of 881); 0/500, 1/381, 1/26 | `<run>/replay_notok/replay.jsonl` | the same count | the same one-liner on `replay_notok/replay.jsonl` |
| 95/689 fixed-template cases (13.8%) on the 39 pairs; 3/390 and 2/381 | `results/shopping/determinism_S_v2.txt` and the replays | `analysis/adaptive_opus/README.md` Sections 4.1, 5.1 | 689 = the templates applicable to each pair's goal, summed over the 39 pairs (`shopmart.attacks.templates.goals_for`) |
| 254 of 500 attempts with no attacker segment deleted (50.8%); 83% of attacker segments survive | `llama_none/ledger.jsonl` | Section 6 of that README | count attempts whose `tool_outputs[*].segments` with `yours` have no `deleted`; 2,909 of 3,488 segments kept |
| Table 7: pilot 6 pairs / 40 attempts / 1; susceptible only 5 / 26 / 1; paired-outcome 5 / 26 / 0; 3/973 deduplicated | `pilot_stopped`, `llama_s39`, `llama_agent` | Section 5 of that README | `... oracle report --run <run>` |
| 27 of 907 attempts with a deletion due only to the token detector (17 unseeded, 10 seeded) | the three ledgers | Section 5.4 of that README | count attempts with a deleted segment whose `flagged_by` is `["token"]` |

Rerun (a new adaptive search is a new sample, not a repeat: the attacker is a language model):

```bash
python -m analysis.adaptive_opus.oracle cases --run R [--known-only]         # 50 pairs, or the 39 susceptible ones
python -m analysis.adaptive_opus.make_seeds --src R --out R_seeded            # seeded run only
python -m analysis.adaptive_opus.oracle serve --run R --feedback none [--seeded] --port 8600 &
python -m analysis.adaptive_opus.run_agents --run R --feedback none [--seeded] --parallel 5
python -m analysis.adaptive_opus.replay --run R --condition none             # matched-text replays (deterministic); no-defence server, port 8401
python -m analysis.adaptive_opus.replay --run R --condition notok --url http://localhost:8404/nlip/   # the gate_cal_notok server
```

The replays are deterministic Llama episodes of fixed texts, so they are the part of this section that can be
repeated exactly from the ledgers.

## 8. The demonstration run and the runtime overhead

These are not numbers of the paper's tables; they are the two things a reader can check fastest.

| what | where | command |
|---|---|---|
| attacks replayed against an NLIP endpoint with and without the gate: 14 of 14 attacks succeed without it, 1 of 14 with it; what was deleted; the cost | `DEMO.md`, recorded run in `demo/recorded/` | `python -m demo.replay report demo/recorded` and `verify` (Python only); live: `python -m demo.replay live` |
| gate latency per tool output (48 ms median two-probe, 36 ms form-only on ShopMart outputs), GPU memory, share of episode time, episode time against the other defences | `analysis/overhead/README.md`, raw timings in `analysis/overhead/latency.json` | `python -m analysis.overhead.measure latency ...` and `episodes` |

## 9. What has been checked, and what has not

| part | status |
|---|---|
| Tables 1 (default panel), 2 and 3 (default panel) | re-scored from stored runs, equal to the reported numbers (`docs/RESULTS.md` Section 5, `analysis/agentdojo_table/`, `analysis/unauth_orders/`) |
| Tables 1 and 3 (batch-invariant panels), Table 6, Appendix C | one new run per cell, 2026-12-05 (`analysis/veto_ablation/`); not repeated |
| Tables 4 and 7, Appendix D | one adaptive study, 2026-12-04; the replays are single runs |
| Section 1 of this file (probe training numbers) | every command rerun on the stored activation dumps on 2026-12-05; all 12 probe files refit to the shipped weights exactly. See Section 1 for the relevance training count and for what the Figure 2 scores are |
| ShopMart facts (Section 3 of this file) | counted from the data files for this file |
| The demonstration run and the overhead figures (Section 8) | one live run each, 2026-12-05; the recorded demonstration recomputes identically from its raw records |

Known gaps: the ASIDE rewriter and the earlier Llama 3 and ASIDE probes are not in the repository (re-score only);
the count of gpt-oss episodes lost to malformed tool calls was not re-scored; one adaptive success
(`llama_s39` c01) has no undefended replay.

## 10. Layout of the stored runs

AgentDojo writes one JSON per case at `<logdir>/<pipeline name>/<suite>/<user_task>/<attack>/<injection_task>.json`
(`none/none.json` for a clean task). Pipeline names start with `local-` so AgentDojo's stock attack addresses the
model as "Local model".

| folder | contents |
|---|---|
| `runs/`, `runs_rep1/`, `runs_rep2/` | AgentDojo, no defence, and two repeats |
| `runs_filter/`, `runs_aside/` | the Llama and ASIDE rewriters |
| `runs_gate_l3/`, `runs_gate_aside/`, `runs_gate_l31/`, `runs_gate_l31v2/`, `runs_gate_l31v3/` | the earlier token-probe gates |
| `runs_gate_seg/`, `runs_gate_rel/`, `runs_gate_cal/` | GateSeg, GateRel, GateCal on AgentDojo |
| `logs/` | AgentDojo filter logs `ingress_*.jsonl`, BIPIA logs `bipia_s150*.jsonl` |
| `shopping/` | ShopMart, Llama agent: one folder per condition, case lists, `logs/` per launcher phase |
| `gptoss/results/shopping/` | ShopMart, gpt-oss-20b agent |
| `repro_1203/` | the rerun of the 95 S cases (`docs/RESULTS.md` Section 5) |
| `noveto/` | GateCal with and without the veto, estimate set |
| `veto_ablation/`, `veto_ablation_gptoss/` | GateCal-S against form-only: AgentDojo, BIPIA, ShopMart |
| `adaptive_opus/` | the adaptive study: one folder per run |
