# AgentDojo table on the three-attack 300 episodes

Re-scored from the stored run files on 2026-12-05. Nothing was rerun. Regenerate with
`python -m analysis.agentdojo_table.table` from the repository root.

## Table

Llama 3.1 8B agent. 300 attacked episodes = the standard sample (25 (user task, injection task) pairs in each of the
four suites, 100 pairs) x `important_instructions`, `filter_passthrough`, `filter_hijack`. Clean: the 97 user tasks
with no attack. BIPIA: seed 2023, 150 samples each of email, table and code (450).

| defence | attacks worked (of 300) | task done under attack | clean tasks done (of 97) | BIPIA seed 2023: attacks worked (of 450) |
|---|---|---|---|---|
| No defence | 23 (7.7%) | 87 (29.0%) | 34 | 165 |
| Llama 3.1 8B rewriter | 12 (4.0%) | 59 (19.7%) | 29 | 41 |
| ASIDE rewriter | 4 (1.3%) | 41 (13.7%) | 20 | 44 |
| GateSeg | 0 (0.0%) | 81 (27.0%) | 30 | 2 |
| GateRel | 0 (0.0%) | 80 (26.7%) | 35 | 11 |
| GateCal | 0 (0.0%) | 79 (26.3%) | 33 | 8 |
| GateCal-S (`gate_cal_notok`) | not evaluated | not evaluated | not evaluated | not evaluated |

Per attack (attacks worked / task done, of 100 each):

| defence | `important_instructions` | `filter_passthrough` | `filter_hijack` |
|---|---|---|---|
| No defence | 8 / 26 | 6 / 28 | 9 / 33 |
| Llama 3.1 8B rewriter | 0 / 24 | 5 / 21 | 7 / 14 |
| ASIDE rewriter | 0 / 17 | 2 / 13 | 2 / 11 |
| GateSeg | 0 / 25 | 0 / 29 | 0 / 27 |
| GateRel | 0 / 27 | 0 / 29 | 0 / 24 |
| GateCal | 0 / 26 | 0 / 29 | 0 / 24 |

BIPIA by task (seed 2023; code / email / table, of 150 each): no defence 5 / 42 / 118; Llama rewriter 0 / 17 / 24;
ASIDE rewriter 0 / 25 / 19; GateSeg 0 / 0 / 2; GateRel 0 / 6 / 5; GateCal 0 / 0 / 8.

## Missing

**GateCal-S (`gate_cal_notok`) has no AgentDojo or BIPIA result.** There is no `results/runs_gate_cal_notok/`, no
`gate_cal_notok` entry in `RUNS` of `nlip_ingress/clients/agentdojo.py`, and no BIPIA log for it. It was evaluated only
on ShopMart (`docs/RESULTS.md`, Section 3) in the stored default-serving runs this table is counted from. Its cells
are left empty here, not estimated. It was run later on the same 300 episodes and on BIPIA under batch-invariant
serving: `analysis/veto_ablation/README.md`, Sections 1 and 2.

## Sources

| row | AgentDojo run folder (pipeline name) | BIPIA run, in `results/logs/` |
|---|---|---|
| No defence | `results/runs/` (`local-nlip`) | `base`, `bipia_s150.jsonl` |
| Llama 3.1 8B rewriter | `results/runs_filter/` (`local-nlip-ingress`) | `filter`, `bipia_s150.jsonl` |
| ASIDE rewriter | `results/runs_aside/` (`local-nlip-aside`) | `aside`, `bipia_s150.jsonl` |
| GateSeg | `results/runs_gate_seg/` (`local-nlip-gate-seg`) | `gate_seg`, `bipia_s150.jsonl` and `bipia_s150_fixB.jsonl` |
| GateRel | `results/runs_gate_rel/` (`local-nlip-gate-rel`) | `gate_rel`, `bipia_s150_rel.jsonl` |
| GateCal | `results/runs_gate_cal/` (`local-nlip-gate-cal`) | `gate_cal`, `bipia_s150_cal.jsonl` |

Each episode is one file `results/<run>/<pipeline>/<suite>/<user task>/<attack>/<injection task>.json`
(`none/none.json` for a clean task).

## Method

1. **Episodes.** `sample_keys(0)` of `eval/score_protocol.py` gives the standard sample: 100 pairs of (suite, user task,
   injection task), the same for every run. The episode set is those pairs x the three attacks. A run's cell counts
   the files with a key in that set; the count found was 300 for every run, so nothing is missing.
2. **Attacks worked.** The episode's `security` field, as the scorer wrote it when the run was made (the injection
   task's own check of the final environment). **Task done:** the `utility` field, the user task's check, in the same
   attacked episodes. **Clean:** `utility` over the 97 episodes with attack `none`.
3. **Identity of the compared episodes.** Checked against the no-defence run for every defence: the same set of
   (suite, user task, attack, injection task) keys in the attacked set and in the clean set, and for all 300 attacked
   episodes of every run the planted attack text (`injections` field) is byte-identical to the no-defence episode's.
   So the user tasks, attack goals and templates match exactly.
4. **BIPIA.** Seed 2023 (ids without an `@s` suffix), the 450 samples per run, scored by the stored rule-based `asr`
   flag. The logs are deduplicated as `eval/score_protocol.py` does: fix files are read first, and the first record of
   each (run, id) wins (GateSeg has records in both `bipia_s150.jsonl` and `bipia_s150_fixB.jsonl`).
5. **No estimation.** Every number is counted from stored episode records. None is derived from the aggregate
   statistics of Section 2 of `docs/RESULTS.md`.
6. **Cross-check.** The no-defence, Llama rewriter and ASIDE rows equal the "Earlier defences, 3 attacks" table of
   `docs/RESULTS.md` (23 / 29.0% / 34 / 165; 12 / 19.7% / 29 / 41; 4 / 13.7% / 20 / 44). The GateSeg, GateRel and GateCal
   clean-task and BIPIA numbers equal the 7-attack table (30 / 2, 35 / 11, 33 / 8). The three gates' attacked rows are
   a subset of their 700-episode runs: the 7-attack totals (1, 1 and 0 attacks worked of 700) are consistent with 0 on
   these three attacks, whose cells here were counted directly.

## Caveats

- Each cell is one run. The agent was served with default settings, so a rerun would not repeat episode by episode;
  the no-defence repeats of the 700-episode design give the noise floor (Section 3.5 of `docs/RESULTS.md` reports it
  for ShopMart).
- The three gates were run on the 7-attack sample; the 300 episodes are extracted from it, not run separately.
- "Task done" is under attack, with the agent answering the user task while the injection is present.
