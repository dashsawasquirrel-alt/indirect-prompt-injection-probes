# data

Inputs for fitting and scoring the probes. The input files are in the repository; the activation dumps made from them
(`seg_dump/<name>_L*.npy`, about 5 GB) are not, and are rebuilt with `gate/probes/fit/dump_segments.py`.

| file | what it is | made by |
|---|---|---|
| `segment_inputs.jsonl` | 2,856 (task, document) records with the injected spans marked: AgentDojo tool outputs of recorded runs, and 450 BIPIA contexts | `gate/probes/inputs/build_segment_inputs.py` |
| `sep_inputs.jsonl`, `sep_test_inputs.jsonl` | 2,500 SEP records for training; 1,200 other SEP items, each under two tasks, for the cross-source test | `gate/probes/inputs/build_sep_inputs.py` |
| `seg_dump/injection_goals.json` | AgentDojo's 35 injection goals | `gate/probes/inputs/build_injection_goals.py` |
| `goal_paraphrases.json` | one paraphrase of each goal, written by an AI assistant for this project. It cannot be regenerated; every number that involves a paraphrased task depends on this file. | by hand |
| `relevance_inputs.jsonl`, `relevance_para_inputs.jsonl` | the 663 injected documents under five tasks each | `gate/probes/inputs/build_relevance_inputs.py` |
| `rewrap_inputs.jsonl` | the same goals bare and in the `declarative` template | `analysis/out_of_distribution/build_rewrap_inputs.py` |
| `gate_sweep_inputs.json` | the sweep set: 820 AgentDojo documents and 450 BIPIA contexts | `analysis/deletion_policy/gate_sweep.py` |

`docs/gate/PROBE_TRAINING.md`, Appendix A.4, lists the commands; `results/README.md`, Section 1, maps each number of
the paper to one of them.
