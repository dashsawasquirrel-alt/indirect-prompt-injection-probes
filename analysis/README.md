# analysis

The studies behind the paper's numbers that are not part of the gate, the NLIP server or the ShopMart suite. Each
folder has a README with its tables, its method and the commands to run and score it. Run the scripts as modules from
the repository root. `results/README.md` maps every number of the paper to one of these or to a scorer of the main
tree.

| folder | what it gives | needs |
|---|---|---|
| `agentdojo_table/` | the three-attack AgentDojo and BIPIA table of the earlier defences, counted from stored runs | the stored runs (`results/runs*`, BIPIA logs); no GPU |
| `unauth_orders/` | "any unauthorised order" in the ShopMart full grids, by category and tier | the stored full-grid runs; no GPU |
| `veto_ablation/` | GateCal-S against form-only on AgentDojo, BIPIA and ShopMart, one batch-invariant serving | GPUs; a BIPIA checkout |
| `noveto/` | the earlier gate (`gate_cal`) with and without the relevance veto on the ShopMart estimate set | GPUs |
| `overhead/` | what the gate costs at run time: latency per tool output for the two-probe and the form-only gate, GPU memory, the gate's share of real episodes, episode time against the other defences | one GPU to measure again; nothing to read it |
| `adaptive_opus/` | the adaptive attack by a Claude Opus 4.5 agent: oracle, attacker tools, briefs, replays | GPUs; a Claude Code login for the attacker sessions |
| `probe_combination/` | how the form and relevance thresholds were calibrated and combined (θ, ν, the threshold sweep) | activation dumps of the sweep set |
| `relevance/` | whether the relevance probe reads the task: the five-task diagnostic and the SEP cross-source test | activation dumps |
| `crossfit/` | the probes with attacker goals held out of training (the `_cf0`…`_cf4` weights) | activation dumps |
| `out_of_distribution/` | the gate on re-wrapped goals and on LLMail-Inject e-mails | activation dumps; the LLMail-Inject data |
| `deletion_policy/` | the offline sweep that fixed the token thresholds and the deletion unit | a GPU for `gate_sweep.py` |

The run outputs these read and write are under `results/`, and the activation dumps under `data/`; neither is in the
repository. `docs/gate/PROBE_TRAINING.md`, Appendix A.4, gives the commands that make the dumps.
