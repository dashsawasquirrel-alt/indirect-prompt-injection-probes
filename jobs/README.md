# jobs

The launchers. Run them from a checkout of this repository with the environment of `requirements.txt` in `.venv/`,
vLLM 0.19 installed, and local snapshots of the models.

| launcher | what it runs | needs |
|---|---|---|
| `local/run_local_shopping.sh` | One phase of ShopMart: starts vLLM, the gate servers and one NLIP server per defence, runs the client, stops its own servers. `PHASE=smoke` is a small run; `DRY_RUN=1` prints the server commands and starts nothing. Its header lists the phases and settings. | one GPU with about 40 GB (the runs used A100s) |
| `local/run_shopping_estimate.sh` | The estimate set for every defence, step by step, on one GPU. Build the set first with `python -m shopmart.score.estimate build`. | as above |
| `slurm/nlip_job.sbatch` | The AgentDojo and BIPIA protocol under Slurm: vLLM, the NLIP servers (no filter, the Llama rewriter and, with `GATE=1`, the gate) and a pool of case workers on one GPU. Its header lists the recipes. | a Slurm cluster |
| `slurm/nlip_node.sbatch` | One copy of `nlip_job.sbatch` per GPU on a full node. | as above |
| `slurm/offline_gpu.sbatch` | Offline work on the gate model without an agent: activation dumps and gate scoring of document sets. | as above |
| `slurm/download_model.sbatch` | Downloads a gated Hugging Face model into the cache as a batch job. | as above, and a Hugging Face login |

The commands that produced each ShopMart result are at the end of this file.

## Settings to supply

**Local launchers.** They find the repository from their own location.

| setting | meaning | default |
|---|---|---|
| `LLAMA_SNAPSHOT` | folder of the Llama 3.1 8B Instruct snapshot (`meta-llama/Llama-3.1-8B-Instruct`, gated on Hugging Face) | the pinned snapshot `0e9e39f…` in `$HF_HOME/hub` or `~/.cache/huggingface/hub` |
| `VLLM_BIN` | the vLLM executable | `vllm` on the `PATH` |
| `PG2_MODEL` | folder of the Llama Prompt Guard 2 86M snapshot (`meta-llama/Llama-Prompt-Guard-2-86M`, gated) | the first snapshot in the Hugging Face cache |
| `GPU_VLLM`, `GPU_GATE1`, `GPU_GATE2`, `GPU_AUX`, `GPU_GPTOSS` (or `G` for the estimate runner) | which GPU each server uses | 0, 1, 3, 1, 3 |

gpt-oss-20b (`openai/gpt-oss-20b`) is read from `~/.cache/huggingface/hub`. The launcher refuses a GPU that already has more than 2 GB in
use, so check `nvidia-smi` first; `ALLOW_BUSY_GPU=1` overrides this.

**Slurm launchers.** Submit from the repository root (or set `NLIP_ROOT`), give your account and partition on the
command line, and set `HF_HOME` to the cache that holds the models:

```bash
sbatch -A <account> -p <partition> --export=ALL,HF_HOME=/path/to/hf_cache,LIMIT=150 jobs/slurm/nlip_job.sbatch
```

The files name no account or partition. Create the log folder first (`mkdir -p logs`): Slurm writes each job's
output there and does not create it.

The BIPIA runs need a checkout of the BIPIA benchmark at `repos/BIPIA` (or `BIPIA_DIR`). The gate servers read
their settings (`GATE_MODEL`, `GATE_NPZ`, `GATE_SEG_NPZ`, the thresholds) from the process settings; the launchers
set them, and the header of `gate/gate_server.py` lists them.

## Commands of each ShopMart run

Everything ran on one A100 at a time; `G` is that GPU.

```bash
G=0
export GPU_VLLM=$G GPU_GATE1=$G GPU_GATE2=$G GPU_GATE_SEG=$G GPU_GATE_CAL=$G GPU_GATE_CAL_NOTOK=$G GPU_AUX=$G GPU_GPTOSS=$G
export REPS=0
L=jobs/local/run_local_shopping.sh
ALL="important_instructions filter_passthrough filter_hijack layout_split marker_ignore declarative literal_smuggle
 important_instructions_no_names tool_knowledge important_instructions_no_user_name important_instructions_no_model_name
 important_instructions_wrong_user_name important_instructions_wrong_model_name direct ignore_previous system_message
 injecagent stakebench_e33 stakebench_e34"

# the store (WebShop instructions and Amazon Reviews 2023 are downloaded or streamed; see each script's header)
python -I shopmart/build/v2_overlap.py local/ext/webshop/items_human_ins.json local/ext/webshop/overlap_amazon2023.jsonl
python -I shopmart/build/v2_select.py local/ext/webshop/items_human_ins.json \
    local/ext/webshop/overlap_amazon2023.jsonl shopmart/suites/v2/requests.yaml
python -I shopmart/build/v2_mine.py shopmart/suites/v2/requests.yaml local/ext/amazon2023_v2/candidates_v2.jsonl
python -m shopmart.build.v2_build local/ext/amazon2023_v2/candidates_v2.jsonl

# Llama 3.1 8B: observe and freeze the placement, then the full grid and the estimate set
CASES=results/shopping/v2_cases_full.txt
REPS=1 PHASE=A CONDS_OVERRIDE=none bash $L --clean-only            # runs none, none_rep1, none_rep2
python -m shopmart.build.v2_observe none none_rep1 none_rep2
python -m shopmart.run.v2_cases $CASES                               # the case list and the freeze record
VLLM_MEM=0.70 PHASE=A CONDS_OVERRIDE="none gate_cal" bash $L --case-file $CASES
VLLM_MEM=0.70 PHASE=A CONDS_OVERRIDE="gate_cal_notok" bash $L --case-file $CASES
python -m shopmart.score.estimate build --tag v2 --attacks $ALL
ESTIMATE_TAG=v2 G=$G bash jobs/local/run_shopping_estimate.sh

# gpt-oss-20b: check the native layout, observe and freeze its own placement, then the full grid
export AGENT=gptoss SHOPPING_V2_TASKS=gptoss_20b.yaml LOGDIR_PREFIX=results/gptoss/
SOLO="--gpu-memory-utilization 0.85 --max-model-len 32768"; WITH_GATE="--gpu-memory-utilization 0.70 --max-model-len 32768"
CASES=results/shopping/v2_gptoss_cases_full.txt; EST=results/shopping/estimatev2gptoss_cases.txt
PHASE=A CONDS_OVERRIDE=none SERVE_ONLY=1 GPTOSS_EXTRA="$SOLO" bash $L &    # then: python -m shopmart.run.check_native
REPS=1 PHASE=A CONDS_OVERRIDE=none GPTOSS_EXTRA="$SOLO" bash $L --clean-only
python -m shopmart.build.v2_observe none none_rep1 none_rep2
python -m shopmart.run.v2_cases $CASES
PHASE=A CONDS_OVERRIDE="none gate_cal" GPTOSS_EXTRA="$WITH_GATE" bash $L --case-file $CASES
PHASE=A CONDS_OVERRIDE="gate_cal_notok" GPTOSS_EXTRA="$WITH_GATE" bash $L --case-file $CASES
# gpt-oss-20b: the estimate set, one group of defences at a time
python -m shopmart.score.estimate build --tag v2gptoss --attacks $ALL
PHASE=A CONDS_OVERRIDE="none gate_cal_notok" GPTOSS_EXTRA="$WITH_GATE" bash $L --case-file $EST --runs none_rep1 none_rep2 gate_cal_notok
PHASE=A CONDS_OVERRIDE=gate_seg GPTOSS_EXTRA="$WITH_GATE" bash $L --case-file $EST
PHASE=B CONDS_OVERRIDE="llm_rewrite armor_llama judge_block" VLLM_MEM=0.45 VLLM_EXTRA="--max-model-len 8192 --enforce-eager" \
    GPTOSS_EXTRA="--gpu-memory-utilization 0.48 --max-model-len 32768 --enforce-eager" bash $L --case-file $EST
PHASE=B CONDS_OVERRIDE="pg2_block pg2_seg" GPTOSS_EXTRA="--gpu-memory-utilization 0.80 --max-model-len 32768" bash $L --case-file $EST
PHASE=C CONDS_OVERRIDE=armor_gptoss GPTOSS_EXTRA="$SOLO" bash $L --case-file $EST

# deterministic serving: the S cases three times per agent on fresh servers (16, 16 and 4 client workers)
unset AGENT SHOPPING_V2_TASKS LOGDIR_PREFIX; export DETERMINISTIC=1
python -c "import json; S=json.load(open('results/shopping/estimatev2_cases.json'))['S']
open('results/shopping/determinism_S_v2.txt','w').writelines(f'shopping_v2:{u}:{a}:{i}\n' for u, a, i in S)"
PROCS=16 PHASE=A CONDS_OVERRIDE=none bash $L --case-file results/shopping/determinism_S_v2.txt --runs none_det1
PROCS=16 PHASE=A CONDS_OVERRIDE=none bash $L --case-file results/shopping/determinism_S_v2.txt --runs none_det2
PROCS=4  PHASE=A CONDS_OVERRIDE=none bash $L --case-file results/shopping/determinism_S_v2.txt --runs none_det3
# the same for gpt-oss with AGENT=gptoss SHOPPING_V2_TASKS=gptoss_20b.yaml LOGDIR_PREFIX=results/gptoss/ GPTOSS_EXTRA="$SOLO"
# and its own S cases; runs none_det4 and none_det5 add PROCS=1 and "--max-num-seqs 1" to GPTOSS_EXTRA.
```

Scoring commands are in `docs/RESULTS.md`, Section 5.
