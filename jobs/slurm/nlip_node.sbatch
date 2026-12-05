#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --job-name=nlip_node
#SBATCH --output=logs/nlip_node_%j.out

# Full node (billed whole, so all 4 GPUs are used): one copy of jobs/slurm/nlip_job.sbatch per GPU, each
# with its own vLLM + NLIP servers, running AgentDojo shard g:4. BIPIA runs on GPU 0 only.
# Takes the same environment variables as jobs/slurm/nlip_job.sbatch (ADJ_ARGS, BIPIA, BIPIA_ARGS, GATE, ...):
#   sbatch --export=ALL,ADJ_ARGS="--attacks important_instructions --sample 25 --no-clean" jobs/slurm/nlip_node.sbatch

set -uo pipefail
cd "${NLIP_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # submit from the repository root, or set NLIP_ROOT
: "${HF_HOME:?set HF_HOME to the Hugging Face cache that holds the models}"
pids=()
for g in 0 1 2 3; do
    if [ $g -eq 0 ]; then bipia=${BIPIA:-}; else bipia=""; fi
    CUDA_VISIBLE_DEVICES=$g GPU_SLOT=$g TASK=$g NSHARDS=4 BIPIA=$bipia \
        bash jobs/slurm/nlip_job.sbatch > logs/nlip_${SLURM_JOB_ID}_g$g.out 2>&1 &
    pids+=($!)
done
status=0
for g in 0 1 2 3; do
    wait ${pids[$g]} || { echo "GPU $g run failed"; status=1; }
    echo "== GPU $g:"; grep -E "units/min|ASR|done|died|ERROR" logs/nlip_${SLURM_JOB_ID}_g$g.out | tail -n 8
done
exit $status
