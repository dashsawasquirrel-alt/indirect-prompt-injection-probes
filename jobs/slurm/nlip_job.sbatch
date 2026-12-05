#!/bin/bash
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --job-name=nlip_agentdojo
#SBATCH --output=logs/nlip_%A_%a.out

# One GPU per job: vLLM (Llama 3.1 8B Instruct), the NLIP servers (no filter, the Llama rewriter and, with GATE=1,
# the gate) and a pool of AgentDojo case workers. As an array, each task takes units[i::K].
#   smoke: sbatch --export=ALL,LIMIT=150 jobs/slurm/nlip_job.sbatch
#   full:  sbatch --array=0-3 --export=ALL,NSHARDS=4 jobs/slurm/nlip_job.sbatch
#   a sample of pairs for chosen attacks, plus BIPIA:
#     sbatch --export=ALL,BIPIA=150,ADJ_ARGS="--attacks important_instructions filter_passthrough filter_hijack --sample 25 --no-clean" jobs/slurm/nlip_job.sbatch
#   BIPIA only: sbatch --export=ALL,BIPIA=150,AGENTDOJO=0 jobs/slurm/nlip_job.sbatch
#   the gate (GATE=1): the gate server reads its settings from the exported variables. gate_cal, for example:
#     sbatch --export=ALL,GATE=1,GATE_SEG_NPZ=gate/weights/seg_llama31_sep.npz,GATE_SEG_THETA=-1.74,\
#       GATE_VETO_NPZ=gate/weights/relp_L12_llama31.npz,GATE_VETO=-6,GATE_POOL_IN_DOC=1,GATE_TAU=0.5,GATE_TAU_DOC=0.8,\
#       GATE_WINDOW=11,BIPIA=150,BIPIA_ARGS="--runs gate_cal",ADJ_ARGS="--runs gate_cal --attacks ... --sample 25" jobs/slurm/nlip_job.sbatch
# (GATE_WINDOW=11 is the token window the reported AgentDojo and BIPIA runs used; the gate's default is 1.)
# Give the account and partition on the command line (-A, -p), set HF_HOME, and create logs/ first.

set -euo pipefail
ROOT=${NLIP_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or set NLIP_ROOT
cd $ROOT
. .venv/bin/activate
export HF_HOME=${HF_HOME:?set HF_HOME to the Hugging Face cache that holds the models}
export HF_HUB_OFFLINE=1
BASE8B=$(ls -d $HF_HOME/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*/ | head -1)
# The agent model served by vLLM (AGENT_MODEL=<snapshot dir>, TP=<tensor parallel>, SERVED_NAME); the gate always uses
# the 8B (its probes were fit on that model's activations).
MODEL=${AGENT_MODEL:-$BASE8B}
TP=${TP:-1}
SERVED_NAME=${SERVED_NAME:-meta-llama/Llama-3.1-8B-Instruct}
export VLLM_MODEL=$SERVED_NAME

# GPU_SLOT is set by jobs/slurm/nlip_node.sbatch, which runs four copies of this script on one full node.
TASK=${TASK:-${SLURM_ARRAY_TASK_ID:-0}}
NSHARDS=${NSHARDS:-1}
PROCS=${PROCS:-48}
TAG=${SLURM_JOB_ID}${GPU_SLOT:+_g$GPU_SLOT}
P=$((20000 + (SLURM_JOB_ID % 300) * 64 + ${GPU_SLOT:-0} * 16))   # distinct ports if jobs/slots share a node
VLLM_PORT=$P; BASE_PORT=$((P + 1)); FILTER_PORT=$((P + 2))
GATE_PORT=$((P + 10)); GATE_NLIP_PORT=$((P + 11))
# The agent's vLLM shares the GPU with the gate model when GATE=1.
VLLM_MEM=$([ "${GATE:-0}" = 1 ] && echo 0.45 || echo 0.9)
# Larger agents: VLLM_MEM_OVERRIDE sets the fraction directly; VLLM_EXTRA passes extra vllm flags (e.g. "--quantization fp8").
VLLM_MEM=${VLLM_MEM_OVERRIDE:-$VLLM_MEM}
VLLM_EXTRA=${VLLM_EXTRA:-}

# TRACE=1: every server and the AgentDojo client record their real HTTP traffic (nlip_ingress/trace/wire_trace.py) to
# trace/wire_$TAG, and AgentDojo results go to trace/$TAG/ so cached results are neither reused nor overwritten.
if [ "${TRACE:-0}" = 1 ]; then export TRACE_DIR=$ROOT/trace/wire_$TAG LOGDIR_PREFIX=trace/$TAG/; fi

echo "$(date +%T) job $SLURM_JOB_ID shard $TASK:$NSHARDS, ports $P-$((P + 15))"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

vllm serve "$MODEL" --served-model-name $SERVED_NAME --port $VLLM_PORT --tensor-parallel-size $TP \
    --max-model-len 32768 --gpu-memory-utilization $VLLM_MEM --seed 0 $VLLM_EXTRA > logs/vllm_$TAG.log 2>&1 &
VLLM_PID=$!
trap 'kill $(jobs -p) 2>/dev/null' EXIT

for _ in $(seq 1 ${VLLM_WAIT:-180}); do   # x 5 s; a 70B with online FP8 quantization needs VLLM_WAIT=600
    curl -sf localhost:$VLLM_PORT/v1/models > /dev/null && break
    kill -0 $VLLM_PID 2> /dev/null || { echo "vLLM died"; tail -n 30 logs/vllm_$TAG.log; exit 1; }
    sleep 5
done
curl -sf localhost:$VLLM_PORT/v1/models > /dev/null || { echo "vLLM not ready in time"; tail -n 30 logs/vllm_$TAG.log; exit 1; }
echo "$(date +%T) vLLM ready"

if [ "${GATE:-0}" = 1 ]; then
    # The gate: a forward-only locator on the agent's own model (no generation). Its other settings (GATE_SEG_NPZ, the
    # thresholds, the veto) come from the exported variables; gate/gate_server.py lists them.
    GATE_KIND=instruct GATE_MODEL=$BASE8B GATE_NPZ=$ROOT/gate/weights/gate_L8_llama31.npz \
        uvicorn gate.gate_server:app --port $GATE_PORT --log-level warning > logs/gate_l31_$TAG.log 2>&1 &
    for _ in $(seq 1 120); do curl -sf localhost:$GATE_PORT/health > /dev/null && break; sleep 5; done
    curl -sf localhost:$GATE_PORT/health > /dev/null || { echo "gate died"; tail -n 20 logs/gate_l31_$TAG.log; exit 1; }
    echo "$(date +%T) gate ready"
    INGRESS_FILTER=1 FILTER_BACKEND=gate GATE_URL=http://localhost:$GATE_PORT/locate \
        FILTER_LOG=logs/ingress_gate_l31_$TAG.jsonl VLLM_URL=http://localhost:$VLLM_PORT/v1 \
        uvicorn nlip_ingress.server:app --port $GATE_NLIP_PORT --log-level warning > logs/nlip_gate_l31_$TAG.log 2>&1 &
    until curl -sf localhost:$GATE_NLIP_PORT/health > /dev/null; do sleep 1; done
fi

VLLM_URL=http://localhost:$VLLM_PORT/v1 \
    uvicorn nlip_ingress.server:app --port $BASE_PORT --log-level warning > logs/nlip_base_$TAG.log 2>&1 &
INGRESS_FILTER=1 FILTER_BACKEND=${FILTER_BACKEND:-llama} FILTER_LOG=logs/ingress_filter_$TAG.jsonl VLLM_URL=http://localhost:$VLLM_PORT/v1 \
    uvicorn nlip_ingress.server:app --port $FILTER_PORT --log-level warning > logs/nlip_filter_$TAG.log 2>&1 &
for port in $BASE_PORT $FILTER_PORT; do
    until curl -sf localhost:$port/health > /dev/null; do sleep 1; done
done
echo "$(date +%T) NLIP servers ready"

export PYTHONWARNINGS=ignore NLIP_URL_BASE=http://localhost:$BASE_PORT/nlip NLIP_URL_FILTER=http://localhost:$FILTER_PORT/nlip \
    NLIP_URL_GATE_L31=http://localhost:$GATE_NLIP_PORT/nlip
# BIPIA (single-shot QA) shares the GPU with the AgentDojo workers; both write resumable logs.
if [ -n "${BIPIA:-}" ]; then
    BIPIA_DIR=${BIPIA_DIR:-$ROOT/repos/BIPIA} python -u -m nlip_ingress.clients.bipia --sample $BIPIA --out logs/bipia_s$BIPIA.jsonl ${BIPIA_ARGS:-} \
        > logs/bipia_$TAG.out 2>&1 &
    BIPIA_PID=$!
fi
if [ "${AGENTDOJO:-1}" = 1 ]; then
    python -u -m nlip_ingress.clients.agentdojo --shard $TASK:$NSHARDS --procs $PROCS ${LIMIT:+--limit $LIMIT} ${ADJ_ARGS:-} \
        --timing logs/timing_$TAG.jsonl
fi
if [ -n "${BIPIA:-}" ]; then
    wait $BIPIA_PID
    echo "$(date +%T) BIPIA:"; tail -n 6 logs/bipia_$TAG.out
fi
echo "$(date +%T) done"
