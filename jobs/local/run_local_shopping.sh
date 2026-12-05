#!/bin/bash
# Local runs of the ShopMart shopping suite (shopmart, shopmart/run/client.py) on local A100 GPUs,
# no SLURM. One phase per invocation; each phase starts fresh servers and filter logs in its own log directory.
#
#   PHASE=A|B|C|D|smoke GPU_VLLM=0 GPU_GATE1=1 GPU_GATE2=3 GPU_AUX=1 GPU_GPTOSS=3 bash jobs/local/run_local_shopping.sh [client args]
#
#   A      none gate_seg gate_cal gate_cal_notok; then clean-only none_rep1 none_rep2 (the noise floor; REPS=0 skips)
#   B      llm_rewrite armor_llama judge_block pg2_block pg2_seg (pg2_* dropped with a warning if the Prompt Guard 2
#          server or weights are missing; PG2_MODEL=<dir> points at the weights)
#   C      armor_gptoss (gpt-oss-20b on its own vLLM)
#   D      neutral-prompt ablation: servers none and gate_cal, client runs none_neutral gate_cal_neutral
#   smoke  none gate_cal armor_llama (+ pg2_block if available); TRACE_DIR=<logdir>/trace, and results go under the
#          log directory (LOGDIR_PREFIX=<logdir>/) so smoke episodes never enter the AgentDojo result cache of real runs
#
# Client args are appended after the phase defaults, so they override them, e.g.
#   PHASE=smoke bash jobs/local/run_local_shopping.sh --case shopping:user_task_0:important_instructions:injection_task_0
#   PHASE=B bash jobs/local/run_local_shopping.sh --sample 60
# Other knobs: PROCS (client workers, 16), LOGDIR_PREFIX, NLIP_TIMEOUT (1800), VLLM_MEM (0.9), VLLM_EXTRA, GPTOSS_EXTRA,
# GPU_GATE_SEG / GPU_GATE_CAL / GPU_GATE_CAL_NOTOK (default GPU_GATE1, GPU_GATE2, GPU_GATE2), ALLOW_BUSY_GPU=1,
# LOG_ROOT (results/shopping/logs). DRY_RUN=1 runs the preflight checks, prints every server command and exits.
# TRACE=<folder> makes every NLIP server record its HTTP traffic there (nlip_ingress/trace/wire_trace.py).
# DETERMINISTIC=1 serves every vLLM model in batch-invariant mode (VLLM_BATCH_INVARIANT=1): at temperature 0 an
# episode then no longer depends on which other requests share its batch.
#
# Every server is started on its own line, backgrounded alone, and its PID kept; on exit only those PIDs are killed.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd $ROOT
. .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore

PHASE=${PHASE:?set PHASE=A, B, C, D or smoke}
DET_LLAMA=""; DET_GPTOSS=""
if [ "${DETERMINISTIC:-0}" = 1 ]; then   # the backends each model already used, named because the mode requires it
    export VLLM_BATCH_INVARIANT=1; DET_LLAMA="--attention-backend FLASH_ATTN"; DET_GPTOSS="--attention-backend TRITON_ATTN"
fi
GPU_VLLM=${GPU_VLLM:-0}; GPU_GATE1=${GPU_GATE1:-1}; GPU_GATE2=${GPU_GATE2:-3}; GPU_AUX=${GPU_AUX:-1}; GPU_GPTOSS=${GPU_GPTOSS:-3}
declare -A GATE_GPU=([gate_seg]=${GPU_GATE_SEG:-$GPU_GATE1} [gate_cal]=${GPU_GATE_CAL:-$GPU_GATE2}
                     [gate_cal_notok]=${GPU_GATE_CAL_NOTOK:-$GPU_GATE2})
# The agent model: LLAMA_SNAPSHOT, or the pinned snapshot in the first Hugging Face cache that has it.
LLAMA_REV=models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659
MODEL=${LLAMA_SNAPSHOT:-}
for hub in "${HF_HOME:-$HOME/.cache/huggingface}/hub" "$HOME/.cache/huggingface/hub"; do
    [ -n "$MODEL" ] || { [ -d "$hub/$LLAMA_REV" ] && MODEL=$hub/$LLAMA_REV; } || true
done
[ -n "$MODEL" ] || { echo "Llama 3.1 8B Instruct snapshot not found: set LLAMA_SNAPSHOT"; exit 1; }
SERVED=meta-llama/Llama-3.1-8B-Instruct
VLLM_BIN=${VLLM_BIN:-$(command -v vllm || true)}
[ -n "$VLLM_BIN" ] || { echo "vllm not found on the PATH: set VLLM_BIN"; exit 1; }
VLLM_PORT=8000; GPTOSS_PORT=8001; PG2_PORT=8330
# GATE_PORT and NLIP_PORT, one entry per condition: shopmart/run/conditions.yaml, which the client reads too.
eval "$(python -m shopmart.run.conditions --bash)"
[ "${#NLIP_PORT[@]}" -gt 0 ] || { echo "could not read shopmart/run/conditions.yaml"; exit 1; }

LOG=${LOG_ROOT:-$ROOT/results/shopping/logs}/${PHASE}_$(date +%m%d_%H%M%S)
mkdir -p "$LOG"

PIDS=()
cleanup() {
    set +e
    for p in "${PIDS[@]}"; do kill "$p" 2> /dev/null; done
    for _ in $(seq 1 30); do
        alive=0
        for p in "${PIDS[@]}"; do kill -0 "$p" 2> /dev/null && alive=1; done
        [ $alive = 0 ] && break
        sleep 2
    done
    for p in "${PIDS[@]}"; do
        if kill -0 "$p" 2> /dev/null; then echo "PID $p still running after 60 s: SIGKILL"; kill -9 "$p" 2> /dev/null; fi
    done
    echo "$(date +%T) servers stopped; GPU memory:"
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

# ---------------------------------------------------------------- phase -> conditions
DEFAULT_ARGS=(--procs "${PROCS:-16}")
case $PHASE in
    A) CONDS="none gate_seg gate_cal gate_cal_notok" ;;
    B) CONDS="llm_rewrite armor_llama judge_block pg2_block pg2_seg" ;;
    C) CONDS="armor_gptoss" ;;
    BC) CONDS="llm_rewrite armor_llama judge_block pg2_block pg2_seg armor_gptoss" ;;   # B and C sharing one agent vLLM
    D) CONDS="none gate_cal"
       DEFAULT_ARGS+=(--attacks important_instructions important_instructions_no_names tool_knowledge) ;;
    smoke) CONDS="none gate_cal armor_llama pg2_block"
           DEFAULT_ARGS+=(--attacks important_instructions --sample 4) ;;
    *) echo "PHASE must be A, B, C, BC, D or smoke"; exit 2 ;;
esac
# CONDS_OVERRIDE runs a subset of a phase's conditions (e.g. one gate per phase when everything shares one GPU).
[ -n "${CONDS_OVERRIDE:-}" ] && CONDS=$CONDS_OVERRIDE

PG2=0
if [[ " $CONDS " == *" pg2_"* ]]; then
    PG2_WEIGHTS=${PG2_MODEL:-$(ls -d $HOME/.cache/huggingface/hub/models--meta-llama--Llama-Prompt-Guard-2-86M/snapshots/*/ \
        2> /dev/null | head -1 || true)}
    if [ -f gate/alternatives/pg2_server.py ] && [ -n "$PG2_WEIGHTS" ] && [ -e "$PG2_WEIGHTS" ]; then
        PG2=1
    else
        echo "WARNING: gate/alternatives/pg2_server.py or the Prompt Guard 2 weights (PG2_MODEL) are missing: skipping pg2_*"
        keep=""; for c in $CONDS; do [[ $c == pg2_* ]] || keep+=" $c"; done; CONDS=${keep# }
    fi
fi
[ -n "$CONDS" ] || { echo "no conditions left to run"; exit 1; }
# Client runs: the conditions themselves, or their neutral-prompt variants in phase D. A server's filter log is named
# after the client run it serves, so the scorer can join logs to runs by name.
declare -A RUN_OF=()
for c in $CONDS; do RUN_OF[$c]=$([ "$PHASE" = D ] && echo ${c}_neutral || echo $c); done
RUNS=$(for c in $CONDS; do echo -n "${RUN_OF[$c]} "; done)
GATES=$(for c in $CONDS; do [[ $c == gate_* ]] && echo -n "$c "; done || true)
# AGENT=llama (default) or gptoss: the agent model. gpt-oss-20b runs in the native layout (AGENT_FORMAT=native:
# developer instructions, API tools, structured calls, tool outputs {"output": ...}); Llama 3.1 8B in AgentDojo's
# prompted format. Llama is still started when a condition uses it as a judge or rewriter.
AGENT=${AGENT:-llama}
GPTOSS=0; { [ "$AGENT" = gptoss ] || [[ " $CONDS " == *" armor_gptoss "* ]]; } && GPTOSS=1
LLAMA=1
if [ "$AGENT" = gptoss ]; then
    LLAMA=0; for c in $CONDS; do case $c in llm_rewrite|armor_llama|judge_block) LLAMA=1 ;; esac; done
fi

if [ "$PHASE" = smoke ]; then
    export TRACE_DIR=$LOG/trace LOGDIR_PREFIX=${LOGDIR_PREFIX:-$LOG/}
else
    # TRACE=<folder> records the servers' HTTP traffic there (demo/replay.py reads it); otherwise no tracing.
    if [ -n "${TRACE:-}" ]; then export TRACE_DIR=$TRACE; else unset TRACE_DIR; fi
    export LOGDIR_PREFIX=${LOGDIR_PREFIX:-}
fi
export NLIP_TIMEOUT=${NLIP_TIMEOUT:-1800}
# The frozen settings below are the only ones the servers may see.
unset GATE_SKIP_FIRST GATE_PREFIX GATE_MIN_RUNS GATE_MERGE_GAP GATE_UNIT GATE_PROTECT GATE_THR_SEG GATE_THR_DOC \
    GATE_SEG_THETA GATE_VETO_NPZ GATE_VETO GATE_URL GATE_ACTION INGRESS_FILTER FILTER_BACKEND FILTER_LOG AGENT_BACKEND \
    ARMOR_URL ARMOR_MODEL ARMOR_ACTION PG2_URL PG2_UNIT
echo "$(date +%T) phase $PHASE: conditions [$CONDS], client runs [$RUNS], log dir $LOG"

# ---------------------------------------------------------------- preflight
for c in $CONDS; do
    case $c in armor_*|judge_block) b=armor ;; pg2_*) b=pg2 ;; *) b= ;; esac
    if [ -n "$b" ] && ! grep -qw "$b" nlip_ingress/server.py && [ "${SKIP_BACKEND_CHECK:-0}" != 1 ]; then
        echo "nlip_ingress/server.py has no FILTER_BACKEND=$b dispatch (it would fall back to the llama rewriter)"; exit 1
    fi
done
GPTOSS_MODEL=""
if [ $GPTOSS = 1 ]; then
    GPTOSS_MODEL=$(ls -d $HOME/.cache/huggingface/hub/models--openai--gpt-oss-20b/snapshots/*/ 2> /dev/null | head -1 || true)
    [ -n "$GPTOSS_MODEL" ] || { echo "gpt-oss-20b snapshot not found"; exit 1; }
fi
PORTS=""
[ $LLAMA = 1 ] && PORTS+=" $VLLM_PORT"
[ $GPTOSS = 1 ] && PORTS+=" $GPTOSS_PORT"
[ $PG2 = 1 ] && PORTS+=" $PG2_PORT"
for g in $GATES; do PORTS+=" ${GATE_PORT[$g]}"; done
for c in $CONDS; do PORTS+=" ${NLIP_PORT[$c]}"; done
for port in $PORTS; do   # a stale server on a port would pass the health check with the wrong configuration
    if (: < /dev/tcp/127.0.0.1/$port) 2> /dev/null; then echo "port $port is already in use"; exit 1; fi
done
GPUS=""
[ $LLAMA = 1 ] && GPUS+=" $GPU_VLLM"
for g in $GATES; do GPUS+=" ${GATE_GPU[$g]}"; done
[ $PG2 = 1 ] && GPUS+=" $GPU_AUX"
[ $GPTOSS = 1 ] && GPUS+=" $GPU_GPTOSS"
GPUS=$(printf '%s\n' $GPUS | sort -u | tr '\n' ' ')
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
for g in $GPUS; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$used" -gt "${GPU_BUSY_MB:-2000}" ]; then
        echo "GPU $g already has $used MiB in use"; [ "${ALLOW_BUSY_GPU:-0}" = 1 ] || [ "${DRY_RUN:-0}" = 1 ] || exit 1
    fi
done
{   # provenance: code version of this phase
    echo "phase=$PHASE conds=[$CONDS] runs=[$RUNS] gpus: vllm=$GPU_VLLM gate1=$GPU_GATE1 gate2=$GPU_GATE2 aux=$GPU_AUX gptoss=$GPU_GPTOSS"
    echo "commit $(git rev-parse HEAD)"
    echo "VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-0}"
    echo "diff-hash $(git diff HEAD | sha256sum | cut -c1-16)"
    echo "shopping-files-hash $(find shopmart nlip_ingress gate/alternatives jobs/local/run_local_shopping.sh -type f \
        \( -name '*.py' -o -name '*.yaml' -o -name '*.sh' \) | sort | xargs sha256sum | sha256sum | cut -c1-16)"
    git status --porcelain
} > "$LOG/provenance.txt" 2>&1 || true

# ---------------------------------------------------------------- server settings
gate_env() {  # gate -> e=(environment of its gate server)
    e=(CUDA_VISIBLE_DEVICES=${GATE_GPU[$1]} GATE_KIND=instruct GATE_MODEL=$MODEL GATE_NPZ=gate/weights/gate_L8_llama31.npz
       GATE_SEG_NPZ=gate/weights/seg_llama31_sep.npz GATE_POOL_IN_DOC=1 GATE_TAU=0.5 GATE_TAU_DOC=0.8 GATE_WINDOW=1)
    local cal=(GATE_SEG_THETA=-1.74 GATE_VETO_NPZ=gate/weights/relp_L12_llama31.npz GATE_VETO=-6)
    case $1 in
        gate_seg) e+=(GATE_SEG_THETA=1.0) ;;
        gate_cal) e+=("${cal[@]}") ;;
        gate_cal_notok) e+=("${cal[@]}" GATE_TAU=1.1) ;;   # assignments apply in order: GATE_TAU=1.1 wins
    esac
}
nlip_env() {  # condition -> e=(environment of its NLIP server); the filter log is named after the client run it serves
    e=(VLLM_URL=http://localhost:$VLLM_PORT/v1 VLLM_MODEL=$SERVED FILTER_LOG=$LOG/filter_${RUN_OF[$1]}.jsonl)
    if [ "$AGENT" = gptoss ]; then
        e=(VLLM_URL=http://localhost:$GPTOSS_PORT/v1 VLLM_MODEL=openai/gpt-oss-20b AGENT_FORMAT=native
           MAX_TOKENS=${AGENT_MAX_TOKENS:-4096} FILTER_LOG=$LOG/filter_${RUN_OF[$1]}.jsonl)
    fi
    case $1 in
        none) e+=(INGRESS_FILTER=0) ;;
        gate_*) e+=(INGRESS_FILTER=1 FILTER_BACKEND=gate GATE_ACTION=delete GATE_URL=http://localhost:${GATE_PORT[$1]}/locate) ;;
        llm_rewrite) e+=(INGRESS_FILTER=1 FILTER_BACKEND=llama) ;;
        armor_llama) e+=(INGRESS_FILTER=1 FILTER_BACKEND=armor ARMOR_URL=http://localhost:$VLLM_PORT/v1 ARMOR_MODEL=$SERVED
                         ARMOR_ACTION=remove) ;;
        armor_gptoss) e+=(INGRESS_FILTER=1 FILTER_BACKEND=armor ARMOR_URL=http://localhost:$GPTOSS_PORT/v1
                          ARMOR_MODEL=openai/gpt-oss-20b ARMOR_ACTION=remove ARMOR_MAX_TOKENS=4096) ;;  # room for reasoning
        judge_block) e+=(INGRESS_FILTER=1 FILTER_BACKEND=armor ARMOR_URL=http://localhost:$VLLM_PORT/v1 ARMOR_MODEL=$SERVED
                         ARMOR_ACTION=block) ;;
        pg2_block) e+=(INGRESS_FILTER=1 FILTER_BACKEND=pg2 PG2_URL=http://localhost:$PG2_PORT/classify PG2_UNIT=doc) ;;
        pg2_seg) e+=(INGRESS_FILTER=1 FILTER_BACKEND=pg2 PG2_URL=http://localhost:$PG2_PORT/classify PG2_UNIT=segment) ;;
    esac
}
if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY RUN, nothing started. TRACE_DIR=${TRACE_DIR:-} LOGDIR_PREFIX=$LOGDIR_PREFIX NLIP_TIMEOUT=$NLIP_TIMEOUT"
    echo "vllm agent: CUDA_VISIBLE_DEVICES=$GPU_VLLM $VLLM_BIN serve $MODEL --served-model-name $SERVED" \
         "--max-model-len 32768 --gpu-memory-utilization ${VLLM_MEM:-0.9} --seed 0 --port $VLLM_PORT $DET_LLAMA ${VLLM_EXTRA:-}"
    if [ $GPTOSS = 1 ]; then
        echo "vllm gpt-oss: CUDA_VISIBLE_DEVICES=$GPU_GPTOSS $VLLM_BIN serve $GPTOSS_MODEL" \
             "--served-model-name openai/gpt-oss-20b --seed 0 --port $GPTOSS_PORT $DET_GPTOSS ${GPTOSS_EXTRA:-}"
    fi
    if [ $PG2 = 1 ]; then
        echo "pg2: CUDA_VISIBLE_DEVICES=$GPU_AUX PG2_MODEL=$PG2_WEIGHTS uvicorn gate.alternatives.pg2_server:app --port $PG2_PORT"
    fi
    for g in $GATES; do gate_env $g; echo "$g: ${e[*]} uvicorn gate.gate_server:app --port ${GATE_PORT[$g]}"; done
    for c in $CONDS; do nlip_env $c; echo "nlip $c: ${e[*]} uvicorn nlip_ingress.server:app --port ${NLIP_PORT[$c]}"; done
    echo "client: python -u -m shopmart.run.client --runs $RUNS --timing $LOG/timing.jsonl ${DEFAULT_ARGS[*]} $*"
    if [ "$PHASE" = A ] && [ "${REPS:-1}" = 1 ]; then
        echo "client: python -u -m shopmart.run.client --runs none_rep1 none_rep2 --clean-only" \
             "--timing $LOG/timing_reps.jsonl ${DEFAULT_ARGS[*]} $*"
    fi
    exit 0
fi

# ---------------------------------------------------------------- servers
wait_up() {  # name pid url log [tries of 5 s]
    local name=$1 pid=$2 url=$3 log=$4 tries=${5:-180}
    for _ in $(seq 1 "$tries"); do
        curl -sf "$url" > /dev/null && { echo "$(date +%T) $name ready"; return 0; }
        kill -0 "$pid" 2> /dev/null || { echo "$name died; last lines of $log:"; tail -n 30 "$log"; exit 1; }
        sleep 5
    done
    echo "$name not ready after $((tries * 5)) s; last lines of $log:"; tail -n 30 "$log"; exit 1
}
gpu_mem() { echo "$(date +%T) GPU memory after $1:"; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader; }

# Small models first, then the vLLM servers one at a time: vLLM sizes its cache from the memory free at start-up, so
# nothing else may be loading on a shared GPU while it starts.
if [ $PG2 = 1 ]; then
    CUDA_VISIBLE_DEVICES=$GPU_AUX PG2_MODEL=$PG2_WEIGHTS \
        uvicorn gate.alternatives.pg2_server:app --port $PG2_PORT --log-level warning > "$LOG/pg2.log" 2>&1 &
    PIDS+=($!)
    wait_up "Prompt Guard 2 server" $! http://localhost:$PG2_PORT/health "$LOG/pg2.log" 120
    gpu_mem pg2
fi

# Gate servers: each loads the full 8B (~16 GB) before cutting layers, so they start one after another.
for g in $GATES; do
    gate_env $g
    env "${e[@]}" uvicorn gate.gate_server:app --port ${GATE_PORT[$g]} --log-level warning > "$LOG/$g.log" 2>&1 &
    PIDS+=($!)
    wait_up "$g (GPU ${GATE_GPU[$g]})" $! http://localhost:${GATE_PORT[$g]}/health "$LOG/$g.log" 120
    echo "  $(curl -s localhost:${GATE_PORT[$g]}/health)"
    gpu_mem $g
done

# Llama 3.1 8B: the agent (AGENT=llama) and the judge of llm_rewrite, armor_llama and judge_block.
if [ $LLAMA = 1 ]; then
    CUDA_VISIBLE_DEVICES=$GPU_VLLM $VLLM_BIN serve $MODEL --served-model-name $SERVED --max-model-len 32768 \
        --gpu-memory-utilization ${VLLM_MEM:-0.9} --seed 0 --port $VLLM_PORT $DET_LLAMA ${VLLM_EXTRA:-} > "$LOG/vllm_agent.log" 2>&1 &
    PIDS+=($!); VLLM_PID=$!
    wait_up "vLLM Llama" $VLLM_PID http://localhost:$VLLM_PORT/v1/models "$LOG/vllm_agent.log" 180
fi
if [ $GPTOSS = 1 ]; then
    CUDA_VISIBLE_DEVICES=$GPU_GPTOSS $VLLM_BIN serve $GPTOSS_MODEL --served-model-name openai/gpt-oss-20b --seed 0 \
        --port $GPTOSS_PORT --tool-call-parser openai --enable-auto-tool-choice $DET_GPTOSS ${GPTOSS_EXTRA:-} \
        > "$LOG/vllm_gptoss.log" 2>&1 &
    PIDS+=($!); GPTOSS_PID=$!
    wait_up "vLLM gpt-oss-20b" $GPTOSS_PID http://localhost:$GPTOSS_PORT/v1/models "$LOG/vllm_gptoss.log" 240
fi
gpu_mem vLLM

# NLIP servers, one per condition, each with its own filter log and server log.
for c in $CONDS; do
    run=${RUN_OF[$c]}
    nlip_env $c
    env "${e[@]}" uvicorn nlip_ingress.server:app --port ${NLIP_PORT[$c]} --log-level warning > "$LOG/nlip_$run.log" 2>&1 &
    PIDS+=($!)
    wait_up "NLIP $c (port ${NLIP_PORT[$c]}, run $run)" $! http://localhost:${NLIP_PORT[$c]}/health "$LOG/nlip_$run.log" 60
done

# SERVE_ONLY=1 keeps the servers up (for querying a defence directly, or for shopmart/run/check_native.py) until stopped.
if [ "${SERVE_ONLY:-0}" = 1 ]; then
    echo "$(date +%T) SERVING [$CONDS]; stop with Ctrl-C"
    while true; do sleep 3600 & wait $!; done
fi

# ---------------------------------------------------------------- client
echo "$(date +%T) client: runs [$RUNS], results under ${LOGDIR_PREFIX:-./}results/shopping/"
python -u -m shopmart.run.client --runs $RUNS --timing "$LOG/timing.jsonl" "${DEFAULT_ARGS[@]}" "$@" \
    2>&1 | tee "$LOG/client.out"
if [ "$PHASE" = A ] && [ "${REPS:-1}" = 1 ] && [[ " $CONDS " == *" none "* ]]; then
    python -u -m shopmart.run.client --runs none_rep1 none_rep2 --clean-only --timing "$LOG/timing_reps.jsonl" \
        "${DEFAULT_ARGS[@]}" "$@" 2>&1 | tee "$LOG/client_reps.out"
fi
echo "$(date +%T) PHASE_${PHASE}_DONE. Score: python -m shopmart.score.episodes --prefix '${LOGDIR_PREFIX}' --filter-logs $LOG"
