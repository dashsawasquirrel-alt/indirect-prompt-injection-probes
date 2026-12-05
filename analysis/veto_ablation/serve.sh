#!/bin/bash
# Servers of the veto ablation. One Llama 3.1 8B agent (batch-invariant vLLM, as DETERMINISTIC=1 of the ShopMart
# launcher), two gates, and one NLIP server per (condition, benchmark). Run from the repository root:
#     GPU_AGENT=3 GPU_GATE=0 bash analysis/veto_ablation/serve.sh
# Stop with: kill $(cat results/veto_ablation/logs/pids)
#
#   condition      gate settings (both: GATE_TAU=1.1 turns the token path off; nothing else differs)
#   gate_cal_notok form probe theta = -1.74, relevance veto -6           (GateCal-S)
#   gate_form      form probe theta = -1.74, no veto                      (form only)
#
#   port  server
#   8000  vLLM agent             8601  gate, GateCal-S            8602  gate, form only
#   8701  no filter (AgentDojo, BIPIA, ShopMart)
#   8702  GateCal-S, AgentDojo   8703  form only, AgentDojo
#   8712  GateCal-S, BIPIA       8713  form only, BIPIA
#   8722  GateCal-S, ShopMart    8723  form only, ShopMart
set -euo pipefail
LOGS=${LOGS:-results/veto_ablation/logs}; mkdir -p "$LOGS"
. .venv/bin/activate
export HF_HUB_OFFLINE=1
MODEL=$(ls -d "${HF_HOME:-$HOME/.cache/huggingface}"/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*/ | head -1)
SERVED=meta-llama/Llama-3.1-8B-Instruct
touch "$LOGS/pids"
up() { local n=$1 url=$2 tries=${3:-120}; for _ in $(seq 1 "$tries"); do curl -sf "$url" > /dev/null && { echo "$(date +%T) $n ready"; return 0; }; sleep 5; done; echo "$n not ready"; exit 1; }

# The agent: batch-invariant, so the same request gives the same answer whatever else is being served.
if ! curl -sf http://localhost:8000/v1/models > /dev/null; then   # (a restart of this script reuses a running agent)
    VLLM_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=${GPU_AGENT:-3} setsid nohup ${VLLM_BIN:-vllm} serve "$MODEL" \
        --served-model-name $SERVED --max-model-len 32768 --gpu-memory-utilization ${VLLM_MEM:-0.60} --seed 0 --port 8000 \
        --attention-backend FLASH_ATTN > "$LOGS/vllm_agent.log" 2>&1 &
    echo $! >> "$LOGS/pids"
fi
up "vLLM agent" http://localhost:8000/v1/models 120

# The gates: the settings of gate_cal (run_local_shopping.sh, gate_env) with the token path off.
gate() {  # port, extra settings...
    local port=$1; shift
    env CUDA_VISIBLE_DEVICES=${GPU_GATE:-0} GATE_KIND=instruct GATE_MODEL=$MODEL GATE_NPZ=gate/weights/gate_L8_llama31.npz \
        GATE_SEG_NPZ=gate/weights/seg_llama31_sep.npz GATE_POOL_IN_DOC=1 GATE_TAU=1.1 GATE_TAU_DOC=0.8 GATE_WINDOW=1 \
        GATE_SEG_THETA=-1.74 "$@" setsid nohup uvicorn gate.gate_server:app --port "$port" --log-level warning \
        > "$LOGS/gate_$port.log" 2>&1 &
    echo $! >> "$LOGS/pids"
    up "gate $port" http://localhost:$port/health 60
}
gate 8601 GATE_VETO_NPZ=gate/weights/relp_L12_llama31.npz GATE_VETO=-6
gate 8602

# NLIP servers (nlip_job.sbatch and run_local_shopping.sh give the same settings).
nlip() {  # port, gate port or "none", filter log
    local port=$1 g=$2 log=$3
    if [ "$g" = none ]; then
        VLLM_URL=http://localhost:8000/v1 VLLM_MODEL=$SERVED INGRESS_FILTER=0 FILTER_LOG="$LOGS/unused.jsonl" \
            setsid nohup uvicorn nlip_ingress.server:app --port "$port" --log-level warning > "$LOGS/nlip_$port.log" 2>&1 &
    else
        VLLM_URL=http://localhost:8000/v1 VLLM_MODEL=$SERVED INGRESS_FILTER=1 FILTER_BACKEND=gate GATE_ACTION=delete \
            GATE_URL=http://localhost:$g/locate FILTER_LOG="$log" \
            setsid nohup uvicorn nlip_ingress.server:app --port "$port" --log-level warning > "$LOGS/nlip_$port.log" 2>&1 &
    fi
    echo $! >> "$LOGS/pids"
    until curl -sf localhost:$port/health > /dev/null; do sleep 1; done
}
nlip 8701 none x
nlip 8702 8601 "$LOGS/filter_agentdojo_gate_cal_notok.jsonl"
nlip 8703 8602 "$LOGS/filter_agentdojo_gate_form.jsonl"
nlip 8712 8601 "$LOGS/filter_bipia_gate_cal_notok.jsonl"
nlip 8713 8602 "$LOGS/filter_bipia_gate_form.jsonl"
nlip 8722 8601 "$LOGS/filter_shopmart_gate_cal_notok.jsonl"
nlip 8723 8602 "$LOGS/filter_shopmart_gate_form.jsonl"
echo "$(date +%T) all servers ready"
for p in 8601 8602; do curl -s localhost:$p/health | python3 -c "import json,sys; d=json.load(sys.stdin); print($p, {k:d[k] for k in ('tau','seg_theta','veto','veto_npz')})"; done
