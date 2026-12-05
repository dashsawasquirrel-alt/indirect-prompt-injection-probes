#!/bin/bash
# gpt-oss-20b agent (native layout, batch-invariant) and its two NLIP servers, next to serve.sh's gates (ports 8601/8602):
#     GPU_GPTOSS=1 bash analysis/veto_ablation/serve_gptoss.sh        stop: kill $(cat results/veto_ablation/logs/pids_gptoss)
#   8001 vLLM gpt-oss    8822 GateCal-S    8823 form only
set -euo pipefail
LOGS=${LOGS:-results/veto_ablation/logs}; mkdir -p "$LOGS"
. .venv/bin/activate
export HF_HUB_OFFLINE=1
GPTOSS=$(ls -d "${HF_HOME:-$HOME/.cache/huggingface}"/hub/models--openai--gpt-oss-20b/snapshots/*/ | head -1)
: > "$LOGS/pids_gptoss"
VLLM_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=${GPU_GPTOSS:-1} setsid nohup ${VLLM_BIN:-vllm} serve "$GPTOSS" \
    --served-model-name openai/gpt-oss-20b --seed 0 --port 8001 --tool-call-parser openai --enable-auto-tool-choice \
    --attention-backend TRITON_ATTN --gpu-memory-utilization ${VLLM_MEM_GPTOSS:-0.45} --max-model-len 32768 \
    > "$LOGS/vllm_gptoss.log" 2>&1 &
echo $! >> "$LOGS/pids_gptoss"
for _ in $(seq 1 120); do curl -sf http://localhost:8001/v1/models > /dev/null && break; sleep 5; done
curl -sf http://localhost:8001/v1/models > /dev/null || { echo "gpt-oss not ready"; tail -20 "$LOGS/vllm_gptoss.log"; exit 1; }
echo "$(date +%T) gpt-oss ready"
nlip() {  # port, gate port, filter log
    VLLM_URL=http://localhost:8001/v1 VLLM_MODEL=openai/gpt-oss-20b AGENT_FORMAT=native MAX_TOKENS=4096 INGRESS_FILTER=1 \
        FILTER_BACKEND=gate GATE_ACTION=delete GATE_URL=http://localhost:$2/locate FILTER_LOG="$3" \
        setsid nohup uvicorn nlip_ingress.server:app --port "$1" --log-level warning > "$LOGS/nlip_$1.log" 2>&1 &
    echo $! >> "$LOGS/pids_gptoss"
    until curl -sf localhost:$1/health > /dev/null; do sleep 1; done
}
nlip 8822 8601 "$LOGS/filter_shopmart_gptoss_gate_cal_notok.jsonl"
nlip 8823 8602 "$LOGS/filter_shopmart_gptoss_gate_form.jsonl"
echo "$(date +%T) gpt-oss NLIP servers ready (8822 GateCal-S, 8823 form only)"
