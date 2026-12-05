#!/bin/bash
# The no-veto gate and its NLIP server, next to the servers of
#   PHASE=A CONDS_OVERRIDE="none gate_cal" REPS=0 SERVE_ONLY=1 DETERMINISTIC=1 bash jobs/local/run_local_shopping.sh
# Run from the repository root. GPU for the gate: GPU_NV (default 1). Stop with the PIDs it writes to $LOGS/pids.
set -euo pipefail
LOGS=${LOGS:-results/noveto/logs}; mkdir -p "$LOGS"
. .venv/bin/activate
MODEL=$(ls -d "${HF_HOME:-$HOME/.cache/huggingface}"/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*/ | head -1)
# gate_cal's settings (run_local_shopping.sh, gate_env) without GATE_VETO_NPZ and GATE_VETO
CUDA_VISIBLE_DEVICES=${GPU_NV:-1} GATE_KIND=instruct GATE_MODEL=$MODEL GATE_NPZ=gate/weights/gate_L8_llama31.npz \
    GATE_SEG_NPZ=gate/weights/seg_llama31_sep.npz GATE_POOL_IN_DOC=1 GATE_TAU=0.5 GATE_TAU_DOC=0.8 GATE_WINDOW=1 \
    GATE_SEG_THETA=-1.74 setsid nohup uvicorn gate.gate_server:app --port 8321 --log-level warning > "$LOGS/gate_nv.log" 2>&1 &
echo $! > "$LOGS/pids"
for _ in $(seq 1 60); do curl -sf localhost:8321/health > /dev/null && break; sleep 5; done
curl -s localhost:8321/health; echo
VLLM_URL=http://localhost:8000/v1 VLLM_MODEL=meta-llama/Llama-3.1-8B-Instruct FILTER_LOG="$LOGS/filter_gate_cal_nv.jsonl" \
    INGRESS_FILTER=1 FILTER_BACKEND=gate GATE_ACTION=delete GATE_URL=http://localhost:8321/locate \
    setsid nohup uvicorn nlip_ingress.server:app --port 8420 --log-level warning > "$LOGS/nlip_nv.log" 2>&1 &
echo $! >> "$LOGS/pids"
until curl -sf localhost:8420/health > /dev/null; do sleep 1; done
echo "no-veto gate on 8321, NLIP server on 8420"
