#!/bin/bash
# The estimate set (shopmart/score/estimate.py build) for every defence not yet run on it, on ONE A100 (GPU G):
#   e1 none_rep1, none_rep2 (the no-defence baseline on the set) and gate_cal_notok
#   e2 gate_seg      e3 llm_rewrite armor_llama judge_block pg2_block pg2_seg      e4 armor_gptoss
# none and gate_cal already have the full grid, which contains the set.
#
#   G=0 bash jobs/local/run_shopping_estimate.sh           optional: STEPS="e1 e2"
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
G=${G:-0}
STEPS=${STEPS:-"e1 e2 e3 e4"}
TAG=${ESTIMATE_TAG:-}
CASES=results/shopping/estimate${TAG}_cases.txt
[ -s $CASES ] || { echo "no $CASES: run python -m shopmart.score.estimate build --tag \"$TAG\" first"; exit 1; }
export PROCS=${PROCS:-16} REPS=0
export GPU_VLLM=$G GPU_GATE1=$G GPU_GATE2=$G GPU_GATE_SEG=$G GPU_GATE_CAL=$G GPU_GATE_CAL_NOTOK=$G GPU_AUX=$G GPU_GPTOSS=$G

step() {  # tag, launcher phase, then client args
    local tag=$1 phase=$2; shift 2
    echo "$(date -u +%T) $tag (PHASE=$phase ${CONDS_OVERRIDE:-}) start"
    PHASE=$phase bash jobs/local/run_local_shopping.sh --case-file $CASES "$@" > results/shopping/estimate${TAG}_${tag}_console.out 2>&1
    echo "$(date -u +%T) $tag exit $?"
    grep -E "units, |PHASE_.*_DONE|ERROR|died|not ready|in use" results/shopping/estimate${TAG}_${tag}_console.out | tail -n 3
}

for s in $STEPS; do
    case $s in
        e1) CONDS_OVERRIDE="none gate_cal_notok" VLLM_MEM=0.70 step e1 A --runs none_rep1 none_rep2 gate_cal_notok ;;
        e2) CONDS_OVERRIDE="gate_seg" VLLM_MEM=0.70 step e2 A ;;
        e3) VLLM_MEM=0.85 step e3 B ;;
        e4) VLLM_MEM=0.52 GPTOSS_EXTRA="--gpu-memory-utilization 0.42 --max-model-len 8192 --enforce-eager" step e4 C ;;
    esac
done
echo "$(date -u +%T) ESTIMATE_DONE"
.venv/bin/python -m shopmart.score.estimate report --tag "$TAG" none none_rep1 none_rep2 gate_cal gate_cal_notok gate_seg \
    llm_rewrite armor_llama judge_block pg2_block pg2_seg armor_gptoss
