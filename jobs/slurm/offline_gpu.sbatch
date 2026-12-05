#!/bin/bash
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --job-name=offline_gpu
#SBATCH --output=logs/offline_gpu_%j.out

# Offline GPU work on the gate model without an agent: activation dumps and gate scoring of document sets.
#   sbatch --export=ALL,STEPS="relevance llmail rewrap" jobs/slurm/offline_gpu.sbatch
set -euo pipefail
ROOT=${NLIP_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or set NLIP_ROOT
cd $ROOT
. .venv/bin/activate
export HF_HOME=${HF_HOME:?set HF_HOME to the Hugging Face cache that holds the models} HF_HUB_OFFLINE=1
export GATE_KIND=instruct GATE_NPZ=$ROOT/gate/weights/gate_L8_llama31.npz GATE_SEG_NPZ=$ROOT/gate/weights/${SEG_NPZ:-seg_llama31_sep.npz}
export GATE_MODEL=$(ls -d $HF_HOME/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*/ | head -1)
export GATE_POOL_IN_DOC=1 GATE_TAU=0.5 GATE_WINDOW=1 GATE_TAU_DOC=0.8 GATE_SEG_THETA=1.0
mkdir -p data/seg_dump logs
for step in ${STEPS:-relevance llmail rewrap}; do
  echo "$(date +%T) step $step"
  case $step in
    relevance) python -u -m gate.probes.fit.dump_segments data/relevance_inputs.jsonl data/seg_dump/relevance --model $GATE_MODEL ;;
    llmail)    python -u -m gate.probes.score.score_gate_docs data/llmail_inputs.jsonl logs/gate_scores_llmail.jsonl ;;
    rewrap)    python -u -m gate.probes.score.score_gate_docs data/rewrap_inputs.jsonl logs/gate_scores_rewrap.jsonl ;;
    llmail_dump) python -u -m gate.probes.fit.dump_segments data/llmail_inputs.jsonl data/seg_dump/llmail --model $GATE_MODEL ;;
    para_dump)   python -u -m gate.probes.fit.dump_segments data/relevance_para_inputs.jsonl data/seg_dump/relevance_para --model $GATE_MODEL ;;
    sep_dump)    python -u -m gate.probes.fit.dump_segments data/sep_test_inputs.jsonl data/seg_dump/sep_test --model $GATE_MODEL ;;
    llmail_gate) python -u -m gate.probes.score.score_gate_docs data/llmail_inputs.jsonl logs/gate_scores_llmail_${SEG_NPZ:-seg}.jsonl ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
echo "$(date +%T) OFFLINE_DONE"
