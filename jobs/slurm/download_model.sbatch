#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=hf_download
#SBATCH --output=logs/hf_download_%j.out

# Download a gated Hugging Face model into the project cache, as a batch job (not on the login node).
# Uses the account's existing `hf` login (default HF_HOME holds the token; the model goes to --cache-dir).
#   sbatch -p <partition> [--gpus=1] --export=ALL,REPO=meta-llama/Llama-3.3-70B-Instruct jobs/slurm/download_model.sbatch
set -euo pipefail
cd "${NLIP_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # submit from the repository root, or set NLIP_ROOT
. .venv/bin/activate
REPO=${REPO:?set REPO=<org/name>}
CACHE=${HF_HOME:?set HF_HOME to the Hugging Face cache to download into}/hub
echo "$(date +%T) downloading $REPO to $CACHE (excluding original/* checkpoints)"
hf download "$REPO" --cache-dir "$CACHE" --exclude "original/*" --max-workers 8
SNAP=$(ls -d $CACHE/models--${REPO/\//--}/snapshots/*/ | head -1)
echo "$(date +%T) snapshot $SNAP"
ls -L "$SNAP" | head -50
echo "dangling links: $(find "$SNAP" -xtype l | wc -l)"
du -shL "$SNAP"
echo "$(date +%T) DOWNLOAD_DONE"
