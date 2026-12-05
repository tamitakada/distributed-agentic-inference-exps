#!/bin/bash
#SBATCH --job-name=vllm-energy
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
##SBATCH --partition=CHANGE_ME
##SBATCH --exclusive            # recommended: avoids other jobs heating/sharing the node
#
# Usage (submit from this directory):
#   SIF=/path/vllm.sif MODEL=meta-llama/Llama-3.1-8B-Instruct sbatch run.sbatch [extra bench.py args]
# e.g.
#   SIF=... MODEL=... sbatch run.sbatch --experiments decode --decode-steps 128

set -euo pipefail

SIF=${SIF:?set SIF=/path/to/vllm.sif}
MODEL=${MODEL:?set MODEL=<hf id or local path>}
# Directory holding bench.py. sbatch starts jobs in the submit dir, so $PWD works for both
# batch and interactive use; set HERE yourself to override.
HERE=${HERE:-$PWD}
OUT=${OUT:-$HERE/results/$(basename "$MODEL")-${SLURM_JOB_ID:-local}}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}   # point at scratch if $HOME is small
mkdir -p "$OUT" "$HF_HOME"

BINDS="$HERE,$HF_HOME,$OUT"
[ -e "$MODEL" ] && BINDS="$BINDS,$(realpath "$MODEL")"
[ -n "${EXTRA_BINDS:-}" ] && BINDS="$BINDS,$EXTRA_BINDS"

# Record GPU state (clocks, power limit) alongside the results.
nvidia-smi -q -d POWER,CLOCK,PERFORMANCE > "$OUT/nvidia-smi.txt" || true

# HF_TOKEN etc. pass through from the host environment.
# PYTHONNOUSERSITE stops ~/.local packages from shadowing the container's.
apptainer exec --nv \
  --bind "$BINDS" \
  --env PYTHONNOUSERSITE=1,HF_HOME="$HF_HOME" \
  "$SIF" \
  python3 "$HERE/bench.py" --model "$MODEL" --out "$OUT" "$@"

echo "results in $OUT"
