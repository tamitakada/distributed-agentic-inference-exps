#!/usr/bin/env bash
# Launch a vLLM OpenAI server inside Apptainer, configured for KV-cache measurement.
#
# Usage: serve.sh MODEL_DIR [TP] [KV_CACHE_DTYPE] [MAX_MODEL_LEN]
#
# Why the NixlConnector: with max_tokens=1 a request finishes in the same engine
# step as its prefill, and vLLM frees its KV blocks before it publishes the
# kv_cache_usage metric, so you never see them. Running as a disaggregated-prefill
# "producer" makes vLLM hold the KV blocks after prefill (waiting for a decode peer
# that never comes) until a short lease expires. That turns the metric into a
# stable reading of the request's KV footprint, and no decode tokens are generated.
set -euo pipefail

MODEL=${1:?usage: serve.sh MODEL_DIR [TP] [KV_CACHE_DTYPE] [MAX_MODEL_LEN]}
TP=${2:-1}
KV_DTYPE=${3:-auto}
MML=${4:-}

SIF=${SIF:?set SIF=/path/to/vllm.sif}
PORT=${PORT:-8000}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
LEASE_S=${LEASE_S:-5}                 # how long prefilled KV blocks are held
NIXL_PORT=${NIXL_PORT:-5600}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
# Comma-separated host paths to bind: the model's dir if MODEL is a local path,
# otherwise the HF cache (MODEL is then a repo id like meta-llama/Llama-3.1-8B-Instruct).
if [[ -d "$MODEL" ]]; then DEFAULT_BINDS=$(dirname "$(realpath "$MODEL")")
else DEFAULT_BINDS=$(realpath "$HF_HUB_CACHE"); fi
BINDS=${BINDS:-$DEFAULT_BINDS}
EXTRA_SERVE_ARGS=${EXTRA_SERVE_ARGS:-}

KV_XFER=$(printf '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_connector_extra_config":{"kv_lease_duration":%s}}' "$LEASE_S")

args=(
  "$MODEL"
  --host 127.0.0.1 --port "$PORT"
  --tensor-parallel-size "$TP"
  --kv-cache-dtype "$KV_DTYPE"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --no-enable-prefix-caching          # every block a prompt touches is newly allocated
  --max-num-seqs 1
  --kv-transfer-config "$KV_XFER"
)
[[ -n "$MML" ]] && args+=(--max-model-len "$MML")
# Set by run_sweep.sh when sweeping past the model's native context: raises
# max_position_embeddings so the rotary-embedding table covers every position.
[[ -n "${HF_OVERRIDES:-}" ]] && args+=(--hf-overrides "$HF_OVERRIDES")
# shellcheck disable=SC2206
[[ -n "$EXTRA_SERVE_ARGS" ]] && args+=($EXTRA_SERVE_ARGS)

echo "[serve.sh] apptainer exec --nv $SIF vllm serve ${args[*]}" >&2
# VLLM_SSM_CONV_STATE_LAYOUT=DS: the NIXL connector requires this layout for hybrid
# models with Mamba/GDN layers (e.g. Qwen3.5+). Models without such layers ignore it.
exec apptainer exec --nv --bind "$BINDS" \
  --env "VLLM_SSM_CONV_STATE_LAYOUT=DS,VLLM_ALLOW_LONG_MAX_MODEL_LEN=${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-0},HF_HUB_CACHE=$HF_HUB_CACHE,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,VLLM_NIXL_SIDE_CHANNEL_PORT=$NIXL_PORT,UCX_NET_DEVICES=all" \
  "$SIF" vllm serve "${args[@]}"
