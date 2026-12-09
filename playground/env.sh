export VLLM_ARGS='--hf-overrides {"max_position_embeddings":262144}'
export VLLM_TRACE=1
export MAX_MODEL_LEN=262144
export MODEL="Qwen/Qwen2.5-7B-Instruct"
export SIF=../../vllm.sif

# instant | continuous | on_demand
export KV_TRANSFER_MODE=continuous

# Bps unidirectional
export KV_LINK_BANDWIDTH=1e9
export KV_LINK_LATENCY=0.05

export KV_DISK=1
export KV_CPU_BYTES=$((128 * 2**30)) 
export KV_POOL_BYTES=1e12
