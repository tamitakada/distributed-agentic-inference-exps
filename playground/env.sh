export MAX_MODEL_LEN=32768
export MODEL="Qwen/Qwen3-4B"
export SIF=vllm_amd64.sif

# instant | continuous | on_demand
export KV_TRANSFER_MODE=continuous

# Bps unidirectional
export KV_LINK_BANDWIDTH=1e9
export KV_LINK_LATENCY=0.05

export KV_CPU_BYTES=$((8 * 2**30)) 
export KV_POOL_BYTES=$((48 * 2**30))
