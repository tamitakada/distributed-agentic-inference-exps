#!/usr/bin/env bash
# Sweep every (model, KV-cache dtype) pair at one TP degree:
# start the server -> sweep prompt lengths -> stop the server. Then plot everything.
#
#   SIF=/path/vllm-0.34.0.sif TP=2 ./run_sweep.sh /models/Llama-3.1-8B /models/Qwen3-32B
#
# How far the sweep goes ("OOM"): the server starts with MAX_MODEL_LEN (empty = the
# model's default context). If vLLM refuses to start because one sequence of that
# length won't fit in the KV pool, it logs the largest length that would fit. The
# script restarts with that length, so the last sweep point sits at the KV pool limit.
#
# Resuming: rerun the same command with the same OUT. Finished configs (those with a
# .meta.json) are skipped; an unfinished one restarts its server and skips the prompt
# lengths already in its CSV. FORCE=1 redoes everything.
# To sweep past the model's trained context (to really hit the KV pool limit), set
#   VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 MAX_MODEL_LEN=<something huge, e.g. 4194304>
# serve.sh forwards VLLM_ALLOW_LONG_MAX_MODEL_LEN into the container.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

export SIF=${SIF:?set SIF=/path/to/vllm.sif}
TP=${TP:-1}
KV_DTYPES=(${KV_DTYPES:-auto fp8_e4m3 fp8_e5m2})
export PORT=${PORT:-8000}
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
export LEASE_S=${LEASE_S:-5}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-1800}
OUT=$(mkdir -p "${OUT:-results}" && cd "${OUT:-results}" && pwd)
SWEEP_ARGS=${SWEEP_ARGS:-}             # e.g. "--start 1024 --factor 1.5"
MODELS=("$@")
[[ ${#MODELS[@]} -gt 0 ]] || { echo "usage: $0 MODEL [MODEL ...]   (HF repo id or local dir)"; exit 1; }

# Hugging Face cache: same lookup order as huggingface_hub.
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}

# HF repo id -> its snapshot dir in the cache (used only to read config.json).
resolve_snapshot() {
  local d="$HF_HUB_CACHE/models--${1//\//--}" rev
  [[ -d "$d/snapshots" ]] || return 1
  rev=$(cat "$d/refs/main" 2>/dev/null)
  if [[ -n "$rev" && -d "$d/snapshots/$rev" ]]; then echo "$d/snapshots/$rev"
  else ls -td "$d"/snapshots/*/ 2>/dev/null | head -1 | sed 's:/$::'; fi
}

# Positions past max_position_embeddings index outside vLLM's rotary-embedding
# table, so the request fails with a 500 even though the KV cache has room. When
# sweeping past the native context, raise max_position_embeddings to match
# max_model_len. Model outputs past the trained length are meaningless, but the
# KV cache size doesn't depend on them.
pos_override() {  # cfgdir mml -> JSON for --hf-overrides, or nothing
  local cfg="$1/config.json" n=$2 native
  [[ -n "$n" && "${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-0}" == 1 ]] || return 0
  native=$(grep -oP '"max_position_embeddings"\s*:\s*\K[0-9]+' "$cfg" | head -1)
  [[ -n "$native" && "$n" -le "$native" ]] && return 0
  if grep -q '"text_config"' "$cfg"; then
    printf '{"text_config":{"max_position_embeddings":%s}}' "$n"
  else
    printf '{"max_position_embeddings":%s}' "$n"
  fi
}

# Bind the scripts, the output dir and the HF cache (plus any local model dirs).
binds="$HERE,$OUT"
[[ -d "$HF_HUB_CACHE" ]] && binds+=",$(realpath "$HF_HUB_CACHE")"
[[ -d "$HF_HUB_CACHE" && "$(realpath "$HF_HUB_CACHE")" != "$HF_HUB_CACHE" ]] && binds+=",$HF_HUB_CACHE"
for m in "${MODELS[@]}"; do [[ -d "$m" ]] && binds+=",$(dirname "$(realpath "$m")")"; done
export BINDS=$binds

apptainer exec "$SIF" python3 -c "import nixl" 2>/dev/null || {
  echo "ERROR: the 'nixl' package isn't in $SIF; it's needed to hold the KV blocks after prefill."
  echo "       Add it to the image (pip install nixl) or put it on PYTHONPATH from a bind mount."
  exit 1; }

SERVER_PID=
start_server() {  # model dtype mml log
  setsid "$HERE/serve.sh" "$1" "$TP" "$2" "$3" >"$4" 2>&1 &
  SERVER_PID=$!
  for ((t = 0; t < STARTUP_TIMEOUT; t += 5)); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || return 1
    sleep 5
  done
  return 1
}
stop_server() {
  [[ -n "$SERVER_PID" ]] || return
  kill -TERM -- -"$SERVER_PID" 2>/dev/null
  for _ in $(seq 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
  kill -KILL -- -"$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=
  sleep 5   # let the GPU memory drain
}
trap 'stop_server; exit 130' INT TERM HUP

# A server left over from a run that was killed hard (kill -9, node reboot) would still
# hold the port and the GPUs.
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "ERROR: something is already serving on port $PORT (a leftover vLLM server?)."
  echo "       Stop it first, e.g.: pkill -f 'vllm serve'   (or use another PORT=...)"
  exit 1
fi

for model in "${MODELS[@]}"; do
  if [[ -d "$model" ]]; then             # local model dir
    model=$(realpath "$model"); cfgdir=$model; name=$(basename "$model")
  else                                   # HF repo id, served straight from the cache
    cfgdir=$(resolve_snapshot "$model") || {
      echo "=== $model: not found in $HF_HUB_CACHE, skipping"; continue; }
    name=${model//\//--}
  fi
  for dt in "${KV_DTYPES[@]}"; do
    tag="${name}__tp${TP}__${dt}"; log="$OUT/$tag.server.log"
    # A .meta.json is written only when a sweep finishes, so it marks a finished config.
    if [[ "${FORCE:-0}" != 1 && -f "$OUT/$tag.meta.json" ]]; then
      echo "=== $tag: already finished, skipping (FORCE=1 to redo)"; continue
    fi
    [[ "${FORCE:-0}" == 1 ]] && rm -f "$OUT/$tag.csv" "$OUT/$tag.meta.json"
    [[ -f "$OUT/$tag.server.log" ]] && mv "$OUT/$tag.server.log" "$OUT/$tag.server.log.prev"
    echo "=== $tag ==="
    mml=$MAX_MODEL_LEN; up=0
    for attempt in 1 2 3; do
      HF_OVERRIDES=$(pos_override "$cfgdir" "$mml"); export HF_OVERRIDES
      [[ -n "$HF_OVERRIDES" ]] && echo "  --hf-overrides $HF_OVERRIDES"
      if start_server "$model" "$dt" "$mml" "$log"; then up=1; break; fi
      stop_server
      est=$(grep -oP 'maximum model length is \K[0-9]+' "$log" | tail -1)
      if [[ -n "$est" && "$est" != "$mml" ]]; then
        echo "  KV pool can't hold max_model_len=${mml:-default}; vLLM estimates $est fits. Retrying."
        mml=$est
      else
        break
      fi
    done
    if [[ $up -ne 1 ]]; then
      echo "  server failed to start; see $log (last lines below)"; tail -5 "$log"; continue
    fi
    # shellcheck disable=SC2086
    apptainer exec --bind "$BINDS" "$SIF" python3 "$HERE/kv_sweep.py" \
      --url "http://127.0.0.1:$PORT" --server-log "$log" --model-dir "$cfgdir" --name "$name" \
      --tp "$TP" --kv-dtype "$dt" --out "$OUT/$tag.csv" --resume $SWEEP_ARGS
    stop_server
  done
done

python3 "$HERE/plot_kv.py" "$OUT"/*.csv -o "$OUT/kv_scaling.png" 2>/dev/null \
  || apptainer exec --bind "$BINDS" "$SIF" python3 "$HERE/plot_kv.py" "$OUT"/*.csv -o "$OUT/kv_scaling.png" \
  || echo "plotting failed (needs matplotlib); CSVs are in $OUT"
