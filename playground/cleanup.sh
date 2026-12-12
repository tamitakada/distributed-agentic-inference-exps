#!/usr/bin/env bash
# Stop everything this experiment started on this node, so the next ./launch_vllm.sh starts as on a fresh node.
# Usage: ./cleanup.sh
#
# What it does (only for YOUR processes on THIS node):
#   1. Stops vLLM servers and their engine/worker processes, gpu_sampler.py, trace_collector.py, replay.py and the
#      launch/run scripts: SIGTERM first, SIGKILL for anything still alive after STOP_TIMEOUT seconds.
#      Apptainer's own processes (runtime, squashfuse/fuse-overlayfs mounts) are left to exit by
#      themselves once the programs inside are gone, and only stopped if they do not.
#   2. Removes the shared-memory files vLLM/PyTorch/NCCL leave in /dev/shm, and the shared KV pool
#      (/dev/shm/$KV_POOL_NAME.*, default kvpool) unless KEEP_KV_POOL=1.
#   3. Waits until the memory of the devices the experiment used is released, and prints how much is
#      still in use: the devices recorded by launch_vllm.sh (logs/vllm_*.device), or the GPU/MIG UUIDs
#      in GPU_UUIDS if set. Other GPUs on the node (e.g. other users') are not looked at.
#   4. Removes the logs/vllm_*.pid and logs/vllm_*.device files.
# Results and logs are kept. Note: this also stops any other vLLM you run on this node.
set -uo pipefail

STOP_TIMEOUT=${STOP_TIMEOUT:-30}   # seconds to wait for a clean shutdown before SIGKILL
GPU_IDLE_MIB=${GPU_IDLE_MIB:-500}  # memory use (MiB) above which a GPU counts as still occupied
SIF=${SIF:-$HOME/vllm.sif}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ME=$(id -un)

# Command lines (regexes) of the processes the experiment starts.
PATTERNS=(
    "vllm serve"                    # vLLM API server
    "VLLM::"                        # vLLM engine core / worker processes (renamed by vLLM)
    "python3? .*gpu_sampler\.py"
    "python3? .*trace_collector\.py"
    "python3? .*replay\.py"
    "bash .*launch_vllm\.sh"
    "bash .*launch_cluster\.sh"
    "bash .*run_experiment\.sh"
)

descendants() {   # print a PID and all its child PIDs, recursively
    echo "$1"
    for child in $(pgrep -P "$1"); do descendants "$child"; done
}

experiment_pids() {
    for pattern in "${PATTERNS[@]}"; do
        for pid in $(pgrep -u "$ME" -f -- "$pattern"); do descendants "$pid"; done
    done | sort -un | grep -vx "$$"
}

alive() {   # keep only PIDs that still exist
    for pid in "$@"; do kill -0 "$pid" 2> /dev/null && echo "$pid"; done
}

# Apptainer's runtime and the FUSE helpers that mount the image: stopping them while programs inside
# still run pulls the filesystem away ("fuse-overlayfs: ... software caused connection abort")
RUNTIME='squashfuse|fuse-overlayfs|fuse2fs|Apptainer runtime|apptainer/bin/starter|(^|/)apptainer '
is_runtime() { ps -o args= -p "$1" 2> /dev/null | grep -qE "$RUNTIME"; }

stop() {   # SIGTERM, wait up to STOP_TIMEOUT seconds, then SIGKILL
    [ $# -eq 0 ] && return
    kill -TERM "$@" 2> /dev/null
    for _ in $(seq "$STOP_TIMEOUT"); do
        [ -z "$(alive "$@")" ] && return
        sleep 1
    done
    echo "force-killing PIDs that ignored SIGTERM: $(echo $(alive "$@"))"
    kill -KILL $(alive "$@") 2> /dev/null
    sleep 2
}

# 1. Processes
PIDS=$(experiment_pids)
if [ -z "$PIDS" ]; then
    echo "no experiment processes running"
else
    echo "stopping:"
    ps -o pid=,etime=,args= -p "$(echo $PIDS | tr ' ' ',')" | cut -c1-150
    PROGRAMS=() APPTAINER=()
    for pid in $PIDS; do
        if is_runtime "$pid"; then APPTAINER+=("$pid"); else PROGRAMS+=("$pid"); fi
    done
    stop ${PROGRAMS[@]+"${PROGRAMS[@]}"}
    for _ in $(seq "$STOP_TIMEOUT"); do   # Apptainer unmounts and exits once its programs are gone
        [ -z "$(alive ${APPTAINER[@]+"${APPTAINER[@]}"})" ] && break
        sleep 1
    done
    stop $(alive ${APPTAINER[@]+"${APPTAINER[@]}"})
    LEFT=$(alive $PIDS)
    [ -n "$LEFT" ] && echo "WARNING: still alive (likely stuck in the driver): $(echo $LEFT)"
fi

# 2. Shared memory left behind by vLLM / PyTorch / NCCL
find /dev/shm -maxdepth 1 -user "$ME" \
    \( -name 'psm_*' -o -name 'nccl*' -o -name 'torch_*' -o -name 'vllm*' \) \
    -print -delete 2> /dev/null | sed 's/^/removed /'

if [ "${KEEP_KV_POOL:-0}" != 1 ]; then
    find /dev/shm -maxdepth 1 -user "$ME" -name "${KV_POOL_NAME:-kvpool}.*" \
        -print -delete 2> /dev/null | sed 's/^/removed /'
fi

# 3. Memory of our devices
DEVICES=${GPU_UUIDS:-$(cat logs/vllm_*.device 2> /dev/null | sort -u)}
if [ -z "$DEVICES" ]; then
    echo "no devices recorded by launch_vllm.sh; set GPU_UUIDS to check specific ones"
else
    for _ in $(seq "$STOP_TIMEOUT"); do
        USAGE=$(apptainer -q exec --nv "$SIF" python3 "$SCRIPT_DIR/replay/gpu_sampler.py" --print-memory $DEVICES 2>&1) \
            || { echo "could not read GPU memory: $USAGE"; USAGE=""; break; }
        BUSY=$(echo "$USAGE" | awk -v t="$GPU_IDLE_MIB" '$2 > t')
        [ -z "$BUSY" ] && break
        sleep 1
    done
    if [ -n "$USAGE" ]; then
        echo "memory in use (MiB) on our devices:"
        echo "$USAGE" | sed 's/^/   /'
    fi
fi

# 4. PID and device files
rm -f logs/vllm_*.pid logs/vllm_*.device

if [ -n "${BUSY:-}" ]; then
    echo "WARNING: a device above still uses more than ${GPU_IDLE_MIB} MiB. None of your experiment processes"
    echo "hold it, so it is another job/user or a process stuck in the driver (resetting needs root: ask your admins)."
    exit 1
fi
echo "clean"
