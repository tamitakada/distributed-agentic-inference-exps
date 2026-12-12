#!/usr/bin/env bash
# Run the test suite as a Slurm batch job: sbatch tests/run_tests.sbatch   (from the project root)
#
# Edit the #SBATCH lines for your cluster (partition, GPU request), and the settings below.
# The job needs 2 GPUs or MIG slices (1 is enough with TESTS="unit routing pool"); it finds their UUIDs itself.
# Output: logs/slurm-<jobid>.out (summary at the end), vLLM logs in logs/, results in results/.
#
# Memory: the pool and the CPU tiers live in /dev/shm or host RAM, which Slurm counts against --mem.
# --mem must cover 2 x KV_POOL_BYTES + 2 x KV_CPU_BYTES + about 20 GB per vLLM instance.
#
#SBATCH --job-name=kv-tests
#SBATCH --partition=CHANGE_ME
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --signal=B:TERM@120
set -uo pipefail

# ---- settings ----
export SIF=${SIF:-$HOME/vllm.sif}
export MODEL=${MODEL:-Qwen/Qwen3-4B}
export KV_CPU_BYTES=${KV_CPU_BYTES:-$((4 * 2**30))}
POOL_BYTES=${POOL_BYTES:-$((8 * 2**30))}             # per instance: must hold 8 prompts (test_kv_share)
CAPACITY_POOL_BYTES=${CAPACITY_POOL_BYTES:-$((2 * 2**30))}   # per instance, small: a few prompts
TESTS=${TESTS:-"unit routing pool share network capacity unlimited disk topology"}   # which tests to run, in this order
# export MAX_MODEL_LEN=... VLLM_ARGS=... HF_HOME=...       # as for launch_vllm.sh, if needed

cd "${SLURM_SUBMIT_DIR:-.}"   # sbatch from the project root
mkdir -p logs results

# Our devices. Slurm normally lists them in CUDA_VISIBLE_DEVICES (as UUIDs for MIG); otherwise the
# job sees only its own GPUs, so take them from nvidia-smi (MIG slices if there are any).
if [[ "${CUDA_VISIBLE_DEVICES:-}" == *-* ]]; then
    mapfile -t UUIDS < <(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES")
else
    LIST=$(nvidia-smi -L 2> /dev/null || apptainer -q exec --nv "$SIF" nvidia-smi -L)
    mapfile -t UUIDS < <(grep -oP 'UUID: \KMIG-[^)]+' <<< "$LIST")
    [ "${#UUIDS[@]}" -gt 0 ] || mapfile -t UUIDS < <(grep -oP 'UUID: \KGPU-[^)]+' <<< "$LIST")
fi
export GPU_UUIDS="${UUIDS[*]}"   # cleanup.sh checks the memory of exactly these
echo "node $(hostname), devices: ${UUIDS[*]}"

# Ports unlikely to clash with other jobs on the node
PORT_A=$((20000 + ${SLURM_JOB_ID:-0} % 20000 * 2)); PORT_B=$((PORT_A + 1))

trap './cleanup.sh > /dev/null 2>&1' EXIT                     # stop vLLM however the job ends
trap 'echo "time limit reached: stopping"; exit 1' TERM         # Slurm warns 2 min before the limit

declare -A RESULT
run() {   # run one test, record PASS/FAIL, keep going
    local name=$1; shift
    echo; echo "######## $name: $*"
    ./cleanup.sh > /dev/null 2>&1 || true
    if "$@"; then RESULT[$name]=PASS; else RESULT[$name]=FAIL; fi
    echo "######## $name: ${RESULT[$name]}"
}
TWO=("${UUIDS[0]}" "$PORT_A" "${UUIDS[1]:-}" "$PORT_B")   # arguments of the two-instance tests

for t in $TESTS; do
    if [[ " share network capacity unlimited disk topology " == *" $t "* && "${#UUIDS[@]}" -lt 2 ]]; then
        echo "######## $t: needs 2 devices, the job has ${#UUIDS[@]}"; RESULT[$t]=FAIL; continue
    fi
    case $t in
        unit)     run unit apptainer exec "$SIF" python3 tests/test_kv_pool_unit.py ;;
        routing)  run routing bash -c 'apptainer exec "$0" python3 tests/test_replay_routing.py && apptainer exec "$0" python3 tests/test_slots.py && apptainer exec "$0" python3 tests/test_sessions.py && apptainer exec "$0" python3 tests/test_tracing.py && apptainer exec "$0" python3 tests/test_topology.py && apptainer exec "$0" python3 tests/test_policies.py && apptainer exec "$0" python3 tests/test_skewed_sessions.py' "$SIF" ;;
        pool)     run pool env KV_POOL_BYTES="$POOL_BYTES" ./tests/test_kv_pool.sh "${UUIDS[0]}" "$PORT_A" ;;
        share)    run share env KV_POOL_BYTES="$POOL_BYTES" ./tests/test_kv_share.sh "${TWO[@]}" ;;
        network)  run network env KV_POOL_BYTES="$POOL_BYTES" ./tests/test_kv_network.sh "${TWO[@]}" ;;
        capacity) run capacity env KV_POOL_BYTES="$CAPACITY_POOL_BYTES" ./tests/test_kv_capacity.sh "${TWO[@]}" ;;
        unlimited) run unlimited ./tests/test_kv_unlimited.sh "${TWO[@]}" ;;
        disk)     run disk env -u KV_CPU_BYTES -u KV_POOL_BYTES ./tests/test_kv_disk.sh "${TWO[@]}" ;;
        topology) run topology env KV_POOL_BYTES="$POOL_BYTES" ./tests/test_kv_topology.sh "${TWO[@]}" ;;
        *)        echo "unknown test $t"; RESULT[$t]=FAIL ;;
    esac
done

echo; echo "######## summary"
failed=0
for t in $TESTS; do
    echo "   ${RESULT[$t]:-FAIL}  $t"
    [ "${RESULT[$t]:-FAIL}" = PASS ] || failed=1
done
exit "$failed"
