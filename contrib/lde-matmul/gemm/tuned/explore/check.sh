#!/usr/bin/env bash
# Builds fuzz once, then runs it in parallel shards: both instruction sets, each
# with its own seeds. Small shapes find edge cases, large ones block borders.
#
#   ./check.sh [seconds per shard] [types]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export GEMM_EXPLORE_OUT=${GEMM_EXPLORE_OUT:-${TMPDIR:-/tmp}/gemm-explore-$USER}
seconds=${1:-15}
types=${2:-f32,f64,i8,i32,i64,u8,u32,u64}
"$here/run.sh" fuzz --seconds=0 >/dev/null
seed=$RANDOM
pids=()
for isa in avx512 avx2; do
    for max in 40 200 200 900; do
        seed=$((seed + 1))
        first=$((${#pids[@]} * 3))
        GEMM_TUNED_ISA=$isa taskset -c "$first-$((first + 2))" "$GEMM_EXPLORE_OUT/fuzz" --seconds="$seconds" \
            --seed="$seed" --max="$max" --types="$types" >"$GEMM_EXPLORE_OUT/fuzz-$isa-$seed.log" 2>&1 &
        pids+=("$!:$isa:$max:$seed")
    done
done
failed=0
for entry in "${pids[@]}"; do
    IFS=: read -r pid isa max seed <<<"$entry"
    status=0
    wait "$pid" || status=$?
    printf '%-7s max %4d seed %6d exit %d  ' "$isa" "$max" "$seed" "$status"
    tail -n 1 "$GEMM_EXPLORE_OUT/fuzz-$isa-$seed.log"
    if ((status)); then
        failed=1
        head -n 12 "$GEMM_EXPLORE_OUT/fuzz-$isa-$seed.log"
    fi
done
exit $failed
