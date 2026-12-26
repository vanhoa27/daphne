#!/usr/bin/env bash
# Builds fuzz once, then runs it in parallel shards: both instruction sets, each
# with its own seeds. Small shapes find edge cases, large ones block borders. The
# "tight" shards use blocks of a few dozen elements and take every special path
# from the smallest size on, so that small shapes, thousands per second, cover all
# borders between blocks and both levels of Strassen. The numbered ones force a driver,
# see enum Driver, because small shapes would hardly use some of them otherwise. The
# "threads" shard also uses as many threads as it may, however small the product, the
# "depths" shard divides the inner indices among them, the "shared" shard lets three of them
# share the rows, the "teams" shards take one or two levels of Strassen's algorithm with all
# threads together and always copy transposed operands first, the "large" shard has products of
# the size where Strassen's algorithm starts by itself, and the "copies" shard always copies A for floats, which is otherwise only
# done for certain row skips. With more threads than cores, they overtake each other often.
#
# The stress test for sharing rows runs at the same time, once with the thread sanitizer, and
# the test for repeatable results.
#
# GUARDED=1 puts a page that cannot be used behind every scratch buffer. Writing past the
# end of one crashes then, instead of changing whatever comes next.
#
#   ./check.sh [seconds per shard] [types]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export GEMM_EXPLORE_OUT=${GEMM_EXPLORE_OUT:-${TMPDIR:-/tmp}/gemm-explore-$USER}
seconds=${1:-15}
types=${2:-f32,f64,i8,i32,i64,u8,u32,u64}
if [[ -n ${GUARDED:-} ]]; then
    export GEMM_EXPLORE_FLAGS="${GEMM_EXPLORE_FLAGS:-} -DGEMM_TUNED_GUARDED" GEMM_EXPLORE_OUT=$GEMM_EXPLORE_OUT/guarded
fi
"$here/run.sh" fuzz --seconds=0 >/dev/null
"$here/run.sh" sharing 0 >/dev/null
"$here/run.sh" repeat 0 >/dev/null
GEMM_EXPLORE_FLAGS="${GEMM_EXPLORE_FLAGS:-} -fsanitize=thread" GEMM_EXPLORE_OUT=$GEMM_EXPLORE_OUT/tsan "$here/run.sh" sharing 0 >/dev/null
tight=(GEMM_STRASSEN=2 GEMM_SKC=14 GEMM_SKC1=20 GEMM_SL2=6144 GEMM_SPIECE=60 GEMM_CACHED=0 GEMM_KC=24 GEMM_NC=64 GEMM_MC=30
    GEMM_L2=12288 GEMM_WKC=7 GEMM_WT=4096 GEMM_KCF=16 GEMM_NCF=64 GEMM_PIECE=40 GEMM_STRIP=4096
    GEMM_DOTL2=4096 GEMM_DOTROWS=3000 GEMM_STRIP_VECTORS=60 GEMM_SHORTFROM=0)
seed=$RANDOM
pids=()
sharing=(GEMM_ALONE=0 GEMM_SHAREFROM=0 GEMM_CHUNKWORK=1)
# As many threads as fuzz asks for, although each shard only gets two cores.
export GEMM_CORES=48
for isa in avx512 avx2; do
    shards=(40 900 40-tight 120-tight 80-threads 50-depths 300-shared 80-copies) drivers=()
    if [[ $isa == avx512 ]]; then
        shards+=(2000-large 90-teams1 200-teams2) drivers=(40-1 60-2 60-3 60-4 60-5)
    fi
    for shard in "${shards[@]}" "${drivers[@]}"; do
        seed=$((seed + 1))
        first=$((${#pids[@]} * 2))
        blocks=()
        least=1
        [[ $shard == *-large ]] && least=400
        [[ $shard == *-* && $shard != *-large ]] && blocks=("${tight[@]}")
        [[ $shard == 120-tight ]] && blocks+=(GEMM_STRASSEN=1)
        [[ $shard == *-threads ]] && blocks+=("${sharing[@]}" GEMM_START=0 GEMM_STRASSEN=0 GEMM_COPYFIRST=2 GEMM_COPYBYTES=9000)
        [[ $shard == *-teams? ]] && blocks+=("${sharing[@]}" GEMM_STRASSEN="${shard#*-teams}" GEMM_COPYFIRST=2 GEMM_COPYBYTES=30000)
        [[ $shard == *-depths ]] && blocks+=("${sharing[@]}" GEMM_ROWS=2 GEMM_DEPTHS=3 GEMM_THREADS=12 GEMM_STRASSEN=0)
        [[ $shard == *-shared ]] && blocks+=("${sharing[@]}" GEMM_ROWS=3 GEMM_THREADS=12 GEMM_DRIVER=5 GEMM_STRASSEN=0)
        [[ $shard == *-copies ]] && blocks+=(GEMM_SETS=64 GEMM_COPYFROM=1 GEMM_DRIVER=5)
        [[ $shard == *-[1-5] ]] && blocks+=("GEMM_DRIVER=${shard#*-}")
        env GEMM_TUNED_ISA=$isa "${blocks[@]}" taskset -c "$first-$((first + 1))" "$GEMM_EXPLORE_OUT/fuzz" \
            --seconds="$seconds" --seed="$seed" --min=$least --max="${shard%-*}" --types="$types" \
            >"$GEMM_EXPLORE_OUT/fuzz-$isa-$seed.log" 2>&1 &
        pids+=("$!:$isa:$shard:$seed")
    done
done
for kind in . tsan; do
    seed=$((seed + 1))
    "$GEMM_EXPLORE_OUT/$kind/sharing" "$seconds" "$seed" >"$GEMM_EXPLORE_OUT/fuzz-$kind-$seed.log" 2>&1 &
    pids+=("$!:$kind:sharing:$seed")
done
seed=$((seed + 1))
"$GEMM_EXPLORE_OUT/repeat" "$seconds" "$seed" >"$GEMM_EXPLORE_OUT/fuzz-floats-$seed.log" 2>&1 &
pids+=("$!:floats:repeat:$seed")
failed=0
for entry in "${pids[@]}"; do
    IFS=: read -r pid isa max seed <<<"$entry"
    status=0
    wait "$pid" || status=$?
    printf '%-7s max %-9s seed %6d exit %d  ' "$isa" "$max" "$seed" "$status"
    tail -n 1 "$GEMM_EXPLORE_OUT/fuzz-$isa-$seed.log"
    if ((status)); then
        failed=1
        head -n 12 "$GEMM_EXPLORE_OUT/fuzz-$isa-$seed.log"
    fi
done
exit $failed
