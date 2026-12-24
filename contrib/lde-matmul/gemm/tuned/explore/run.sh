#!/usr/bin/env bash
# Builds and runs one of the programs in this directory with the flags the
# library gets, without going through DAPHNE's build.
#
#   ./run.sh limits            what the CPU can do at best
#   ./run.sh bench [options]   times the kernel, see bench.cpp
#   ./run.sh fuzz [options]    compares it with a naive reference, see fuzz.cpp
#   ./run.sh operands          what the memory traffic of A, B and C costs
#   ./run.sh allcore           clock, peak and memory bandwidth with many threads
#   ./run.sh prefetch_block    what a prefetch leaves in L2
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${GEMM_EXPLORE_OUT:-${TMPDIR:-/tmp}/gemm-explore-$USER}
mkdir -p "$out"
name=$1
shift
flags=(-Wno-ignored-attributes -std=gnu++20 -O3 -DNDEBUG -DGEMM_TUNED_EXPLORE -mavx2 -mfma -fPIC -fno-semantic-interposition -fopenmp -Wall -Wextra)
if [[ -f $here/../compile_flags.txt ]]; then
    mapfile -t extra <"$here/../compile_flags.txt"
    flags+=("${extra[@]}")
fi
# shellcheck disable=SC2086
g++ "${flags[@]}" ${GEMM_EXPLORE_FLAGS:-} -I"$here/.." -o "$out/$name" "$here/$name.cpp" >&2
exec ${PIN:+taskset -c $PIN} "$out/$name" "$@"
