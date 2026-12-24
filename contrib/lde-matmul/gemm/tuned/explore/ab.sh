#!/usr/bin/env bash
# Times two versions of the kernel in turns, so that drift of the machine hits
# both alike. A version is a commit, "." for the working tree, or the path of a
# copy of gemm/tuned, which must contain a slash.
#
#   ./ab.sh HEAD . --types=i8 --shapes=1000 [other options of bench]
#
# ROUNDS (default 3) sets how often they alternate, PIN the cores (default 11).
# Each run repeats a case three times, because the first call of a large case also
# pays for the page faults of the scratch memory. Prints the best products per
# cycle of each case for both, and the ratio. Integers have full-range values,
# unless --small is given.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel 2>/dev/null || true)
out=${GEMM_EXPLORE_OUT:-${TMPDIR:-/tmp}/gemm-explore-$USER}/ab
versions=("$1" "$2")
shift 2
binaries=()
for version in "${versions[@]}"; do
    if [[ $version == . ]]; then
        source=$here/..
        name=worktree
    elif [[ $version == */* ]]; then
        source=$version
        name=copy-$(basename "$version")
    else
        name=$(git -C "$root" rev-parse --short "$version")
        source=$out/src-$name/contrib/lde-matmul/gemm/tuned
        if [[ ! -d $source ]]; then
            mkdir -p "$out/src-$name"
            git -C "$root" archive "$version" contrib/lde-matmul/gemm/tuned | tar -x -C "$out/src-$name"
        fi
    fi
    GEMM_EXPLORE_OUT=$out/$name "$source/explore/run.sh" bench --types=f32 --shapes=16 --reps=1 --time=0.001 >/dev/null &
    binaries+=("$out/$name/bench")
done
wait
for ((round = 0; round < ${ROUNDS:-3}; ++round)); do
    for i in 0 1; do
        taskset -c "${PIN:-11}" "${binaries[$i]}" --reps=3 --time=0.01 "$@" | sed "s/^/$i /"
    done
done | awk -v a="${versions[0]}" -v b="${versions[1]}" '
    { key = $2 " " $3 " " $4 ($5 == 1 ? "" : " t" $5); if (!(key in seen)) { seen[key] = 1; order[++n] = key }
      if ($8 > best[$1, key]) best[$1, key] = $8 }
    END { printf "%-32s%14s%14s%9s\n", "", a, b, "ratio"
          for (i = 1; i <= n; ++i) { k = order[i]; r = best[1, k] / best[0, k]; sum += log(r)
              printf "%-32s%14.2f%14.2f%9.3f\n", k, best[0, k], best[1, k], r }
          printf "%-60s%9.3f\n", "geomean", exp(sum / n) }'
