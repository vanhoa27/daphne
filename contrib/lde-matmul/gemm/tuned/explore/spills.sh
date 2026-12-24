#!/usr/bin/env bash
# Lists kernels whose innermost loops move vectors to or from the stack. That has
# cost up to 40% several times: usually an array of vectors that some code outside
# the loop indexes with a variable, because it is not unrolled.
set -euo pipefail
binary=${GEMM_EXPLORE_OUT:-${TMPDIR:-/tmp}/gemm-explore-$USER}/bench
"$(dirname "$0")/run.sh" bench --types=f32 --shapes=16 --reps=1 --time=0.001 >/dev/null # builds it if needed
objdump -d --no-show-raw-insn -C "$binary" | awk '
    /^[0-9a-f]+ </ { name = $0; sub(/^[0-9a-f]+ </, "", name); sub(/\(.*/, "", name); n = 0; delete at
                     kernel = name ~ /avx512::.*Kernel/; next }
    kernel && /^ / {
        addr = $1; sub(":", "", addr); line[++n] = $0; at[addr] = n; closed[n] = 0
        if ($2 ~ /^j/ && ($3 in at)) {
            first = at[$3]; nested = 0; spills = 0
            for (i = first; i < n; ++i) { nested += closed[i]; if (line[i] ~ /zmm/ && line[i] ~ /\(%r[sb]p/) ++spills }
            closed[n] = 1
            if (!nested && n - first > 8) { ++loops; if (spills) { if (bad < 12) print spills " vector moves in a loop of " n - first + 1 ": " name; ++bad } }
        }
    }
    END { print loops " loops checked, " bad + 0 " with stack traffic"; exit bad > 0 }'
