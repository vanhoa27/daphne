#!/usr/bin/env bash
# Prints the innermost loops of the kernels whose demangled name matches, with
# instruction counts: the quickest way to see spills and missing fusion.
#
#   ./asm.sh 'avx512::winogradKernel<unsigned long, 12ul, 2ul>'
set -euo pipefail
binary=${GEMM_EXPLORE_OUT:-${TMPDIR:-/tmp}/gemm-explore-$USER}/bench
objdump -d --no-show-raw-insn -C "$binary" | awk -v name="$1" '
    /^[0-9a-f]+ </ { inside = index($0, name) > 0 && !index($0, ".cold"); n = 0; next }
    inside && /^ / {
        addr = $1; sub(":", "", addr); line[++n] = $0; at[addr] = n
        # A jump backwards closes a loop; print it if no other loop is inside.
        if ($2 ~ /^j/ && ($3 in at)) {
            first = at[$3]; nested = 0
            for (i = first; i < n; ++i) if (line[i] ~ /<closed>/) nested = 1
            line[n] = line[n] " <closed>"
            if (!nested && n - first > 8) {
                print "--- loop of " n - first + 1 " instructions"
                for (i = first; i <= n; ++i) print line[i]
            }
        }
    }'
