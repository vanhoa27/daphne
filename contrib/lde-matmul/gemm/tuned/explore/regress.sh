#!/usr/bin/env bash
# Compares two versions on a fixed set of shapes for all types, before a commit:
# squares, thin and small shapes, and transposed operands. Lists what differs by 3%
# or more, and the average per type. Takes about two minutes.
#
#   ./regress.sh [REV1] [REV2]      default: HEAD and the working tree, see ab.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
a=${1:-HEAD} b=${2:-.}
run() { ROUNDS=${ROUNDS:-2} "$here/ab.sh" "$a" "$b" --types=f32,f64,i8,i32,i64 --time=0.003 "$@" | grep -E '^(f|i)[0-9]+ '; }
{
    run --shapes=32,100,256,500,1000,1500,2048
    run --shapes=64x2048x2048,64x1500x1500,1500x64x1500,1500x1500x64,1500x8x1500,8x1500x1500,300x1500x300,24x700x700
    run --shapes=1000,200x1000x500 --trans=NT,TN,TT
} | awk '{ sum[$1] += log($6); ++count[$1]; ++all; total += log($6)
           if ($6 >= 1.03 || $6 <= 0.97) print $0 ($6 <= 0.97 ? "   <--" : "") }
    END { printf "geomean of %d cases: %.3f  ", all, exp(total / all)
          for (t in sum) printf "  %s %.3f", t, exp(sum[t] / count[t]); print "" }'
