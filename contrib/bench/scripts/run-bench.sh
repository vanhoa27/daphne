#!/bin/bash

set -eux

output_dir="${BENCH_OUTPUT:-$(pwd)/bench_output}"

for n in {1..12}; do
  "$output_dir/syrk_bench_$n" 
done

echo "All benchmarks built in $output_dir"
