#!/usr/bin/env bash

set -e

./build/contrib/microbenchmarks/gemm_bench --benchmark_time_unit=ms \
    --benchmark_report_aggregates_only=true \
    --benchmark_filter='gemm_optimized_TN_3__float'
