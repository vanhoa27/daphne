#!/usr/bin/env bash

set -e

./build/contrib/microbenchmarks/gemm_bench --benchmark_time_unit=ms \
    --benchmark_report_aggregates_only=true \
    --benchmark_perf_counters=CACHE-MISSES,BRANCH-MISSES \
    --benchmark_filter='gemm_optimized_NN_6__float|openblas_gemm_NN__float'
