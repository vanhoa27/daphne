# Benchmarks

## compile via

```bash
bash ./build.sh --no-papi --no-deps --io-uring --target bench --contrib
```

-> this is under the contrib thingy so we need to specify

## run

For benching https://llvm.org/docs/Benchmarking.html

```bash
# run with perf output annotated, get counters via `perf list`
./build/bench/bench --benchmark_time_unit=ms --benchmark_report_aggregates_only=true --benchmark_perf_counters=CYCLES,INSTRUCTIONS,CACHE-MISSES,BRANCH-MISSES,BRANCHES
# only display aggregates of 10 runs (set in benchmark)
./build/bench/bench --benchmark_time_unit=ms --benchmark_report_aggregates_only=true
# set time to ms instead of ns
./build/bench/bench --benchmark_time_unit=ms

# compare two distinct functions
compare filters ./build/bench/bench generic_optimized__int8_t generic_optimized_2__int8_t
```
