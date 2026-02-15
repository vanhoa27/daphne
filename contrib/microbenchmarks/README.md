# Benchmarks

<!--toc:start-->
- [Benchmarks](#benchmarks)
  - [Compilation](#compilation)
    - [GBench](#gbench)
  - [RUN](#run)
    - [TLDR](#tldr)
    - [Setup](#setup)
    - [OPTIONS](#options)
    - [Pinning](#pinning)
  - [Notes](#notes)
<!--toc:end-->

## Compilation

Compile daphne via

```bash
bash ./build.sh --no-papi --no-deps --io-uring --target bench --contrib
```

note the `--no-papi` as we utilize the output gathered by `libpfm`.
The target of `bench` is only compiled if the `--contrib` flag is set.

### GBench

NOTE that gbench has to be compiled (via cmake) with the `BENCHMARK_ENABLE_LIBPFM` flag set to true in order to have access to perf data.

This is automatically done in the Nix devShell.

## RUN

Please refer to the [LLVM](https://llvm.org/docs/Benchmarking.html) and [Google Benchmark](https://google.github.io/benchmark/reducing_variance.html) guides.

### TLDR

1. disable SMT for `core 0`
2. `bash ./build.sh --no-papi --no-deps --io-uring --target bench --contrib`
3. run all benchmarks `sudo nice -n -20 taskset -c 0 ./build/contrib/microbenchmarks/bench --benchmark_time_unit=ms --benchmark_report_aggregates_only=true --benchmark_perf_counters=CYCLES,INSTRUCTIONS,CACHE-MISSES,BRANCH-MISSES,BRANCHES`
   3a. compare two functions `sudo nice -n -20 taskset -c 0 compare filters ./build/contrib/microbenchmarks/bench generic_optimized__int8_t generic_optimized_2__int8_t`

### Setup

We should disable SMT for the core (in our case `0`) we are pinning the benchmark to.
In order to do this we first need to find the sibling thread via

```bash
cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list
```

The value found in this shows the `id` of the sibling thread and we should disable the thread via

```bash
echo 0 | sudo tee /sys/devices/system/cpu/cpu<id>/online
```

We should also set the `nice` (scheduling priority value) via

```bash
sudo nice -n -20 <cmd>
```

Lastly we should always pin our benchmark (if it is single threaded) to `core 0` via

```bash
taskset -c 0
```

This results in running the benchmark via the following command

```bash
sudo nice -n -20 taskset -c 0 ./build/contrib/microbenchmarks/bench
```

### OPTIONS

```bash
# run with perf output annotated, get counters via `perf list`
./build/contrib/microbenchmarks/bench --benchmark_perf_counters=CYCLES,INSTRUCTIONS,CACHE-MISSES,BRANCH-MISSES,BRANCHES
# only display aggregates of 10 runs (set in benchmark)
./build/contrib/microbenchmarks/bench --benchmark_report_aggregates_only=true
# set time to ms instead of ns
./build/contrib/microbenchmarks/bench --benchmark_time_unit=ms

# execute only benchmarks that match a regex
./build/contrib/microbenchmarks/bench --benchmark_filter=<regex>

# compare two distinct functions
compare filters ./build/contrib/microbenchmarks/bench generic_optimized__int8_t generic_optimized_2__int8_t
```

### Pinning

There is another way to pin the program to the core if you have `cgroups v1` enabled

```bash
# from llvm benchmark guide
cset shield -c N1,N2 -k on
echo 0 > /sys/devices/system/cpu/cpuX/online # disable SMT for cpus selected
cset shield --exec -- perf stat -r 10 <cmd>
```

If we run our benchmark through perf we should always reserve another core where perf can run

```bash
sudo nice -n -20 taskset -c 0,1 perf record -g ./build/contrib/microbenchmarks/bench
```

Remember to disable SMT for this core too.

## Notes

- only call the `BENCHMARK_MAIN()` once
