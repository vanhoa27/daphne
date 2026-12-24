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

### GEMM sizes and threads

`gemm_bench` takes shapes and thread counts at run time:

```bash
# n for a square, MxNxK for op(A) = M x K and op(B) = K x N
./build/contrib/microbenchmarks/gemm_bench --gemm_shapes=256,1000,64x2048x2048 --gemm_threads=1,12,24 \
    --benchmark_filter='gemm_(blis_lhs_per_thread|tuned)_NN__float'
```

- Without the flags it runs 1024 (or the size set through CMake) on all threads.
- Integers come from the full range of their type. `--gemm_integers=small` uses
  0 to 100 instead, where a kernel may take a faster path. Which one was used is
  in the context of the JSON output.
- Every benchmark runs 10 repetitions after a 10 s warm-up. Override with
  `--benchmark_repetitions` and `--benchmark_min_warmup_time`.
- `flops` counts one multiply and one add per inner step, for integers too.
- A kernel that computes a wrong result is reported as an error, not timed.
- `eigen_gemm` is built with the same flags as the baseline kernels,
  `eigen_avx512_gemm` with AVX-512.
- `openblas_gemm` is the OpenBLAS that DAPHNE links. The flake builds it for
  AMD Zen and without AVX-512, so on an Intel server it is not the best
  OpenBLAS can do.
- Two more references run only if a variable names their library:

  ```bash
  nix build .#mkl -o build/mkl
  nix build .#openblas-avx512 -o build/openblas-avx512
  export GEMM_MKL_LIB=build/mkl/lib/libmkl_rt.so
  export GEMM_OPENBLAS_AVX512_LIB=build/openblas-avx512/lib/libopenblas.so
  ```
- Our kernels are called through `libgemm.so` and `libgemm_tuned.so`, the
  libraries DAPHNE loads. After changing a kernel, only its library needs a
  rebuild.
- Thread placement is up to the caller, e.g.
  `OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0-23`.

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
