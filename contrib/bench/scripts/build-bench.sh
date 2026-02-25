#!/bin/bash

set -eux

output_dir="${BENCH_OUTPUT:-$(pwd)/bench_output}"

mkdir -p "$output_dir"

for n in {1..12}; do
	size=$((2 ** n))
	echo "Building for matrix size $size (2^$n)"
	rm -f "build/CMakeCache.txt" # Force reconfigure by removing CMake cache
	export EXTRA_CMAKE_FLAGS="-DVEC_ROWS=$size -DMAT_COLS=$size -DMAT_DIM=$size -DLHS_ROWS=$size -DRHS_COLS=$size"
	bash build.sh --target 'gemv_bench gemm_bench syrk_bench' --contrib --io-uring

	cp "build/contrib/microbenchmarks/gemv_bench" "$output_dir/gemv_bench_$n"
	cp "build/contrib/microbenchmarks/syrk_bench" "$output_dir/syrk_bench_$n"
	cp "build/contrib/microbenchmarks/gemm_bench" "$output_dir/gemm_bench_$n"
done

echo "All benchmarks built in $output_dir"
