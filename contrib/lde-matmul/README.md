# matmul extension for LDE project

## Build instructions

The extension is built as part of DAPHNE's main CMake build when `--contrib`
is passed. Run the following from the repository root inside the Nix devshell
(`nix develop` or direnv):

```bash
./build.sh --no-papi --no-deps --io-uring --target all --contrib
```

This builds the DAPHNE CLI (`bin/daphne`) and the kernel libraries into
`build/contrib/lde-matmul/` (`libgemm.so`, `libgemv.so`, `libsyrk.so`). To build
only the kernel libraries, pass them as the target:

```bash
./build.sh --no-papi --no-deps --io-uring --target "gemm gemv syrk" --contrib
```

There is no separate build directory in this folder.

## Judging the tuned kernel

`./judge` checks and scores `gemm/tuned/` against the baseline driver it
started from. It enters the Nix devshell itself and builds what it needs, but
the full build above has to have run once.

```bash
./judge --record-baseline   # once per machine: v1, OpenBLAS, MKL and Eigen
./judge                     # tests, then the one-core score
./judge --full              # more sizes, thread scaling, all cores, AVX2 path
```

- The score is the speedup over the baseline, with every value type weighted
  equally. A failed test or a wrong benchmark result means no score.
- Integers come from the full range of their type. A faster path for small
  values is fine, but it does not count: `--full` reports it separately.
- Only `gemm/tuned/` may differ from the `gemm-baseline-refactor` branch.
- It waits while others use the machine, and gives no score when the baseline
  does not reproduce its recorded time within 5%.
- Extra compile flags for the tuned kernel go into
  `gemm/tuned/compile_flags.txt`, one per line. AVX-512 is not allowed there,
  only in functions that are selected at run time.
- The tuned kernel must also run without AVX-512, and take that path when
  `GEMM_TUNED_ISA=avx2` is set. The judge tests both paths.
- Every run keeps its scores and Google Benchmark JSON in `judge-results/`,
  which git ignores.

## Usage

Run a sample from the repository root:

```bash
./run-kernel-ext.sh contrib/lde-matmul/examples/test-gemm.daphne
```

or invoke DAPHNE directly:

```bash
./bin/daphne --kernel-ext contrib/lde-matmul/matmulKernel-root.json:1 \
    contrib/lde-matmul/examples/test-gemm.daphne
```

## Information on Kernel extensions

- we can only use existing `opMnemonic` for built-in functions (see `src/ir/daphneir/DaphneOps.td`)
- built-in functions for `syrk`, `gemv` already exist for `gemm` I temp added `matMul` in DaphneDSLBuiltins (we should probably remove that when integrating directly into the kernel)
- we should look into the docs when integrating the kernels, specifically `ImplementBuiltinKernel.md`

## Manifests

`kernel-gen.py` generates `matmulKernel-root.json`, the manifest used by the
build above. Its `libPath` entries point to `../../build/contrib/lde-matmul`,
relative to this directory, which matches the `--contrib` build output.

To regenerate the manifest:

```bash
cd contrib/lde-matmul
python3 kernel-gen.py --manifest-output matmulKernel-root.json
```
