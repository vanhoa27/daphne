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

`matmulKernel.json` is an older manifest for the standalone dev build and is
not used by the `--contrib` workflow.
