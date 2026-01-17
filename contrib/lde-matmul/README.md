# matmul extension for LDE project

## Build instructions

The following step assumes you are in the nix devshell of the parent project and are currently in the same directory as this `README.md` file.

1. `mkdir build`
2. `cd build`
3. `cmake .. -DDAPHNE=$(pwd)/../../..`
4. `make`

## Usage

1. compile daphne (heh)
2. Run sample: `bash ./run-daphne.sh --kernel-ext
   contrib/lde-matmul/matmulKernel.json
contrib/lde-matmul/examples/test-gemm.daphne`


## Information on Kernel extensions

- we can only use existing `opMnemonic` for built-in functions (see `src/ir/daphneir/DaphneOps.td`)

- built-in functions for `syrk`, `gemv` already exist for `gemm` I temp added
`matMul` in DaphneDSLBuiltins (we should probably remove that when integrating
directly into the kernel)

- we should look into the docs when integrating the kernels, specifically
  `ImplementBuiltinKernel.md` 
