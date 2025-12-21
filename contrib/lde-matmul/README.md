# matmul extension for LDE project

## Build instructions

The following step assumes you are in the nix devshell of the parent project and are currently in the same directory as this `README.md` file.

1. `mkdir build`
2. `cd build`
3. `cmake .. -DDAPHNE=$(pwd)/../../..`
4. `make`

## Usage

1. compile daphne (heh)
2. Run sample: `bash ./run-daphne.sh --kernel-ext contrib/lde-matmul/matmulKernel.json contrib/lde-matmul/examples/bool-count.daphne`
