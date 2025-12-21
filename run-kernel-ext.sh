#!/usr/bin/env bash

# https://daphne-eu.github.io/daphne/Extensions/
# NOTE: it seems like a good idea to first implement our kernels as extensions
# before tying them to the daphne runtime: 
# bin/daphne --kernel-ext <path-to-kernel-json>:1 <path-to-daphneDSL-script>

DAPHNE_ROOT=$PWD
$DAPHNE_ROOT/bin/daphne --config UserConfig.json --timing --statistics --kernel-ext \
    contrib/lde-matmul/matmulKernel.json contrib/lde-matmul/examples/test-gemm.daphne$@
