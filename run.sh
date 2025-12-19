#!/usr/bin/env bash

# https://daphne-eu.github.io/daphne/Extensions/
# NOTE: it seems like a good idea to first implement our kernels as extensions
# before tying them to the daphne runtime: 
# bin/daphne --kernel-ext <path-to-kernel-json>:1 <path-to-daphneDSL-script>

DAPHNE_ROOT=$PWD
$DAPHNE_ROOT/bin/daphne --config UserConfig.json --timing --statistics --kernel-ext \
    scripts/wise25_kernel_lde/gemm/gemm.json scripts/wise25_kernel_lde/gemm/test.daphne$@
