# Project changelog

Changelog from upstream daphne for BLE project.

## Tasks

- Hoa: Daphne DSL, matrix multiplication
- Elias: Tests fuer Korrektheit der Matrix multiplication
- Cobalt: Baseline etablieren und bencharmk framework entwickeln/auswaehlen

## Docs

### Build instructions

- With nix, enter the devshell: `nix develop`
- And build daphne: `bash build.sh --no-deps --io-uring --debug --target all`

### Build on blogin

You need the following external components (versions can be adjusted as needed):

- clang/ldd from LLVM 21.1.0
- gcc 14.3.0
- (optional, recommended) mold 2.40.4
- cmake 4.1.2
- patchelf 0.18.0

For blogin nodes you have to build all of them from source.
Specify a custom prefix for each tool, as you won't be able to install them systemwide.
The prefix does not necessarily have to be shared across them.

The compiler toolchains don't need to be bootstrapped and are fine with the `gcc/13.3.0` module.

Add clang, lld, cmake and mold to your `PATH`.
Ensure your cmake is the first `cmake` in `PATH` and has priority over the system-provided cmake.

For the following instructions, it is assumed your gcc toolchain is installed to a prefix at `$HOME/sw/gcc-14.3.0/installed`.

You can then start the build with:

```
CC=$HOME/sw/gcc-14.3.0/installed/bin/gcc CXX=$HOME/sw/gcc-14.3.0/installed/bin/g++ bash build.sh --target all --contrib
```

The first step in build.sh here is to set up the third party dependencies.
This depends on some already provided system tooling like git, that we ignore here.
This step will take a while, `build.sh` will compile LLVM, openblas, grpc and more.

The next step is to start the daphne build itself.
This step should leave you with the binaries in `build/` however they will have the wrong `RPATH` (and depend on newer `libstdc++` then the system can provide).

This is caused by our build process using a custom compiler toolchain without adjusting the `RPATH` at build time.
I couldn't figure out a relibale way to do this with build.sh + all third party deps so we just `patchelf` it instead.

To fix a binary, use `patchelf --add-rpath $HOME/sw/gcc-14.3.0/installed/lib64 <binary>`.
Afterward, you can run the binary directly.

Alternatively, you can also use `LDPRELOAD` with `LD_PRELOAD=$HOME/sw/gcc-14.3.0/installed/lib64/libstdc++.so.6 <binary>` as a temporary workaround.

## Changelog

### 2025/12/08

- Switch to NixOS 25.11 for the flake, this notably removes the dependency on nixos-unstable

### 2025/12/05 - Test builds

- Builds with tests are now supported, this required adjustements of the cmake config to include an explicit dependency on catch2

### 2025/11/26 - Nix flake support, GCC 14 & bug fixes

- Adds a nix devshell as alternative to downloading & building all third party dependencies
  - cmake build configuration was updated to work with current dependency versions
    - utf8cpp is required for full antlr4_shared features, added as dep
    - `nlohmann` was added to cmake configuration, currently only with `link_libraries` pending proper integration for each target
    - includes of `nlohmannjson/<header>` were changed to `nlohmann/<header>` to work with upstream headers.
      `nlohmannjsonDirName` in `build.sh` was also adjusted to reflect this.
  - updates for GCC 14
    - cast for `antlrcpp::Any` to `mlir::Value` in `DaphneDSLVisitor.cpp` was made explicit
    - `CompiledPipelineTaskData.{_rl,_ru}` in `runtime/local/vectorized/Tasks.h` were made explicitly mutable to accomodate `CompiledPipelineTaskData<DT> withDifferentRange`
- Updates to all dependencies based on what worked from nixpkgs
  - See the diff for `software-package-versions.txt` for short overview
- Minor bugfixes
  - Fix incorrect help for `--io-uring` option
  - replace usage of deprecated & removed `GPR_ASSERT` macro for `CallData.cpp` with `assert`.
    This technically changes the runtime behaviour (`GRP_ASSERT` will abort on error, `assert` not always) a bit.
