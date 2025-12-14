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
