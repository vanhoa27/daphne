# Project changelog

Changelog from upstream daphne for BLE project.

## 2025/11/06 - Nix flake support, GCC 14 & bug fixes

- Adds a nix devshell as alternative to downloading & building all third party dependencies
  - Daphne requires a specific LLVM snapshot which was not available in nixpkgs.
    The nixpkgs patches for LLVM 17 were backports for this snapshot in `github:Chaostheorie/nixpkgs/cr-llvm-17-backport` as `llvmPackages_17`.
    The nix cache at `https://cache.cobalt.rocks/central` will serve a cached version of this for `x86_64-linux`.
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
