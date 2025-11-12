{
  description = "daphne";

  inputs = {
    nixpkgs-llvm.url = "github:Chaostheorie/nixpkgs/cr-llvm-17-backport"; # for llvmPackages_17
    nixpkgs-unstable.url = "github:nixos/nixpkgs/nixos-unstable"; # for nlohmann_json 3.12.x
    nixpkgs.url = "github:nixos/nixpkgs/nixos-25.05"; # for everything else
  };

  outputs =
    {
      self,
      nixpkgs,
      nixpkgs-llvm,
      nixpkgs-unstable,
    }:
    let
      forEach =
        lambda:
        nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ] (
          system: lambda system nixpkgs.legacyPackages.${system}
        );

      inherit (nixpkgs) lib;

      # NOTE: the MLIR-based IR uses the fold API that was removed a few years ago,
      # so we need a pre-release, already yanked (not in 17 anymore, also not in 16) API
      # See also https://discourse.llvm.org/t/psa-old-fold-signature-has-been-removed-entirely/68683
      # Why do they not keep their LLVM updated or at least depend on a fixed release?
      # As far as the lecturer said, cause they don't care/see it as a priority.
      # Just keep it all in a container and don't look to closely at what you are actually depending on, eh?
      llvm = pkgs: {
        inherit (nixpkgs-llvm.legacyPackages.${pkgs.system}.llvmPackages_17)
          mlir
          llvm
          ;
      };

      packages =
        pkgs:
        (libraries pkgs)
        ++ [
          pkgs.cmakeCurses
          pkgs.cmake
          pkgs.gnumake
          pkgs.llvmPackages.bintools
          pkgs.llvmPackages.clang
          pkgs.llvmPackages.clang-tools
          pkgs.lbzip2
          pkgs.ninja
          pkgs.jre_minimal
          pkgs.python3
        ];

      libraries =
        pkgs:
        [
          pkgs.protobuf
          pkgs.grpc

          pkgs.utf8cpp # transitive dep of antlr4_9
          pkgs.antlr4_9
          (pkgs.antlr4_9.runtime.cpp.overrideAttrs (old: {
            cmakeFlags = (lib.optionals (old ? cmakeFlags) old.cmakeFlags) ++ [
              # include cmake install files
              (lib.cmakeBool "ANTLR4_INSTALL" true)
            ];
          }))

          nixpkgs-unstable.legacyPackages.${pkgs.system}.nlohmann_json
          pkgs.fmt_11

          pkgs.papi
          pkgs.mpi # openmpi
          (pkgs.spdlog.override { fmt = pkgs.fmt_11; })
          pkgs.hwloc
          pkgs.eigen # ~ eigen3
          pkgs.arrow-cpp
          pkgs.libuuid
          pkgs.liburing
          # pkgs.hadoop # for hdfs3, required for --hdfs
          pkgs.libffi
          pkgs.openblasCompat
          pkgs.zlib
          pkgs.bzip2
          pkgs.libxml2
          pkgs.pkg-config
          pkgs.openssl
        ]
        ++ (builtins.attrValues (llvm pkgs));

      cmakeFlags =
        pkgs:
        builtins.concatStringsSep " " [
          "-DANTLR4_JAR_LOCATION=$(echo ${pkgs.antlr4_9}/share/java/*.jar)"
          (lib.cmakeFeature "MLIR_DIR" "${(llvm pkgs).mlir.dev}/lib/cmake/mlir")
          (lib.cmakeFeature "MLIR_TABLEGEN_EXE" "${(llvm pkgs).mlir}/bin/mlir-tblgen")
          (lib.cmakeFeature "MLIR_TABLEGEN_TARGET" "MLIR-TBLGen")
        ];
    in
    {
      devShells = forEach (
        system: pkgs: {
          default = pkgs.mkShell {
            packages = packages pkgs;

            shellHook = ''
              export LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath (libraries pkgs)}:$LD_LIBRARY_PATH

              export EXTRA_CMAKE_FLAGS="${cmakeFlags pkgs}"
              export DAPHNE_ROOT=$PWD 
            '';
          };
        }
      );
    };
}
