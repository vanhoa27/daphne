{
  description = "daphne";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-25.11"; # for everything else
    nixpkgs-llvm.url = "github:nixos/nixpkgs/e7a609e865e1cc8d2ca543574a2a2b9ca3386c04"; # for llvm 21.1.0
  };

  outputs =
    {
      self,
      nixpkgs,
      nixpkgs-llvm,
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

      packages =
        pkgs:
        [
          pkgs.clang-tools
          pkgs.bintools
          pkgs.cmakeCurses
          pkgs.compdb
          pkgs.cmake
          pkgs.gnumake
          pkgs.lbzip2
          pkgs.ninja
          pkgs.re2c
          pkgs.jre_minimal
          pkgs.python3
          pkgs.gdb
          pkgs.mold
        ]
        ++ (libraries pkgs);

      llvmPkgs = pkgs: {
        inherit (nixpkgs-llvm.legacyPackages.${pkgs.stdenv.hostPlatform.system}.llvmPackages_21)
          llvm
          tblgen
          mlir
          ;

        # mlir =
        #   nixpkgs-llvm.legacyPackages.${pkgs.stdenv.hostPlatform.system}.llvmPackages_21.mlir.override
        #     { devExtraCmakeFlags = [ (lib.cmakeBool "LLVM_ENABLE_RTTI" true) ]; };
      };

      libraries =
        pkgs:
        (builtins.attrValues (llvmPkgs pkgs))
        ++ [
          # nixpkgs-oldstable.legacyPackages.${pkgs.stdenv.hostPlatform.system}.protobuf_30 # for arrow
          # nixpkgs-oldstable.legacyPackages.${pkgs.stdenv.hostPlatform.system}.grpc
          pkgs.grpc
          pkgs.protobuf_30
          pkgs.abseil-cpp

          pkgs.utf8cpp # transitive dep of antlr4_9
          pkgs.antlr4_9
          (pkgs.antlr4_9.runtime.cpp.overrideAttrs (old: {
            cmakeFlags = (lib.optionals (old ? cmakeFlags) old.cmakeFlags) ++ [
              # include cmake install files
              (lib.cmakeBool "ANTLR4_INSTALL" true)
            ];
          }))

          pkgs.nlohmann_json
          pkgs.fmt_11
          pkgs.catch2

          pkgs.papi
          (pkgs.spdlog.override { fmt = pkgs.fmt_11; })
          pkgs.hwloc
          pkgs.eigen # ~ eigen3
          pkgs.arrow-cpp
          pkgs.libuuid
          pkgs.libcxx
          pkgs.re2
          pkgs.libgcc.lib
          pkgs.c-ares
          pkgs.icu
          pkgs.liburing
          # pkgs.hadoop # for hdfs3, required for --hdfs
          pkgs.libffi
          pkgs.openblasCompat
          pkgs.zlib
          pkgs.bzip2
          pkgs.libxml2
          pkgs.pkg-config
          pkgs.openssl

          pkgs.ccache
        ];

      cmakeFlags =
        pkgs:
        builtins.concatStringsSep " " [
          "-DANTLR4_JAR_LOCATION=$(echo ${pkgs.antlr4_9}/share/java/*.jar)"
          (lib.cmakeFeature "MLIR_DIR" "${(llvmPkgs pkgs).mlir.dev}/lib/cmake/mlir")
          (lib.cmakeFeature "MLIR_TABLEGEN_EXE" "${(llvmPkgs pkgs).tblgen}/bin/mlir-tblgen")
          (lib.cmakeFeature "MLIR_TABLEGEN_TARGET" "MLIR-TBLGen")
          (lib.cmakeFeature "CATCH_DIR" "${pkgs.catch2}/include")
        ];
    in
    {
      devShells = forEach (
        system: pkgs: {
          default = pkgs.mkShell.override { stdenv = pkgs.ccacheStdenv; } {
            packages = packages pkgs;
            hardeningDisable = [ "all" ];

            shellHook = ''
              export LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath (libraries pkgs)}:$LD_LIBRARY_PATH

              export EXTRA_CMAKE_FLAGS="${cmakeFlags pkgs}"
              export DAPHNE_ROOT=$PWD 
              export CC=${lib.getExe' pkgs.ccacheWrapper "cc"}
              export CXX=${lib.getExe' pkgs.ccacheWrapper "c++"}
            '';
          };
        }
      );
    };
}
