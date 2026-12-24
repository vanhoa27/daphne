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
      inherit (nixpkgs) lib;

      forEach = lambda: lib.genAttrs [ "x86_64-linux" ] (system: lambda nixpkgs.legacyPackages.${system});

      packages =
        pkgs:
        [
          pkgs.clang-tools
          pkgs.cmakeCurses
          pkgs.compdb
          pkgs.gdb
          pkgs.hyperfine
          self.packages.${pkgs.stdenv.hostPlatform.system}.papi-cat
          pkgs.uv
          pkgs.duckdb

          self.packages.${pkgs.stdenv.hostPlatform.system}.gbenchmark
          self.packages.${pkgs.stdenv.hostPlatform.system}.gbenchmark-scripts

          (pkgs.python3.withPackages (ps: [
            ps.numpy
            ps.jinja2
            ps.pandas
            ps.matplotlib
            ps.pydantic
            ps.click
          ]))
        ]
        ++ (libraries pkgs);

      llvmPkgs = pkgs: {
        inherit (nixpkgs-llvm.legacyPackages.${pkgs.stdenv.hostPlatform.system}.llvmPackages_21)
          llvm
          tblgen
          mlir
          ;
      };

      # pkgs.hadoop # for hdfs3, required for --hdfs, not yet tested
      libraries = pkgs: (builtins.attrValues (llvmPkgs pkgs)) ++ [ pkgs.ccache ];
    in
    {
      packages = forEach (pkgs: {
        default = pkgs.callPackage ./contrib/nix/package.nix (llvmPkgs pkgs);
        papi-cat = pkgs.callPackage ./contrib/nix/cat.nix { };
        gbenchmark = pkgs.callPackage ./contrib/nix/gbenchmark.nix { };
        gbenchmark-scripts = pkgs.callPackage ./contrib/nix/gbenchmark-scripts.nix { };
        # References for contrib/microbenchmarks/gemm_bench. Not in the dev shell,
        # because neither is in the binary cache: both take long to get.
        openblas-avx512 = pkgs.openblasCompat.override { enableAVX512 = true; };
        mkl =
          (import nixpkgs {
            inherit (pkgs.stdenv.hostPlatform) system;
            config.allowUnfreePredicate = pkg: lib.getName pkg == "mkl";
          }).mkl;
      });
      devShells = forEach (pkgs: {
        default = pkgs.mkShell.override { stdenv = pkgs.ccacheStdenv; } {
          inputsFrom = [ self.packages.${pkgs.stdenv.hostPlatform.system}.default ];
          packages = packages pkgs;
          hardeningDisable = [ "all" ];

          shellHook = ''
            export LD_LIBRARY_PATH=${
              lib.makeLibraryPath self.packages.${pkgs.stdenv.hostPlatform.system}.default.buildInputs
            }:$LD_LIBRARY_PATH
            export LD_LIBRARY_PATH=${
              lib.makeLibraryPath self.packages.${pkgs.stdenv.hostPlatform.system}.default.nativeBuildInputs
            }:$LD_LIBRARY_PATH

            export EXTRA_CMAKE_FLAGS="${
              builtins.concatStringsSep " " self.packages.${pkgs.stdenv.hostPlatform.system}.default.cmakeFlags
            }"
            export PAPI_OUTPUT_DIRECTORY="$(git rev-parse --show-toplevel)/papi_hl_output" 
            export DAPHNE_ROOT="$(git rev-parse --show-toplevel)" 
            export CC=${lib.getExe' pkgs.ccacheWrapper "cc"}
            export CXX=${lib.getExe' pkgs.ccacheWrapper "c++"}
            export DAPHNELIB_DIR_PATH="$(git rev-parse --show-toplevel)/lib"
          '';
        };
      });
    };
}
