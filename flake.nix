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

      forEach =
        lambda:
        lib.genAttrs [ "x86_64-linux" "aarch64-linux" ] (system: lambda nixpkgs.legacyPackages.${system});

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
          pkgs.cmakeCurses
          pkgs.compdb
          pkgs.gdb
          self.packages.${pkgs.stdenv.hostPlatform.system}.papi-cat

          (pkgs.python3.withPackages (ps: [
            ps.numpy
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
            export DAPHNE_ROOT="$PWD" 
            export CC=${lib.getExe' pkgs.ccacheWrapper "cc"}
            export CXX=${lib.getExe' pkgs.ccacheWrapper "c++"}
          '';
        };
      });
    };
}
