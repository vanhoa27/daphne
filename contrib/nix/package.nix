{
  stdenv,
  debug ? true,
  io_uring ? true,
  target ? "all",
  withProfiling ? true,
  lib,

  # llvm component placeholders
  llvm,
  mlir,
  tblgen,

  # general build tooling
  cmake,
  mold,
  bintools,
  gnumake,
  lbzip2,
  ninja,
  re2c,
  pkg-config,
  ncurses,
  python3,
  antlr4_9,
  jre_minimal, # antlr
  # libraries
  grpc,
  protobuf_30,
  abseil-cpp,
  papi, # only used when withProfiling = true
  libffi,
  openblas,
  zlib,
  bzip2,
  libxml2,
  openssl,
  nlohmann_json,
  fmt_11,
  catch2,
  spdlog,
  utf8cpp, # transitive dep of antlr4_9
  hwloc,
  eigen, # ~ eigen3
  arrow-cpp,
  libuuid,
  libcxx,
  re2,
  libgcc,
  c-ares,
  icu,
  liburing,
}:
let
  antlr_runtime = (
    antlr4_9.runtime.cpp.overrideAttrs (old: {
      cmakeFlags = (old.cmakeFlags or [ ]) ++ [
        # include cmake install files
        (lib.cmakeBool "ANTLR4_INSTALL" true)
      ];
    })
  );
  spdlog' = spdlog.override { fmt = fmt_11; };
in
stdenv.mkDerivation (finalAttrs: {
  name = "daphne";
  src = ../../.;

  nativeBuildInputs = [
    ncurses # some stuff uses tput
    bintools
    cmake
    gnumake
    lbzip2
    ninja
    re2c
    jre_minimal
    pkg-config
    antlr4_9
    llvm
    tblgen
    python3
  ];

  buildInputs = [
    (grpc.override { protobuf = protobuf_30; })
    protobuf_30
    abseil-cpp
    libffi
    (openblas.override {
      target = "ZEN"; # optimize for ZEN
    })
    zlib
    bzip2
    libxml2
    openssl
    utf8cpp
    nlohmann_json
    fmt_11
    catch2
    antlr_runtime
    spdlog'

    hwloc
    eigen # ~ eigen3
    (arrow-cpp.override { protobuf_31 = protobuf_30; })
    libuuid
    libcxx
    re2
    libgcc.lib
    c-ares
    icu
    llvm
    mlir

    mold
  ]
  ++ (lib.optional io_uring liburing)
  ++ (lib.optional withProfiling papi);

  # let build.sh take over the cmake invocation,
  # we want to incrementally adopt the existing structure and not recreate it
  dontUseCmakeConfigure = true;
  cmakeFlags = [
    # NOTE: the $(...) expression is escaped by lib.cmake*
    # however we specifically want to use it for glob expansion here
    "-DANTLR4_JAR_LOCATION=$(echo ${antlr4_9}/share/java/*.jar)"
    (lib.cmakeFeature "MLIR_DIR" "${mlir.dev}/lib/cmake/mlir")
    (lib.cmakeFeature "MLIR_TABLEGEN_EXE" "${tblgen}/bin/mlir-tblgen")
    (lib.cmakeFeature "MLIR_TABLEGEN_TARGET" "MLIR-TBLGen")
    (lib.cmakeFeature "CATCH_DIR" "${catch2}/include")
    (lib.cmakeBool "NIX_BUILD" true)
  ];

  buildPhase = ''
    export EXTRA_CMAKE_FLAGS="${builtins.concatStringsSep " " finalAttrs.cmakeFlags}"
    export DAPHNE_ROOT="$out" 

    bash build.sh --no-deps --target "${target}" --no-fancy \
      ${lib.optionalString debug "--debug"} ${lib.optionalString (!withProfiling) "--no-papi"} \
      ${lib.optionalString io_uring "--io-uring"}
  '';

  installPhase = ''
    mkdir -p $out
    cp -r bin lib $out
  '';
})
