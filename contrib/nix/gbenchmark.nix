{
  gbenchmark,
  withPFM ? true,
  libpfm,
  lib,
}:
gbenchmark.overrideAttrs (old: {
  buildInputs = (old.buildInputs or [ ]) ++ (lib.optional withPFM libpfm);
  cmakeFlags =
    (old.cmakeFlags or [ ]) ++ (lib.optional withPFM (lib.cmakeBool "BENCHMARK_ENABLE_LIBPFM" true));
})
