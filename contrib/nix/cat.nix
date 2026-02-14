{ papi, stdenv }:
stdenv.mkDerivation {
  inherit (papi) src version;

  pname = "papi-counter-analysis-toolkit";

  makeFlags = [ "PAPIDIR=${papi}" ];

  setSourceRoot = ''
    sourceRoot=$(echo */src/counter_analysis_toolkit)
  '';

  installPhase = ''
    mkdir -p $out/bin
    cp cat_collect $out/bin
  '';
}
