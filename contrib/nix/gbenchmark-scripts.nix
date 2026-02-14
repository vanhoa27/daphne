{
  lib,
  python3Packages,
  fetchFromGitHub,
}:
python3Packages.buildPythonApplication rec {
  pname = "gbenchmark-scripts";
  version = "1.9.5";
  pyproject = true;

  src = fetchFromGitHub {
    owner = "google";
    repo = "benchmark";
    rev = "v${version}";
    hash = "sha256-P7wJcKkIBoWtN9FCRticpBzYbEZPq71a0iW/2oDTZRU=";

    # rootDir = "tools";
  };

  sourceRoot = "${src.name}/tools";

  # rootDir = "tools";
  patches = [ ./0001-chore-python-packaging-for-tools.patch ];

  build-system = [ python3Packages.setuptools ];

  dependencies = with python3Packages; [
    numpy
    scipy
  ];

  meta = {
    description = "Microbenchmark support library";
    homepage = "https://github.com/google/benchmark";
    license = lib.licenses.asl20;
    platforms = lib.platforms.linux ++ lib.platforms.darwin ++ lib.platforms.freebsd;
    maintainers = [ ];
  };
}
