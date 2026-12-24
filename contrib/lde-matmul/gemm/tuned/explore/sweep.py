#!/usr/bin/env python3
"""Speedup over v1 on shapes the judge does not use, through the real libraries.

  ./sweep.py [--threads=1] [--trans=NN] [--types=float,int8_t] [shape ...]

Prints one row per shape and one column per type, the worst cases last. Needs the
judge's build (gemm_bench); rebuilds the tuned library first.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from math import exp, log
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
SHAPES = (
    "16 32 48 64 100 128 200 300 500 700 1500 "
    "8x1500x1500 1500x8x1500 1500x1500x8 16x1500x1500 1500x16x1500 1500x1500x16 "
    "32x1500x1500 1500x32x1500 1500x1500x32 128x1500x1500 1500x128x1500 1500x1500x128 "
    "1x1500x1500 1500x1x1500 1500x1500x1 100x100x2000 100x2000x100 2000x100x100"
)
options = {"threads": "1", "trans": "NN", "types": "float,double,int8_t,int32_t,int64_t", "reps": "3"}
shapes = []
for arg in sys.argv[1:]:
    if match := re.fullmatch(r"--(\w+)=(.*)", arg):
        options[match[1]] = match[2]
    else:
        shapes.append(arg)
shapes = shapes or SHAPES.split()
types = options["types"].split(",")
subprocess.run(["cmake", "--build", ROOT / "build", "--target", "gemm_tuned"], check=True, stdout=subprocess.DEVNULL)

cpus = "11" if options["threads"] == "1" else "0-23"
with tempfile.NamedTemporaryFile(suffix=".json") as out:
    subprocess.run(
        ["taskset", "-c", cpus, ROOT / "build/contrib/microbenchmarks/gemm_bench", f"--gemm_shapes={','.join(shapes)}"]
        + [f"--gemm_threads={options['threads']}", "--benchmark_min_warmup_time=0", "--benchmark_min_time=0.01s"]
        + [f"--benchmark_repetitions={options['reps']}", f"--benchmark_out={out.name}", "--benchmark_out_format=json"]
        + [f"--benchmark_filter=/gemm_(blis_lhs_per_thread|tuned)_({options['trans'].replace(',', '|')})__({'|'.join(types)})/"],
        check=True, capture_output=True, env=os.environ | {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"},
    )
    runs = json.load(open(out.name))["benchmarks"]

best: dict[tuple, float] = {}
for b in runs:
    if b.get("error_occurred"):
        # The check is too strict for double if K is small: it flags v1 as well.
        if "gemm_tuned" in b["run_name"]:
            print(f"{b['error_message']} in {b['run_name']}")
        continue
    if b["run_type"] == "iteration":
        kernel, vt = b["run_name"].split("/")[1].split("__")
        series, trans = kernel.rsplit("_", 1)
        key = (series.removeprefix("gemm_") == "tuned", trans, vt, f"{b['M']:.0f}x{b['N']:.0f}x{b['K']:.0f}")
        best[key] = min(b["real_time"], best.get(key, float("inf")))

print(f"{'':20}" + "".join(f"{t:>18}" for t in types) + "    over v1 (G/s)")
rows = []
for shape in dict.fromkeys(k[3] for k in best):
    for trans in options["trans"].split(","):
        both = [t for t in types if (True, trans, t, shape) in best and (False, trans, t, shape) in best]
        if not both:
            continue
        ratio = {t: best[False, trans, t, shape] / best[True, trans, t, shape] for t in both}
        m, n, k = map(int, shape.split("x"))
        cells = "".join(
            f"{ratio[t]:9.2f} ({2 * m * n * k / best[True, trans, t, shape]:6.1f})" if t in both else f"{'-':>18}"
            for t in types
        )
        rows.append((min(ratio.values()), f"{shape:17}{trans:3}{cells}", ratio))
for _, line, _ in sorted(rows, key=lambda r: -r[0]):
    print(line)
for t in types:
    values = [r[2][t] for r in rows if t in r[2]]
    print(f"geomean {t}: {exp(sum(map(log, values)) / len(values)):.2f}")
