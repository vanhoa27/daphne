#!/usr/bin/env python3
"""How good chooseGrid() divides random products among threads: times its choice and
random other divisions, and lists where it is furthest from the best of them.

  ./grids.py f32,i64 [shapes] [seed]          needs all cores of THREADS (default 24)

A division is rows,cols,depths of threads: C is cut into rows x cols tiles, and the inner
indices of each into depths.
"""

import math
import os
import random
import subprocess
import sys

THREADS = int(os.environ.get("THREADS", 24))
here = os.path.dirname(os.path.abspath(__file__))
binary = os.path.join(os.environ.get("GEMM_EXPLORE_OUT", f"/tmp/gemm-explore-{os.environ['USER']}"), "bench")
base = os.environ | {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": str(THREADS)}


def seconds(name, shape, division=None):
    env = dict(base)
    if division:
        rows, cols, depths = division
        env |= {"GEMM_THREADS": str(rows * cols * depths), "GEMM_ROWS": str(rows), "GEMM_DEPTHS": str(depths)}
    command = ["taskset", "-c", f"0-{THREADS - 1}", binary, f"--types={name}", "--shapes=" + "x".join(map(str, shape))]
    out = subprocess.run([*command, f"--threads={THREADS}", "--time=0.015", "--reps=4"], env=env, capture_output=True, text=True, check=True)
    return float(out.stdout.split()[4])


def divisions(shape):
    for threads in {THREADS, THREADS // 2}:
        for rows in range(1, threads + 1):
            for cols in range(1, threads // rows + 1):
                depths = threads // rows // cols
                if rows * cols * depths == threads and shape[0] >= 4 * rows and shape[1] >= 8 * cols and shape[2] >= 48 * depths:
                    yield rows, cols, depths


subprocess.run([os.path.join(here, "run.sh"), "bench", "--types=f32", "--shapes=16", "--reps=1", "--time=0.001"], check=True, stdout=subprocess.DEVNULL)
names, count, seed = sys.argv[1], int((sys.argv[2:] + ["20"])[0]), int((sys.argv[3:] + ["1"])[0])
for name in names.split(","):
    rng = random.Random(seed)
    size = lambda low, high: round(math.exp(rng.uniform(math.log(low), math.log(high))))
    found = []
    while len(found) < count:
        shape = size(20, 8000), size(20, 8000), size(50, 15000)
        if not 1e7 <= math.prod(shape) <= 1e10:
            continue
        possible = list(divisions(shape))
        times = {d: seconds(name, shape, d) for d in rng.sample(possible, min(12, len(possible)))}
        chosen = seconds(name, shape)
        best = min(times, key=times.get)
        found.append((min(1.0, times[best] / chosen), "x".join(map(str, shape)), best))
    average = math.exp(sum(math.log(f[0]) for f in found) / count)
    print(f"{name}: the choice reaches {average:.3f} of the best division on {count} shapes")
    for reached, shape, best in sorted(found)[:5]:
        print(f"  {reached:.2f} at {shape}, better is {','.join(map(str, best))}")
