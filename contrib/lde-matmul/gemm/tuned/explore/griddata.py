#!/usr/bin/env python3
"""Times every division of a product among up to 24 threads, for cubes and random shapes.
The constants in chooseGrid are fitted to such data. Takes two minutes per type.

  ./griddata.py f32 [i8 ...] > data.json

Prints a list of [type, [M, N, K], [rows, columns], seconds]. The cores need about a second
of work to reach their full clock, so every run starts with some products that do not count.
"""

import json
import math
import os
import random
import subprocess
import sys

GRIDS = [(r, t // r) for t in (24, 12, 8, 6, 4, 3, 2, 1) for r in range(1, t + 1) if t % r == 0]
CUBES = [64, 80, 96, 112, 128, 144, 160, 176, 200, 224, 256, 288, 320, 360, 400, 450, 512, 600, 700, 800, 1000]
WARM_UP = [(700, 700, 700)] * 6

here = os.path.dirname(os.path.abspath(__file__))


def shapes(count, seed):
    rng = random.Random(seed)
    side = lambda: round(math.exp(rng.uniform(math.log(8), math.log(2000))))
    found = [(n, n, n) for n in CUBES]
    while len(found) < count:
        shape = (side(), side(), side())
        if 3e5 <= math.prod(shape) <= 2e8:
            found.append(shape)
    return found


def times(name, grid, wanted):
    env = os.environ | {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores", "OMP_NUM_THREADS": "24"}
    env |= {"GEMM_ROWS": str(grid[0]), "GEMM_THREADS": str(grid[0] * grid[1])}
    listed = ",".join("x".join(map(str, s)) for s in WARM_UP + wanted)
    command = ["taskset", "-c", "0-23", os.path.join(here, "run.sh"), "bench", f"--types={name}", f"--shapes={listed}"]
    out = subprocess.run([*command, "--threads=24", "--time=0.003", "--reps=4"], env=env, capture_output=True, text=True, check=True)
    return [float(line.split()[4]) for line in out.stdout.splitlines()[len(WARM_UP) :]]


wanted = shapes(85, seed=77)
print(
    json.dumps(
        [
            [name, shape, grid, seconds]
            for name in sys.argv[1:]
            for grid in GRIDS
            for shape, seconds in zip(wanted, map(min, zip(times(name, grid, wanted), times(name, grid, wanted))))
        ]
    )
)
