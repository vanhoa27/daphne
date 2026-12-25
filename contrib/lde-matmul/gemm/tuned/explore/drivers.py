#!/usr/bin/env python3
"""Measures which driver is the fastest for up to 128 rows and writes the table that
choose.hpp uses. Takes about half an hour. Every group of shapes gets the driver that
loses the least against the best one, summed over the group.

The shapes are random. A grid of round numbers hides that some drivers are only fast
for depths or rows that fill whole registers.

  ./drivers.py > ../fastest.hpp
  ./drivers.py f32 i32              only for these types
  KEEP=dir ./drivers.py             keeps the times in dir and measures only what is missing
  ./drivers.py --check f32 7        how good the present choice is, on 7 x 40 random shapes

PIN is the core to run on, default 11.
"""

import collections
import json
import math
import os
import random
import subprocess
import sys

TYPES = {"f32": ("float", 4), "f64": ("double", 8), "i32": ("uint32_t", 4), "i64": ("uint64_t", 8)}
DRIVERS = {"d": 2, "s": 3, "w": 4, "p": 5}  # see enum Driver
ROWS = [3, 5, 6, 8, 10, 13, 16, 19, 22, 24, 28, 32, 40, 48, 56, 64, 80, 96, 128]
SIZES = [900 << 10, 5 << 20, 16 << 20]
LONG_ROW, COLLIDING = 300, 512
# Above the first limit, only the drivers that have a chance are timed.
FEW_PRODUCTS, MOST_PRODUCTS = 3e8, 1.6e9

here = os.path.dirname(os.path.abspath(__file__))
binary = os.path.join(os.environ.get("GEMM_EXPLORE_OUT", f"/tmp/gemm-explore-{os.environ['USER']}"), "bench")


def cycles(name, shapes, driver, variable, rounds=2):
    """Best cycles of every shape with a certain driver, 0 being the present choice."""
    best = {}
    env = os.environ | {variable: str(driver), "OMP_NUM_THREADS": "1"}
    for _ in range(rounds):
        for start in range(0, len(shapes), 500):
            part = ",".join("x".join(map(str, s)) for s in shapes[start : start + 500])
            command = ["taskset", "-c", os.environ.get("PIN", "11"), binary, f"--types={name}", f"--shapes={part}"]
            out = subprocess.run([*command, "--time=0.0015", "--reps=2"], env=env, capture_output=True, text=True, check=True)
            for line in out.stdout.splitlines():
                fields = line.split()
                shape = tuple(map(int, fields[2].split("x")))
                best[shape] = min(best.get(shape, math.inf), float(fields[4]) * float(fields[5]) * 1e9)
    return best


def group(size, shape):
    M, N, K = shape
    kind = 0 if N < LONG_ROW else 2 if N * size % COLLIDING == 0 else 1
    return kind, sum(N * K * size >= s for s in SIZES), sum(M > r for r in ROWS)


def random_shapes(size, count, seed):
    """Rows evenly up to 128, columns and bytes of B evenly on a logarithmic scale. In
    every third one, rows of B collide."""
    rng = random.Random(seed)
    shapes = set()
    while len(shapes) < count:
        m = rng.randint(2, 128)
        n = round(math.exp(rng.uniform(math.log(50), math.log(5000))))
        if len(shapes) % 3 == 0:
            n = max(1, round(n * size / COLLIDING)) * COLLIDING // size
        k = round(math.exp(rng.uniform(math.log(16 << 10), math.log(60 << 20))) / size / n)
        if 1 <= k <= 20000 and m * n * k <= MOST_PRODUCTS:
            shapes.add((m, n, k))
    return sorted(shapes)


def geomean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def measure(name, shapes, variable):
    """GEMM_DRIVER forces a driver for all shapes, GEMM_FASTEST only where the table would
    decide. Then other shapes take the same time with any driver, and do not count."""
    small = [s for s in shapes if math.prod(s) <= FEW_PRODUCTS]
    found = {letter: cycles(name, shapes if letter in "wp" else small, number, variable) for letter, number in DRIVERS.items()}
    return {s: {letter: found[letter].get(s, 1e30) for letter in DRIVERS} for s in shapes}


def table(name, size):
    shapes = random_shapes(size, 4000, seed=1)
    kept = os.path.join(os.environ.get("KEEP", ""), f"drivers-{name}.json")
    if "KEEP" in os.environ and os.path.exists(kept):
        with open(kept) as file:
            timed = {tuple(shape): times for shape, times in json.load(file)}
    else:
        timed = {}
    if missing := [s for s in shapes if s not in timed]:
        timed |= measure(name, missing, "GEMM_FASTEST")
        if "KEEP" in os.environ:
            with open(kept, "w") as file:
                json.dump(list(timed.items()), file)
    loss = collections.defaultdict(lambda: dict.fromkeys(DRIVERS, 0.0))
    for shape, times in timed.items():
        for letter, time in times.items():
            # Squared, too: rather a small loss everywhere than sometimes a large one.
            lost = math.log(time / min(times.values()))
            loss[group(size, shape)][letter] += lost + 2 * lost**2
    # Neighbouring groups of rows count a little. That halves the number of bad choices,
    # which come from groups with few shapes.
    best = {}
    for kind, s, r in list(loss):
        near = [(loss[kind, s, q], 1.0 if q == r else 0.1) for q in (r - 1, r, r + 1) if (kind, s, q) in loss]
        best[kind, s, r] = min(DRIVERS, key=lambda letter: sum(weight * l[letter] for l, weight in near))
    words = [["".join(best.get((kind, s, r), "p") for r in range(len(ROWS))) for s in range(4)] for kind in range(3)]
    reached = [min(times.values()) / times[best[group(size, s)]] for s, times in timed.items()]
    print(f"{name}: {len(shapes)} shapes, {geomean(reached):.3f} of the fastest driver, {min(reached):.2f} at worst", file=sys.stderr)
    return words, geomean(reached)


def write(names):
    print("// Written by explore/drivers.py. See choose.hpp for the meaning.")
    for name in names:
        cpp, size = TYPES[name]
        words, reached = table(name, size)
        print(f"// {reached:.3f} of the speed of the fastest driver, on average.")
        rows = ",\n    ".join("{" + ", ".join(f'"{w}"' for w in kind) + "}" for kind in words)
        print(f"template <> inline constexpr Fastest FASTEST<{cpp}> = {{\n    {rows}}};")


def check(name, count):
    size = TYPES[name][1]
    rng = random.Random(count)
    shapes = []
    while len(shapes) < 40 * count:
        m, n = round(math.exp(rng.uniform(math.log(2), math.log(150)))), round(math.exp(rng.uniform(math.log(40), math.log(5000))))
        k = round(math.exp(rng.uniform(math.log(8), math.log(6000))))
        if m * n * k <= FEW_PRODUCTS:
            shapes.append((m, n, k))
    timed = measure(name, shapes, "GEMM_DRIVER")
    now = cycles(name, shapes, 0, "GEMM_DRIVER")
    reached = sorted((min(times.values()) / now[s], s, min(times, key=times.get)) for s, times in timed.items())
    print(f"{name}: {geomean([r[0] for r in reached]):.3f} of the fastest driver on {len(shapes)} random shapes")
    for speed, (m, n, k), letter in reached[:12]:
        print(f"  {speed:.2f} at {m}x{n}x{k} ({n * k * size >> 10} KiB of B), better is {letter}")


subprocess.run([os.path.join(here, "run.sh"), "bench", "--types=f32", "--shapes=16", "--reps=1", "--time=0.001"], check=True, stdout=subprocess.DEVNULL)
if "--check" in sys.argv:
    check(sys.argv[2], int(sys.argv[3]))
else:
    write(sys.argv[1:] or TYPES)
