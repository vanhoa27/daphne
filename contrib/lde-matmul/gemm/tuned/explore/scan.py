#!/usr/bin/env python3
"""Runs bench for every combination of tuning variables and prints products per
cycle, one row per combination and one column per case.

  ./scan.py GEMM_KC=256,384 GEMM_NC=240,480 -- --types=f32 --shapes=1000,2048

Rows run one after another on one core (PIN, default 11), since runs side by
side would share the L3 and the memory bandwidth. Builds bench if it is out of
date.
"""

import itertools
import os
import subprocess
import sys

split = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
variables = [(name, values.split(",")) for name, values in (a.split("=", 1) for a in sys.argv[1:split])]
options = sys.argv[split + 1 :]
binary = os.path.join(os.environ.get("GEMM_EXPLORE_OUT", f"/tmp/gemm-explore-{os.environ['USER']}"), "bench")
pin = os.environ.get("PIN", "11")
column = {"pc": 6, "gs": 7, "ghz": 5}[os.environ.get("SHOW", "pc")]

# Never time a binary that is older than the source.
build = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.sh"), "bench"]
subprocess.run([*build, "--types=f32", "--shapes=16", "--reps=1", "--time=0.001"], check=True, stdout=subprocess.DEVNULL)

best: dict[str, tuple[float, str]] = {}
header = False
for combination in itertools.product(*(values for _, values in variables)):
    env = os.environ | {name: value for (name, _), value in zip(variables, combination)}
    out = subprocess.run(
        ["taskset", "-c", pin, binary, "--reps=2", "--time=0.02", *options], env=env, capture_output=True, text=True, check=True
    ).stdout
    rows = [line.split() for line in out.splitlines()]
    cases = [f"{r[0]} {r[1]} {r[2]}" + (f" t{r[3]}" if r[3] != "1" else "") for r in rows]
    label = " ".join(f"{name.removeprefix('GEMM_')}={value}" for (name, _), value in zip(variables, combination))
    if not header:
        print(f"{'':28}" + "".join(f"{c.replace(' NN', ''):>20}" for c in cases))
        header = True
    print(f"{label:28}" + "".join(f"{float(r[column]):20.2f}" for r in rows), flush=True)
    for case, r in zip(cases, rows):
        if case not in best or float(r[column]) > best[case][0]:
            best[case] = (float(r[column]), label)
for case, (value, label) in best.items():
    print(f"best {case}: {value:.2f} at {label}")
