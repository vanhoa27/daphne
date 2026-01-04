import csv
import json
import sys
import click
from os import path
from typing import Literal, Optional
import numpy as np

ValueType = Literal["f64", "f32", "ui32", "ui64"]

vts = {
    # map between daphne and numpy data types
    "f64": np.dtype("float64"),
    "f32": np.dtype("float32"),
    "ui32": np.dtype("uint32"),
    "ui64": np.dtype("uint64"),
}


class MatrixMetadata:
    numRows: int
    numCols: int
    valueType: ValueType
    numNonZeros: int


@click.command()
@click.option("--dim", type=int, default=4096, help="Number of rows and cols.")
@click.option(
    "--vt",
    default="f32",
    type=click.Choice(vts.keys()),
    help="value type",
)
@click.option(
    "--meta-out",
    default=path.join(path.dirname(sys.argv[0]), "bench.csv.meta"),
    type=click.File(mode="w", encoding="utf-8"),
    help="metadata output path",
)
@click.option(
    "--data-out",
    default=path.join(path.dirname(sys.argv[0]), "bench.csv"),
    type=click.File(mode="w", encoding="utf-8"),
    help="matrix data output path",
)
@click.option(
    "--rng-seed",
    default=None,
    type=Optional[int],
    help="seed for rng (default: random seed)",
)
def generate(dim: int, vt: str, data_out, meta_out, rng_seed: Optional[int]):
    """generate csv with metadata for daphne for provided matrix parameters"""
    rng = np.random.default_rng(rng_seed)
    writer = csv.writer(data_out, delimiter=",", quoting=csv.QUOTE_MINIMAL)
    non_zeroes = 0

    for _ in range(dim):
        mat = rng.random([1, dim], dtype=vts[vt])
        non_zeroes += dim - np.count_nonzero(mat)
        writer.writerow(mat[0])

    json.dump(
        {
            "numRows": dim,
            "numCols": dim,
            "valueType": vt,
            "numNonZeros": int(non_zeroes),
        },
        meta_out,
    )

    print(
        f"Generated a |{vt}^({dim},{dim})|={dim**2} matrix ({((vts[vt].itemsize  * dim**2) / 8) * 10**(-6)} MB)"
    )


if __name__ == "__main__":
    generate()
