import logging
import pathlib
import sqlite3
import subprocess
import sys
import tempfile
from os import environ, getcwd, getenv, listdir, path

import bench_utils
import click
from bench_utils.db import Run, Sample, Variant
from bench_utils.schema import HyperfineOutput, PapiResult


@click.group()
def bench():
    """Benchmark runner"""
    logging.basicConfig(level=logging.DEBUG)


@bench.command()
@click.option(
    "--db",
    default=path.join(path.dirname(sys.argv[0]), "bench.db"),
    type=click.Path(path_type=pathlib.Path),
    help="sqlite db path",
)
@click.option(
    "--run",
    type=int,
    help="run id to render",
)
def render(db: pathlib.Path, data_dir: pathlib.Path):
    """generate graphs from database"""
    print("db", db)
    conn = sqlite3.connect(db)
    cur = conn.cursor()
    bench_utils.db.setup_tables(cur)

    # TODO:
    #
    #

    conn.close()


@bench.command()
@click.option(
    "--db",
    default=path.join(path.dirname(sys.argv[0]), "bench.db"),
    type=click.Path(path_type=pathlib.Path),
    help="sqlite db path",
)
def list_runs(db: pathlib.Path):
    """list runs in database"""
    conn = sqlite3.connect(db)
    cur = conn.cursor()
    bench_utils.db.setup_tables(cur)

    for id, kernel, name, iter in cur.execute(
        """
        select
            runs.id, variants.kernel, samples.name, count(hyperfine_measurements.id)
        from runs
            join variants on runs.variant = variants.id
            join samples on runs.sample = samples.id
            join hyperfine_measurement_groups on hyperfine_measurement_groups.run = runs.id
            join hyperfine_measurements on hyperfine_measurements.group_id = hyperfine_measurement_groups.id
        group by runs.id
        """
    ).fetchall():
        print(f"run: {id} {kernel} {name} {iter}")

    conn.close()


@bench.command()
@click.option(
    "--db",
    default=path.join(path.dirname(sys.argv[0]), "bench.db"),
    type=click.Path(path_type=pathlib.Path),
    help="sqlite db path",
)
@click.option(
    "--script",
    type=click.Path(path_type=pathlib.Path, exists=True),
    help="the DSL script to test",
    required=True,
)
@click.option(
    "--kernel",
    help="kernel under test",
    required=True,
)
@click.option(
    "--data-dir",
    default=getenv("PAPI_OUTPUT_DIRECTORY", getcwd()),
    type=click.Path(path_type=pathlib.Path),
    help="path where papi measurements are collected (default: $PAPI_OUTPUT_DIRECTORY)",
)
@click.option(
    "--warmup",
    default=3,
    type=int,
    help="number of warmup runs for hyperfine",
)
@click.option(
    "--min-iters",
    default=30,
    type=int,
    help="minimal number of hyperfine iterations",
)
@click.argument(
    "COMMAND",
    nargs=-1,
    # help="command to run with hyperfine",
)
def run(
    db: pathlib.Path,
    script: pathlib.Path,
    kernel: str,
    min_iters: int,
    warmup: int,
    data_dir: pathlib.Path,
    command: tuple[str],
):
    """orchestrate hyperfine and papi"""
    # perform setup of DB and run
    logger = logging.getLogger("runner")
    logger.info("Working on %s", db)
    conn = sqlite3.connect(db)
    cur = conn.cursor()
    bench_utils.db.setup_tables(cur)
    run = Run(Variant(kernel), Sample(str(script)))
    run.create(logger, cur)

    logger.info("Starting run %d", run.id)

    # construct output buffers and dispatch command
    hyperfine_file = tempfile.NamedTemporaryFile(
        "r", encoding="utf-8", prefix="daphne-hyperfine-"
    )
    papi_dir = tempfile.TemporaryDirectory(dir=data_dir)

    # TODO: use a cleaner way to join the args here
    subprocess.check_call(
        [
            "hyperfine",
            "--warmup",
            str(warmup),
            "--min-runs",
            str(min_iters),
            "--export-json",
            hyperfine_file.name,
            " ".join(command),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environ.copy() | {"PAPI_OUTPUT_DIRECTORY": papi_dir.name},
    )

    # load hyperfine results
    result = HyperfineOutput.model_validate_json(hyperfine_file.read())
    run.ingest_hyperfine(logger, cur, result)
    hyperfine_file.close()

    # load papi results
    for dir in listdir(papi_dir.name):
        logger.info("papi subdir %s", dir)
        if dir.startswith("papi_hl_output"):
            papi_iter_dir = pathlib.Path(papi_dir.name) / dir
            for file in listdir(papi_iter_dir):
                if file.endswith(".json") and file.startswith("rank"):
                    filepath = papi_iter_dir / file
                    run.ingest_papi(
                        cur, PapiResult.model_validate_json(filepath.read_text())
                    )

    papi_dir.cleanup()

    conn.commit()
    cur.close()
    conn.close()


if __name__ == "__main__":
    bench()
