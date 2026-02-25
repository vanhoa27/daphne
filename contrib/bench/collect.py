import logging
import pathlib
import re
import secrets
import subprocess
import sys
import tempfile
from os import environ, getcwd, getenv, listdir, path
from typing import Literal

import click
import matplotlib.pyplot as plt
from jinja2 import Environment, PackageLoader

import bench_utils
from bench_utils.db import Run, Sample, Variant
from bench_utils.schema import GoogleBenchmarkResult, HyperfineOutput, PapiResult


@click.group()
@click.option(
    "--log-level",
    default=logging.getLevelName(logging.DEBUG),
    type=click.Choice(logging.getLevelNamesMapping().keys()),
    help="log level",
)
@click.option(
    "--db",
    default=path.join(path.dirname(sys.argv[0]), "bench.db"),
    type=click.Path(path_type=pathlib.Path),
    help="sqlite db path",
)
@click.pass_context
def bench(ctx: click.Context, log_level: str, db: pathlib.Path):
    """Benchmark runner"""

    logging.basicConfig(
        level=logging.getLevelNamesMapping().get(
            log_level, logging.getLevelName(logging.DEBUG)
        )
    )

    # init db
    ctx.meta["conn"] = bench_utils.db.load_db(db)


@bench.command()
@click.option(
    "--format",
    type=click.Choice(("gbench",)),
    default="gbench",
    help="type of input format",
)
@click.option(
    "--run",
    type=str,
    help="name of run to add entries too",
    required=True,
)
@click.argument(
    "FILE",
    type=click.File("r"),
)
@click.pass_context
def ingest(
    ctx: click.Context,
    file,
    format: Literal["gbench"],
    run: str,
):
    """import data from benchmarks into run database"""
    conn, cur, logger = bench_utils.db.load_db_ctx(ctx)

    if format == "gbench":
        model = GoogleBenchmarkResult.model_validate_json(file.read())

    run_obj = Run(
        Variant(model.context.library_build_type + "-" + model.context.library_version),
        Sample(model.context.executable),
        run,
    )
    run_obj.create(logger, cur)

    for entry in model.benchmarks:
        run_obj.ingest_gbench(cur, entry)

    logger.info("collected %d entries", len(model.benchmarks))

    # commit all pending transactions
    conn.commit()

    # close SQLite connections
    cur.close()
    conn.close()


@bench.command()
@click.option(
    "--render-type",
    type=click.Choice("cycles"),
    help="type of chart to render for comparison",
)
@click.option(
    "--outfile",
    type=click.File("wb+"),
    help="output file",
)
@click.argument(
    "KERNEL",
    type=str,
    nargs=-1,
)
@click.pass_context
def render(ctx: click.Context, kernel: tuple[str], render_type: str, outfile):
    """generate graphs from database"""
    conn, cur, logger = bench_utils.db.load_db_ctx(ctx)

    # collect run names
    ungrouped_runs = cur.execute(
        "select distinct name from runs where name glob '*-[0-9]'"
    ).fetchall()

    runs: dict[str, list[int]] = {}

    regex = re.compile(r"^(.*)-([0-9])+$")

    for (run,) in ungrouped_runs:
        match = regex.search(run)
        if match:
            run_name, run_size = match.group(1), int(match.group(2))
            run_sizes = runs.get(run_name)
            if run_sizes is not None:
                run_sizes.append(run_size)
            else:
                runs[run_name] = [run_size]
                logger.debug("found kernel %s", run_name)

    # filter kernels, if found
    if len(kernel) > 0:
        runs = {k: runs[k] for k in kernel if k in runs}
        if len(runs) < len(kernel):
            logger.warn("some kernels were not found")

    # construct table
    prefix = "gemm"
    q = """
    SELECT r.name, AVG(p.cycles)
    FROM papi_measurements p
    JOIN runs r ON p.run = r.id
    WHERE r.name GLOB ?
    GROUP BY r.name
    ORDER BY r.name
    """

    dash_patterns = [
        (4, 2),  # dashed
        (1, 1),  # dotted
        (3, 3, 1, 3),  # dash-dot
        (None, None),  # solid
    ]

    fig, ax = plt.subplots()
    for r, (prefix, matrix_sizes) in enumerate(runs.items()):
        print(f"searching for {prefix} {matrix_sizes}")
        raw = cur.execute(q, [f"{prefix}-[0-9]*"]).fetchall()
        data = {name: cycles for name, cycles in raw}

        x, y = [], []
        for i in matrix_sizes:
            name = f"{prefix}-{i}"
            if name in data:
                y.append(i)
                x.append(data[name] / 1_000_000)
                print(
                    prefix,
                    data[name] / 1_000_000,
                    (prefix[:5] + "..") if len(prefix) > 5 else prefix,
                )

        ax.plot(
            x,
            y,
            marker="o",
            label=prefix,
            dashes=dash_patterns[r % len(dash_patterns)],
        )

    ax.set_ylabel("matrix size (2^i)")
    ax.set_xlabel("avg cycles (in millions)")
    ax.legend(loc="lower right")
    if len(kernel) > 0:
        plt.title(" and ".join(kernel))
        # plt.title("built-in gemv and custom gemv")
    plt.savefig(outfile, dpi=300, bbox_inches="tight", transparent=True)
    plt.close()

    cur.close()
    conn.close()


@bench.command()
@click.option(
    "--template",
    type=click.Path(dir_okay=False, path_type=pathlib.Path),
    help="template to render",
)
@click.option(
    "--func",
    type=str,
    help="function in template",
)
@click.option(
    "--rows",
    type=int,
    default=1024,
    help="rows of matrix",
)
@click.option(
    "--cols",
    type=int,
    default=1024,
    help="rows of matrix",
)
@click.option(
    "--min",
    type=float,
    default=0.0,
    help="min of values in matrix",
)
@click.option(
    "--max",
    type=float,
    default=1.0,
    help="max of values in matrix",
)
@click.option(
    "--out",
    type=click.File(mode="w+"),
    default=1.0,
    help="max of values in matrix",
)
@click.option(
    "--data-type",
    type=click.Choice(("f32", "f64", "ui8")),
    default="f32",
    help="data type for matrix",
)
@click.pass_context
def render_template(
    ctx: click.Context,
    template: pathlib.Path,
    func: str,
    rows: int,
    cols: int,
    max: float,
    min: float,
    data_type: str,
    out,
):
    env = Environment(loader=PackageLoader("bench_utils"))
    template_handler = env.get_template(str(template))
    out.write(
        template_handler.render(
            cols=cols,
            rows=rows,
            dt=data_type,
            func=func,
            max=max,
            min=min,
            seed=-1,
            sparsity=1.0,
        )
    )


@bench.command()
@click.pass_context
def list_runs(ctx: click.Context):
    """list runs in database"""
    conn, cur, logger = bench_utils.db.load_db_ctx(ctx)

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
        logger.info(f"run: {id} {kernel} {name} {iter}")

    conn.close()


@bench.command()
@click.option(
    "--script",
    type=click.Path(path_type=pathlib.Path, exists=True),
    help="the DSL script to test",
    required=True,
)
@click.option(
    "--name",
    help="name of test run",
    type=str,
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
    "--extra-args",
    type=str,
    help="comma-separated list of extra hyperfine args",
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
@click.pass_context
def run(
    ctx: click.Context,
    script: pathlib.Path,
    kernel: str,
    min_iters: int,
    extra_args: str | None,
    warmup: int,
    data_dir: pathlib.Path,
    command: tuple[str],
    name: str | None,
):
    """orchestrate hyperfine and papi"""

    if name is None:
        name = secrets.token_hex(16)

    if extra_args is None:
        extra_args = []
    else:
        extra_args = extra_args.split(",")

    conn, cur, logger = bench_utils.db.load_db_ctx(ctx)

    run = Run(Variant(kernel), Sample(str(script)), name)
    run.create(logger, cur)

    logger.info("Starting run %s [%d]", run.name, run.id)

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
        ]
        + extra_args
        + [
            " ".join(command),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        # we want to inherit PATH etc. but override the output directory
        env=environ.copy() | {"PAPI_OUTPUT_DIRECTORY": papi_dir.name},
    )

    # load hyperfine results
    result = HyperfineOutput.model_validate_json(hyperfine_file.read())
    run.ingest_hyperfine(logger, cur, result)
    hyperfine_file.close()

    # load papi results, the structure is {dir}/papi_hl_output{timestamp?}/rank_[number].json
    for dir in listdir(papi_dir.name):
        logger.debug("papi subdir %s", dir)
        if dir.startswith("papi_hl_output"):
            papi_iter_dir = pathlib.Path(papi_dir.name) / dir
            for file in listdir(papi_iter_dir):
                logger.debug("papi file %s", file)
                if file.endswith(".json") and file.startswith("rank"):
                    run.ingest_papi(
                        cur,
                        PapiResult.model_validate_json(
                            (papi_iter_dir / file).read_text()
                        ),
                    )

    papi_dir.cleanup()

    # commit all pending transactions
    conn.commit()

    # close SQLite connections
    cur.close()
    conn.close()


if __name__ == "__main__":
    bench()
