import sqlite3
import click
import logging

from bench_utils.schema import GoogleBenchmarkEntry, HyperfineOutput, PapiResult


class Variant:
    kernel: str
    id: int | None

    def __init__(self, kernel: str, id: int | None = None):
        self.kernel = kernel
        self.id = id

    def get_or_create(self, logger: logging.Logger, cur: sqlite3.Cursor):
        """either retrieve ID from database or create new database entry"""

        if self.id is not None:
            return

        res = cur.execute(
            "select id from variants where kernel = ?", [self.kernel]
        ).fetchone()

        if res is None:
            cur.execute("insert into variants (kernel) values (?)", [self.kernel])
            self.id = cur.lastrowid
            logger.info("created new variant %s [%d]", self.kernel, self.id)
        else:
            self.id = res[0]


class Sample:
    id: int | None
    name: str

    def __init__(self, name: str, id: int | None = None):
        self.name = name
        self.id = id

    def get_or_create(self, logger: logging.Logger, cur: sqlite3.Cursor):
        """either retrieve ID from database or create new database entry"""

        if self.id is not None:
            return

        res = cur.execute(
            "select id from samples where name = ?", [self.name]
        ).fetchone()

        if res is None:
            cur.execute("insert into samples (name) values (?)", [self.name]).fetchone()
            self.id = cur.lastrowid
            logger.info("created new sample %s [%d]", self.name, self.id)
        else:
            self.id = res[0]


class PapiMeasurement:
    run: int
    real_time: float
    cycles: int

    def __init__(self, run: int, real_time: float, cycles: int) -> None:
        self.real_time = real_time
        self.run = run
        self.cycles = cycles

    def create(self, cur: sqlite3.Cursor):
        """Create database entry for measurement"""

        cur.execute(
            "insert into papi_measurements (run, real_time_nsec, cycles) values (?, ?, ?)",
            [self.run, self.real_time, self.cycles],
        )


class GbenchMeasurement:
    # all times are in ns
    name: str | None
    family_index: int | None
    per_family_instance_index: int | None
    run_name: str | None
    run_type: str | None
    repetitions: int | None
    repetition_index: int | None
    threads: int | None
    aggregate_name: str | None
    matrix_rows: int | None = None
    matrix_cols: int | None = None
    vec_rows: int | None = None
    vec_cols: int | None = None
    aggregate_unit: str | None
    iterations: int | None
    real_time: float | None
    cpu_time: float | None
    branch_misses: float | None
    branches: float | None
    cache_misses: float | None
    cycles: float | None
    instructions: float | None
    run: int
    job: int | None = None

    def __init__(
        self,
        run: int,
        name: str | None = None,
        family_index: int | None = None,
        per_family_instance_index: int | None = None,
        run_name: str | None = None,
        run_type: str | None = None,
        repetitions: int | None = None,
        repetition_index: int | None = None,
        threads: int | None = None,
        aggregate_name: str | None = None,
        aggregate_unit: str | None = None,
        iterations: int | None = None,
        real_time: float | None = None,
        cpu_time: float | None = None,
        time_unit: str | None = None,
        branch_misses: float | None = None,
        branches: float | None = None,
        cache_misses: float | None = None,
        cycles: float | None = None,
        instructions: float | None = None,
        label: str | None = None,
    ) -> None:
        if time_unit != "ns":
            raise ValueError("only time data in ns is supported")

        self.run = run
        self.name = name
        self.family_index = family_index
        self.per_family_instance_index = per_family_instance_index
        self.run_name = run_name
        self.run_type = run_type
        self.repetitions = repetitions
        self.repetition_index = repetition_index
        self.threads = threads
        self.aggregate_name = aggregate_name
        self.aggregate_unit = aggregate_unit
        self.iterations = iterations
        self.real_time = real_time
        self.cpu_time = cpu_time
        self.branch_misses = branch_misses
        self.branches = branches
        self.cache_misses = cache_misses
        self.cycles = cycles
        self.instructions = instructions

        # parse label
        if label is not None:
            for tag in label.split(";"):
                if "=" not in tag:
                    # regular case
                    [name, value] = tag.split(":", 1)
                else:
                    # irregular, some older benchmarks used this for job
                    [name, value] = tag.split("=", 1)

                if name == "matrix":
                    [rows, cols] = value.split(":", 1)
                    self.matrix_rows = int(rows)
                    self.matrix_cols = int(cols)
                elif name == "vector":
                    [rows, cols] = value.split(":", 1)
                    self.vec_rows = int(rows)
                    self.vec_cols = int(cols)
                elif name == "job":
                    if ":" in value:
                        value = value.split(":")[0]
                    self.job = int(value)
                else:
                    raise ValueError("Unsupported value for tag label")

    def create(self, cur: sqlite3.Cursor):
        """Create database entry for measurement"""

        cur.execute(
            "insert into gbenchmark_measurements (name, family_index, per_family_instance_index, run_name, run_type, repetitions, repetition_index, threads, aggregate_name, aggregate_unit, iterations, real_time, cpu_time, branch_misses, branches, cache_misses, cycles, instructions, run, vec_rows, vec_cols, matrix_rows, matrix_cols, job_id) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                self.name,
                self.family_index,
                self.per_family_instance_index,
                self.run_name,
                self.run_type,
                self.repetitions,
                self.repetition_index,
                self.threads,
                self.aggregate_name,
                self.aggregate_unit,
                self.iterations,
                self.real_time,
                self.cpu_time,
                self.branch_misses,
                self.branches,
                self.cache_misses,
                self.cycles,
                self.instructions,
                self.run,
                self.vec_rows,
                self.vec_cols,
                self.matrix_rows,
                self.matrix_cols,
                self.job,
            ],
        )


class HyperfineGroup:
    id: int | None
    system: float
    user: float
    run: int

    def __init__(self, run: int, user: float, system: float) -> None:
        self.run = run
        self.user = user
        self.id = None
        self.system = system

    def add_measurement(
        self, cur: sqlite3.Cursor, exit_code: int, memory_usage: int, time: float
    ):
        """append sample to group"""

        cur.execute(
            "insert into hyperfine_measurements (exit_code, memory_usage_byte, time, group_id) values (?, ?, ?, ?)",
            [exit_code, memory_usage, time, self.id],
        )

    def create(self, logger: logging.Logger, cur: sqlite3.Cursor):
        """Create database entry, required before any measurements can be persisted"""

        if self.id is not None:
            return

        cur.execute(
            "insert into hyperfine_measurement_groups (system, user, run) values (?, ?, ?)",
            [self.system, self.user, self.run],
        ).fetchone()
        self.id = cur.lastrowid
        logger.info("created new hyperfine measurements group %d", self.id)


class Run:
    id: int | None
    name: str
    variant: Variant
    sample: Sample

    def __init__(
        self, kernel: Variant, sample: Sample, name: str, id: int | None = None
    ):
        self.variant = kernel
        self.sample = sample
        self.id = id
        self.name = name

    def create(self, logger: logging.Logger, cur: sqlite3.Cursor):
        """create database entry for this run, required before any metrics ingesting can be done"""

        self.variant.get_or_create(logger, cur)
        self.sample.get_or_create(logger, cur)

        if self.id is not None:
            return

        assert self.variant.id is not None
        assert self.sample.id is not None

        cur.execute(
            "insert into runs(name, variant, sample) values (?, ?, ?)",
            [self.name, self.variant.id, self.sample.id],
        )

        self.id = cur.lastrowid

    def ingest_gbench(
        self,
        cur: sqlite3.Cursor,
        gbench_entry: GoogleBenchmarkEntry,
    ):
        """append gbench result to this run"""

        assert self.id is not None

        measurement = GbenchMeasurement(
            run=self.id,
            name=gbench_entry.name,
            family_index=gbench_entry.family_index,
            per_family_instance_index=gbench_entry.per_family_instance_index,
            run_name=gbench_entry.run_name,
            run_type=gbench_entry.run_type,
            repetitions=gbench_entry.repetitions,
            repetition_index=gbench_entry.repetition_index,
            threads=gbench_entry.threads,
            aggregate_name=gbench_entry.aggregate_name,
            aggregate_unit=gbench_entry.aggregate_unit,
            iterations=gbench_entry.iterations,
            real_time=gbench_entry.real_time,
            cpu_time=gbench_entry.cpu_time,
            time_unit=gbench_entry.time_unit,
            branch_misses=gbench_entry.branch_misses,
            branches=gbench_entry.branches,
            cache_misses=gbench_entry.cache_misses,
            cycles=gbench_entry.cycles,
            instructions=gbench_entry.instructions,
            label=gbench_entry.label,
        )
        measurement.create(cur)

    def ingest_papi(
        self,
        cur: sqlite3.Cursor,
        papi_result: PapiResult,
    ):
        """append papi results to this run"""

        assert self.id is not None

        region = ""
        for thread in papi_result.threads.values():
            for tregion in thread.regions.keys():
                if tregion != "fixme":
                    region = tregion
                    break

        cycles = sum(
            [
                int(thread.regions[region].cycles)
                for thread in papi_result.threads.values()
            ]
        ) // len(papi_result.threads)
        real_time = sum(
            [
                int(thread.regions[region].real_time_nsec)
                for thread in papi_result.threads.values()
            ]
        ) / len(papi_result.threads)

        for thread in papi_result.threads:
            PapiMeasurement(self.id, real_time, cycles).create(cur)

    def ingest_hyperfine(
        self,
        logger: logging.Logger,
        cur: sqlite3.Cursor,
        hyperfine_output: HyperfineOutput,
    ):
        """append hyperfine entries to this run"""

        assert self.id is not None

        for result in hyperfine_output.results:
            group = HyperfineGroup(self.id, result.user, result.system)
            group.create(logger, cur)

            for i in range(len(result.times)):
                group.add_measurement(
                    cur,
                    result.exit_codes[i],
                    result.memory_usage_byte[i],
                    result.times[i],
                )

            logger.info("collected samples for %d iterations", len(result.times))


def load_db(path: str) -> tuple[sqlite3.Connection, sqlite3.Cursor]:
    """Init database connection and setup tables"""

    conn = sqlite3.connect(path)
    cur = conn.cursor()
    setup_tables(cur)

    return conn, cur


def load_db_ctx(
    ctx: click.Context,
) -> tuple[sqlite3.Connection, sqlite3.Cursor, logging.Logger]:
    """load database connection from context"""

    return *ctx.meta["conn"], logging.getLogger("runner")


def setup_tables(cur: sqlite3.Cursor):
    """create all tables (if they don't exist)"""

    for stmt in [
        "create table if not exists variants(id integer primary key, kernel text not null)",
        "create table if not exists samples(id integer primary key, name text not null)",
        "create table if not exists runs(id integer primary key, name text not null, variant int not null references variants(id) on delete cascade on update cascade, sample int not null references samples(id) on delete cascade on update cascade)",
        "create table if not exists papi_measurements(cycles int not null, real_time_nsec real not null, run int not null references run(id) on delete cascade on update cascade)",
        "create table if not exists hyperfine_measurement_groups(id integer primary key, system real not null, user real not null, run int not null references runs(id) on delete cascade on update cascade)",
        "create table if not exists hyperfine_measurements(id integer primary key, exit_code int not null, memory_usage_byte int not null, time real not null, group_id int not null references hyperfine_measurement_groups(id) on delete cascade on update cascade)",
        "create table if not exists gbenchmark_measurements(id integer primary key autoincrement, name text, family_index integer, per_family_instance_index integer, run_name text, run_type text, repetitions integer, repetition_index integer, threads integer, aggregate_name text, aggregate_unit text, iterations integer, real_time real, cpu_time real, branch_misses real, branches real, cache_misses real, cycles real, matrix_rows int, matrix_cols int, vec_rows int, vec_cols int, instructions real, job_id int, run int not null references run(id) on delete cascade on update cascade)",
    ]:
        cur.execute(stmt)
