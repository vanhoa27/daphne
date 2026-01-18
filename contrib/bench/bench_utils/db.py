import sqlite3
import logging

from bench_utils.schema import HyperfineOutput, PapiResult


class Variant:
    kernel: str
    id: int | None

    def __init__(self, kernel: str):
        self.kernel = kernel
        self.id = None

    def ensure_exists(self, logger: logging.Logger, cur: sqlite3.Cursor):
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

    def __init__(self, name: str):
        self.name = name
        self.id = None

    def ensure_exists(self, logger: logging.Logger, cur: sqlite3.Cursor):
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


class PapiMeasurementGroup:
    id: int | None
    run: int
    cpu: str

    def __init__(self, run: int, cpu: str) -> None:
        self.id = None
        self.run = run
        self.cpu = cpu

    def create(self, logger: logging.Logger, cur: sqlite3.Cursor):
        if self.id is not None:
            return

        cur.execute(
            "insert into papi_measurement_groups (run, cpu) values (?, ?)",
            [self.run, self.cpu],
        ).fetchone()
        self.id = cur.lastrowid
        logger.info("created new papi measurements group %d", self.id)

    def add_measurement(
        self, cur: sqlite3.Cursor, iter: int, real_time: int, cycles: int
    ):
        cur.execute(
            "insert into papi_measurements (group_id, iter, real_time_nsec, cycles) values (?, ?, ?, ?)",
            [self.id, iter, real_time, cycles],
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
        cur.execute(
            "insert into hyperfine_measurements (exit_code, memory_usage_byte, time, group_id) values (?, ?, ?, ?)",
            [exit_code, memory_usage, time, self.id],
        )

    def create(self, logger: logging.Logger, cur: sqlite3.Cursor):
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
    variant: Variant
    sample: Sample

    def __init__(self, kernel: Variant, sample: Sample):
        self.variant = kernel
        self.sample = sample
        self.id = None

    def create(self, logger: logging.Logger, cur: sqlite3.Cursor):
        self.variant.ensure_exists(logger, cur)
        self.sample.ensure_exists(logger, cur)

        if self.id is not None:
            return

        assert self.variant.id is not None
        assert self.sample.id is not None

        cur.execute(
            "insert into runs(variant, sample) values (?, ?)",
            [self.variant.id, self.sample.id],
        )

        self.id = cur.lastrowid

    def ingest_papi(
        self,
        logger: logging.Logger,
        cur: sqlite3.Cursor,
        papi_result: PapiResult,
    ):
        papi_result.cpu_info

        PapiMeasurement(
            self.id,
        ).create()

    def ingest_hyperfine(
        self,
        logger: logging.Logger,
        cur: sqlite3.Cursor,
        hyperfine_output: HyperfineOutput,
    ):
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


def setup_tables(cur: sqlite3.Cursor):
    for stmt in [
        "create table if not exists variants(id integer primary key, kernel text not null)",
        "create table if not exists samples(id integer primary key, name text not null)",
        "create table if not exists runs(id integer primary key, variant int not null references variants(id) on delete cascade on update cascade, sample int not null references samples(id) on delete cascade on update cascade)",
        "create table if not exists papi_measurement_groups(id integer primary key, cpu text not null, run int not null references runs(id) on delete cascade on update cascade)",
        "create table if not exists papi_measurements(iter int not null, cycles int not null, real_time_nsec int not null, group_id int not null references papi_measurement_groups(id) on delete cascade on update cascade)",
        "create table if not exists hyperfine_measurement_groups(id integer primary key, system real not null, user real not null, run int not null references runs(id) on delete cascade on update cascade)",
        "create table if not exists hyperfine_measurements(id integer primary key, exit_code int not null, memory_usage_byte int not null, time real not null, group_id int not null references hyperfine_measurement_groups(id) on delete cascade on update cascade)",
    ]:
        cur.execute(stmt)
