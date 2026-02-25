from pydantic import BaseModel, Field
from datetime import datetime


class HyperfineResult(BaseModel):
    command: str
    mean: float
    stddev: float
    median: float
    user: float
    system: float
    min: float
    max: float
    times: list[float]
    memory_usage_byte: list[int]
    exit_codes: list[int]


class HyperfineOutput(BaseModel):
    results: list[HyperfineResult]


class Region(BaseModel):
    name: str
    parent_region_id: str
    cycles: str
    real_time_nsec: str
    toc_cyc: str = Field(alias="PAPI_TOT_CYC")

    class Config:
        populate_by_name = True


class EventDefinition(BaseModel):
    component: str
    type: str


class Thread(BaseModel):
    regions: dict[str, Region]


class PapiResult(BaseModel):
    papi_version: str
    cpu_info: str
    max_cpu_rate_mhz: str
    min_cpu_rate_mhz: str
    event_definitions: dict[str, EventDefinition]
    threads: dict[str, Thread]


class Cache(BaseModel):
    type: str
    level: int
    size: int
    num_sharing: int


class GoogleBenchmarkEntry(BaseModel):
    name: str
    family_index: int
    per_family_instance_index: int
    run_name: str
    run_type: str
    repetitions: int
    threads: int
    aggregate_name: str | None = None
    aggregate_unit: str | None = None
    repetition_index: int | None = None
    iterations: int
    real_time: float
    cpu_time: float
    time_unit: str
    label: str | None
    branch_misses: float = Field(alias="BRANCH-MISSES")
    branches: float = Field(alias="BRANCHES")
    cache_misses: float = Field(alias="CACHE-MISSES")
    cycles: float = Field(alias="CYCLES")
    instructions: float = Field(alias="INSTRUCTIONS")

    class Config:
        populate_by_name = True


class GoogleBenchmarkContext(BaseModel):
    date: datetime
    host_name: str
    executable: str
    num_cpus: int
    mhz_per_cpu: int
    cpu_scaling_enabled: bool
    aslr_enabled: bool
    caches: list[Cache]
    load_avg: list[float]
    library_version: str
    library_build_type: str
    json_schema_version: int


class GoogleBenchmarkResult(BaseModel):
    context: GoogleBenchmarkContext
    benchmarks: list[GoogleBenchmarkEntry]
