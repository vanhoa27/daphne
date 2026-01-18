from pydantic import BaseModel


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
    PAPI_TOT_CYC: str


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
