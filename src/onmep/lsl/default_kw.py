from uuid import uuid4
from secrets import randbits
from typing import Annotated

import hbmep as mep
from hbmep.model.default_kw import MCMCkw as _MCMC, NUTSkw as _NUTS

from pydantic import BaseModel, BeforeValidator, Field


def split_csv(value):
    if isinstance(value, str):
        return [part.strip() for part in value.split(",")]
    return value


def split_csv_if_multiple(value):
    return split_csv(value) if isinstance(value, str) and "," in value else value


CSVStrings = Annotated[list[str], BeforeValidator(split_csv)]


class MCMC_kw(_MCMC):
    num_chains: int = Field(default=4, ge=1)
    num_warmup: int = Field(default=400, ge=0)
    num_samples: int = Field(default=400, ge=1)
    thinning: int = Field(default=1, ge=1)
    progress_bar: bool = False


class NUTS_kw(_NUTS):
    target_accept_prob: float = Field(default=0.8, gt=0, lt=1)
    max_tree_depth: Annotated[
        int | tuple[int, int], BeforeValidator(split_csv_if_multiple)
    ] = (10, 10)
    dense_mass: bool | list[tuple[str, ...]] = False


class BaseAgent_kw(BaseModel):
    K: int = 1
    N0: int = 8
    N1: int = 3
    grid_n: int = 101
    grid_min: float = 0.
    grid_max: float = 100.
    safe_max: Annotated[float | list[float], BeforeValidator(
        lambda v: split_csv(v) if isinstance(v, str) and "," in v else v
    )] = 100.

    update_every: int = 1
    use_acquisition: bool = True
    initial_capacity: int = 32
    infer: str = "mcmc"


class Uniform_kw(BaseModel):
    use_acquisition: bool = False


class EIG_kw(BaseModel):
    batch_size: int | None = 51


class FocusedEIG_kw(BaseModel):
    batch_size: int | None = 51
    focus_parameters: Annotated[tuple[str, ...], BeforeValidator(split_csv)] = (
        mep.site.a,
        mep.site.b,
        mep.site.h,
    )
    kernel: str = "gaussian_cov"
    num_conditional: float | None = None


class EVR_kw(BaseModel):
    batch_size: int | None = 51
    target_parameter: str | None = mep.site.a


class PEST_kw(BaseModel):
    method: str = "mle1"
    mep_threshold: float = 0.05
    a_grid_n: int = 1001
    b_grid_n: int = 501


class Scheduler_kw(BaseModel):
    models: CSVStrings
    samples: Annotated[list[int], BeforeValidator(split_csv)]
    policy: str = "block"
    use_combined_data: bool = False


class ONMEP_kw(BaseModel):
    scheduler: Scheduler_kw
    base_agent: BaseAgent_kw = Field(default_factory=BaseAgent_kw)
    uniform: Uniform_kw = Field(default_factory=Uniform_kw)
    eig: EIG_kw = Field(default_factory=EIG_kw)
    focused_eig: FocusedEIG_kw = Field(default_factory=FocusedEIG_kw)
    evr: EVR_kw = Field(default_factory=EVR_kw)
    pest: PEST_kw = Field(default_factory=PEST_kw)


class ModelConfig(BaseModel):
    model: str = "rectified_logistic"
    use_mixture: bool = True


class HBMEP_kw(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    mcmc_kw: MCMC_kw = Field(default_factory=MCMC_kw)
    nuts_kw: NUTS_kw = Field(default_factory=NUTS_kw)


class LSL_kw(BaseModel):
    recording_id: str = Field(default_factory=lambda: uuid4().hex)
    reset_connection: bool = True
    seed: int = Field(default_factory=lambda: randbits(32))

    onmep: ONMEP_kw
    hbmep: HBMEP_kw = Field(default_factory=HBMEP_kw)


class Stream_kw(BaseModel):
    intensity: str
    features: CSVStrings
    response: CSVStrings

    K: int
    N0: int
    N1: int

    model_names: CSVStrings

    @property
    def num_response(self) -> int:
        return len(self.response)

    @property
    def num_models(self) -> int:
        return len(self.model_names)


class Plotter_kw(Stream_kw):
    reset_connection: bool
    recording_id: str | None = None
    grid_min: float
    grid_max: float


class Posterior_kw(Stream_kw):
    num_samples: int
    num_channels: int
    sample_sites: CSVStrings
