import hbmep as mep
from hbmep.model.default_kw import MCMCkw as _MCMC, NUTSkw as _NUTS
from pydantic import BaseModel, Field, field_validator


class MCMCkw(_MCMC):
    num_chains: int = Field(default=4, ge=1)
    num_warmup: int = Field(default=400, ge=0)
    num_samples: int = Field(default=400, ge=1)
    thinning: int = Field(default=1, ge=1)
    progress_bar: bool = False


class NUTSkw(_NUTS):
    target_accept_prob: float = Field(default=0.8, gt=0, lt=1)
    max_tree_depth: int | tuple[int, int] = (10, 10)
    dense_mass: bool | list[tuple[str, ...]] = False


class BaseAgentkw(BaseModel):
    use_mixture: bool = False

    K: int = 1
    N0: int = 8
    N1: int = 3
    grid_n: int = 101
    grid_min: float = 0.
    grid_max: float = 100.
    grid_max_eff: float = 100.
    initial_capacity: int = 32

    infer: str = "mcmc"
    share_zero: bool = False
    share_warm: bool = False


class Uniformkw(BaseModel):
    use_acquisition: bool = False
    update_every: int = 1


class EIGkw(BaseModel):
    batch_size: int | None = 51


class EVRkw(BaseModel):
    batch_size: int | None = 51
    target_parameter: str | None = mep.site.a


class PESTkw(BaseModel):
    update_every: int = 1
    method: str = "mle1"
    mep_threshold: float = 0.05
    a_grid_n: int = 1001
    b_grid_n: int = 501


class FocusedEIGkw(BaseModel):
    batch_size: int | None = 51
    focus_parameters: tuple[str, ...] = (
        mep.site.a,
        mep.site.b,
        mep.site.h,
    )
    kernel: str = "gaussian_cov"
    num_conditional: float | None = None


class LSLkw(BaseModel):
    request_reset: bool
    requested_models: str
    requested_samples: str

    seed: int | None = None
    recording_id: str | None = None

    policy: str = "block"
    share_zero: bool = True
    share_warm: bool = True
    use_combined_data: bool = False

    independent_features: bool = False
    use_mixture: bool = False
    hbmep_model: str = "rl_gamma"

    mcmc_kw: MCMCkw = Field(default_factory=MCMCkw)
    nuts_kw: NUTSkw = Field(default_factory=NUTSkw)

    base_kw: BaseAgentkw = Field(default_factory=BaseAgentkw)
    uniform_kw: Uniformkw = Field(default_factory=Uniformkw)
    eig_kw: EIGkw = Field(default_factory=EIGkw)
    evr_kw: EVRkw = Field(default_factory=EVRkw)
    pest_kw: PESTkw = Field(default_factory=PESTkw)


class Streamkw(BaseModel):
    intensity: str
    features: list[str]
    response: list[str]

    K: int
    N0: int
    N1: int

    model_names: list[str]

    @field_validator("features", "response", "model_names", mode="before")
    @classmethod
    def split_csv(cls, v):
        if isinstance(v, str):
            return [x.strip() for x in v.split(",")]
        return v

    @property
    def num_response(self) -> int:
        return len(self.response)

    @property
    def num_models(self) -> int:
        return len(self.model_names)


class Plotterkw(Streamkw):
    request_reset: bool


class Posteriorkw(Streamkw):
    num_samples: int
    num_channels: int
    sample_sites: list[str]

    @field_validator("sample_sites", mode="before")
    @classmethod
    def split_sample_sites(cls, v):
        if isinstance(v, str):
            return [x.strip() for x in v.split(",")]
        return v
