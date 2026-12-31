from pydantic import Field, model_validator

from onmep.lsl.default_kw import (
    BaseAgent_kw,
    EIG_kw,
    HBMEP_kw,
    LSL_kw,
    MCMC_kw,
    ModelConfig,
    NUTS_kw,
    ONMEP_kw,
    PEST_kw,
    Scheduler_kw,
    Uniform_kw,
)


class TrialMCMC_kw(MCMC_kw):
    @model_validator(mode="before")
    @classmethod
    def freeze_settings(cls, values):
        return dict(values) | {
            "num_chains": 4,
            "num_warmup": 400,
            "num_samples": 400,
            "thinning": 1,
            "progress_bar": False,
        }


class TrialNUTS_kw(NUTS_kw):
    @model_validator(mode="before")
    @classmethod
    def freeze_settings(cls, values):
        return dict(values) | {
            "target_accept_prob": 0.8,
            "max_tree_depth": (10, 10),
            "dense_mass": False,
        }


class TrialBaseAgent_kw(BaseAgent_kw):
    @model_validator(mode="before")
    @classmethod
    def freeze_settings(cls, values):
        return dict(values) | {
            "K": 1,
            "N0": 8,
            "N1": 3,
            "grid_n": 101,
            "grid_min": 0.0,
            "grid_max": 100.0,
            "update_every": 1,
            "use_acquisition": True,
            "initial_capacity": 32,
            "infer": "mcmc",
        }


class TrialUniform_kw(Uniform_kw):
    @model_validator(mode="before")
    @classmethod
    def freeze_settings(cls, values):
        return dict(values) | {"use_acquisition": False}


class TrialEIG_kw(EIG_kw):
    @model_validator(mode="before")
    @classmethod
    def freeze_settings(cls, values):
        return dict(values) | {"batch_size": 51}


class TrialPEST_kw(PEST_kw):
    @model_validator(mode="before")
    @classmethod
    def freeze_settings(cls, values):
        return dict(values) | {
            "method": "mle1",
            "mep_threshold": 0.05,
            "a_grid_n": 1001,
            "b_grid_n": 501,
        }


class TrialScheduler_kw(Scheduler_kw):
    @model_validator(mode="before")
    @classmethod
    def freeze_settings(cls, values):
        return dict(values) | {
            "policy": "block",
            "use_combined_data": False,
        }


class TrialModel_kw(ModelConfig):
    @model_validator(mode="before")
    @classmethod
    def freeze_settings(cls, values):
        return dict(values) | {
            "model": "rectified_logistic",
            "use_mixture": True,
        }


class TrialONMEP_kw(ONMEP_kw):
    scheduler: TrialScheduler_kw
    base_agent: TrialBaseAgent_kw = Field(default_factory=TrialBaseAgent_kw)
    uniform: TrialUniform_kw = Field(default_factory=TrialUniform_kw)
    eig: TrialEIG_kw = Field(default_factory=TrialEIG_kw)
    pest: TrialPEST_kw = Field(default_factory=TrialPEST_kw)


class TrialHBMEP_kw(HBMEP_kw):
    model: TrialModel_kw = Field(default_factory=TrialModel_kw)
    mcmc_kw: TrialMCMC_kw = Field(default_factory=TrialMCMC_kw)
    nuts_kw: TrialNUTS_kw = Field(default_factory=TrialNUTS_kw)


class TrialLSL_kw(LSL_kw):
    onmep: TrialONMEP_kw
    hbmep: TrialHBMEP_kw = Field(default_factory=TrialHBMEP_kw)

    @model_validator(mode="before")
    @classmethod
    def freeze_settings(cls, values):
        request = dict(values)
        request["reset_connection"] = True
        request.pop("seed", None)
        return request
