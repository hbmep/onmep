import os
import time
import logging

from jax import random
from pylsl import StreamInfo, StreamOutlet, StreamInlet, cf_double64

from onmep.agent import BaseAgent, EIG, EVR, PEST, TTD
from onmep.protocols import Scheduler, make_independent_features
from onmep.lsl.default_kw import LSLkw

logger = logging.getLogger(__name__)


def make_outlet(*, name: str):
    # (intensity_proposed, feature_proposed, model_idx, model_stop)
    channel_count = 4
    info = StreamInfo(
        name=name,
        channel_count=channel_count,
        nominal_srate=0,
        channel_format=cf_double64,
    )
    outlet = StreamOutlet(info)
    logger.info(f"Created outlet: {name}")
    return outlet


def parse_requested_models(custom: LSLkw):
    raw_names = custom.requested_models
    raw_samples = custom.requested_samples

    model_names = [u.strip() for u in raw_names.split(",") if u.strip()]
    model_samples = [int(u.strip()) for u in raw_samples.split(",") if u.strip()]

    if len(model_names) != len(model_samples):
        raise ValueError(
            f"requested_models and requested_samples length mismatch: "
            f"{len(model_names)} vs {len(model_samples)}"
        )
    return model_names, model_samples


def build_model(*, channels, custom: LSLkw) -> BaseAgent | Scheduler:
    intensity = "intensity_used"
    features = ["feature_used"]
    response = [ch["label"] for ch in channels if ch["type"] == "response"]
    variables = dict(
        intensity=intensity,
        features=features,
        response=response
    )
    config = dict(
        variables=variables,
        mcmc_kw=custom.mcmc_kw.model_dump(),
        nuts_kw=custom.nuts_kw.model_dump(),
    )

    independent_features = (
        custom.independent_features
        and custom.base_kw.K > 1
    )

    model_names, model_samples = parse_requested_models(custom)
    base_kw = custom.base_kw.model_dump()

    cls_dict = dict(
        uniform=BaseAgent,
        eig=EIG,
        evr=EVR,
        pest=PEST,
    )

    seed = custom.seed if custom.seed is not None else int(time.time())
    key = random.key(seed)
    key, *subs = random.split(key, len(model_names) + 1)

    models = []
    for sub, model_name in zip(subs, model_names):
        if model_name not in cls_dict:
            raise NotImplementedError

        model_kw = getattr(custom, f"{model_name}_kw").model_dump()

        model_cls = cls_dict[model_name]
        if independent_features:
            model_cls = make_independent_features(model_cls)

        model = model_cls( 
            key=sub,
            config=config,
            **base_kw,
            **model_kw,
        )

        model._model = getattr(model, custom.hbmep_model)
        model.use_mixture = custom.use_mixture
        models.append(model)

    if independent_features:
        if len(models) != 1:
            raise ValueError("Independent features only supports one requested model.")

    key, sub = random.split(key)
    model = Scheduler(
        key=sub,
        models=models,
        model_samples=model_samples,
        model_names=model_names,
        policy=custom.policy,
        share_zero=custom.share_zero,
        share_warm=custom.share_warm,
        use_combined_data=custom.use_combined_data,
    )
    return model
