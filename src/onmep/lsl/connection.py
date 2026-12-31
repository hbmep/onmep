from jax import random
from pylsl import StreamInfo, StreamOutlet, cf_double64

from onmep.agent import BaseAgent, EIG, FocusedEIG, EVR, PEST
from onmep.protocols import Scheduler
from onmep.lsl.default_kw import LSL_kw

CLS_DICT = dict(
        uniform=BaseAgent,
        eig=EIG,
        focused_eig=FocusedEIG,
        evr=EVR,
        pest=PEST,
    )


def make_outlet(*, name: str):
    # proposal order
    # (intensity, feature0, model_idx, model_stop)
    channel_count = 4
    info = StreamInfo(
        name=name,
        channel_count=channel_count,
        nominal_srate=0,
        channel_format=cf_double64,
    )
    outlet = StreamOutlet(info)
    return outlet


def build_scheduler(*, channels, custom: LSL_kw) -> Scheduler:
    onmep_kw = custom.onmep
    hbmep_kw = custom.hbmep
    scheduler_kw = onmep_kw.scheduler

    intensity = [ch["label"] for ch in channels if ch["type"] == "intensity_used"]
    assert len(intensity) == 1
    intensity = intensity[0]

    features = [ch["label"] for ch in channels if ch["type"] == "feature_used"]
    if not features and onmep_kw.base_agent.K == 1:
        features = ["feature_used"]
    assert len(features) == 1

    response = [ch["label"] for ch in channels if ch["type"] == "response"]

    variables = dict(
        intensity=intensity,
        features=features,
        response=response,
    )

    config = dict(
        variables=variables,
        mcmc_kw=hbmep_kw.mcmc_kw.model_dump(),
        nuts_kw=hbmep_kw.nuts_kw.model_dump(),
    )

    model_names = scheduler_kw.models
    model_samples = scheduler_kw.samples
    if len(model_names) != len(model_samples):
        raise ValueError(
            f"requested_models and requested_samples length differ: "
            f"{len(model_names)} vs {len(model_samples)}"
        )

    base_kw = onmep_kw.base_agent.model_dump()

    keys = random.split(random.key(custom.seed), len(model_names) + 1)
    models = []

    for sub, model_name in zip(keys[1:], model_names, strict=True):
        model_cls = CLS_DICT.get(model_name)
        if model_cls is None:
            raise ValueError(f"Unknown requested model: {model_name!r}")

        model_kw = getattr(onmep_kw, model_name).model_dump()
        agent_kw = base_kw | model_kw

        model = model_cls(
            key=sub,
            config=config,
            use_mixture=hbmep_kw.model.use_mixture,
            **agent_kw,
        )
        model._model = getattr(model, hbmep_kw.model.model)
        models.append(model)

    return Scheduler(
        key=keys[0],
        models=models,
        samples=model_samples,
        policy=scheduler_kw.policy,
        use_combined_data=scheduler_kw.use_combined_data,
        names=model_names,
    )
