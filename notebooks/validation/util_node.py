import os
import uuid
import random
from dataclasses import dataclass

import hbmep as mep
from onmep.environment import BaseEnvironment, Simulator
import numpy as np
from jax import random
from pylsl import StreamInfo, StreamOutlet, cf_double64


@dataclass
class ChannelConfig:
    label: str
    unit: str
    type: str


def make_outlet(*, name, vec_entries, request, logger):
    source_id = f"uid_{uuid.uuid4()}"

    info = StreamInfo(
        name=name,
        channel_count=len(vec_entries),
        nominal_srate=0,
        channel_format=cf_double64,
        source_id=source_id,
    )

    desc = info.desc()

    channels = desc.append_child("channels")
    for entry in vec_entries:
        ch = channels.append_child("channel")
        ch.append_child_value("label", entry.label)
        ch.append_child_value("unit", entry.unit)
        ch.append_child_value("type", entry.type)

    request = {u: v for u, v in request.items()}
    mcmc_kw_cfg = request.pop("mcmc_kw", None)
    nuts_kw_cfg = request.pop("nuts_kw", None)
    base_kw_cfg = request.pop("base_kw", None)
    pest_kw_cfg = request.pop("pest_kw", None)
    evr_kw_cfg = request.pop("evr_kw", None)

    config = desc.append_child("custom")

    for u, v in request.items():
        config.append_child_value(u, v)

    if mcmc_kw_cfg is not None:
        mcmc_kw = config.append_child("mcmc_kw")
        for k, v in mcmc_kw_cfg.items():
            mcmc_kw.append_child_value(k, str(v))

    if nuts_kw_cfg is not None:
        nuts_kw = config.append_child("nuts_kw")
        for k, v in nuts_kw_cfg.items():
            nuts_kw.append_child_value(k, str(v))

    if base_kw_cfg is not None:
        base_kw = config.append_child("base_kw")
        for k, v in base_kw_cfg.items():
            base_kw.append_child_value(k, str(v))

    if pest_kw_cfg is not None:
        pest_kw = config.append_child("pest_kw")
        for k, v in pest_kw_cfg.items():
            pest_kw.append_child_value(k, str(v))

    if evr_kw_cfg is not None:
        evr_kw = config.append_child("evr_kw")
        for k, v in evr_kw_cfg.items():
            evr_kw.append_child_value(k, str(v))

    outlet = StreamOutlet(info)
    logger.info(f"Outlet {name} created (ID: {source_id}).")
    return outlet, vec_entries


def hardware_fn(sample, vec_entries, num_samples, logger):
    logger.info("  >> HARDWARE STIMULATION TRIGGERED <<")
    out_sample = [
        random.uniform(0, 100)
        if u.label not in {"intensity_used", "intensity_max"}
        else sample[i]
        for i, u in enumerate(vec_entries)
    ]
    out_sample[0] = 0.
    out_sample[2] = 100.
    return out_sample


def build_simenv(key, model_dir, num=1, outlier_prob=0., outlier_scale=10.):
    key, sub = random.split(key)
    draws = random.randint(sub, shape=(num,), minval=0, maxval=1000)
    
    key, sub = random.split(key)
    kkeys = random.split(sub, num=num)
    envs = []
    true_a = []
    for draw, kkey in zip(draws, kkeys):
        env = Simulator(
            key=kkey,
            model_dir=model_dir,
            draw=draw,
        )
        envs.append(env)
        true_a.append(env.inf.posterior[mep.site.a].reshape(-1,).tolist())
    true_a = np.array(true_a)
    return key, envs, true_a


def simulate_fn(
    sample,
    vec_entries,
    num_samples,
    K: int,
    envs: list[BaseEnvironment],
    logger,
    intensity_max: list[float],
):
    intensity_proposed, feature_proposed, model_idx, model_stop = sample
    feature_used = int(feature_proposed)
    cap = intensity_max[feature_used]
    if intensity_proposed > cap:
        raise AssertionError(
            f"Feature {feature_used}: proposed {intensity_proposed} exceeds cap {cap}"
        )
    feature_scheduled = ((num_samples - 8 - 1) // 12) % K

    response_channels = [
        channel for channel in vec_entries
        if channel.type == "response"
    ]

    logger.info("  >> SIMULATOR TRIGGERED <<")

    responses = []
    for ri in range(len(response_channels)):
        env = envs[feature_used * len(response_channels) + ri]
        obs = env._step(
            intensity=intensity_proposed,
            features=np.array([0]),
        )
        responses.append(float(np.asarray(obs.response).reshape(-1)[0]))

        if bool(obs.id):
            logger.info("  >> OUTLIER GENERATED: %s", obs.response.tolist())

    out_sample = [
        0.0,
        intensity_proposed,
        *intensity_max,
        *responses,
    ]

    for channel in vec_entries:
        if channel.type == "feature_used":
            out_sample.append(feature_used)
        elif channel.type == "feature_scheduled":
            out_sample.append(feature_scheduled)

    return out_sample
