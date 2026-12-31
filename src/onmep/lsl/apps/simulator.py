import time
import uuid
import json
import tomllib
import logging
from dataclasses import dataclass
from pathlib import Path

import hbmep as mep
import onmep as one
import numpy as np
from jax import random
from pylsl import FOREVER, StreamInfo, StreamInlet, StreamOutlet, cf_double64, resolve_byprop

logger = logging.getLogger("SIMULATOR")


@dataclass(frozen=True)
class ChannelConfig:
    label: str
    unit: str
    type: str
    dtype: str = "float"


def _make_outlet(name, channels, config):
    info = StreamInfo(
        name=name,
        channel_count=len(channels),
        nominal_srate=0,
        channel_format=cf_double64,
        source_id=f"uid_{uuid.uuid4()}",
    )
    desc = info.desc()
    metadata = desc.append_child("channels")
    for entry in channels:
        channel = metadata.append_child("channel")
        channel.append_child_value("label", entry.label)
        if entry.unit:
            channel.append_child_value("unit", entry.unit)
        channel.append_child_value("type", entry.type)
        channel.append_child_value("dtype", entry.dtype)

    request_kw = dict(config["onmep"])
    request_kw.pop("simulator", None)

    desc.append_child("onmep").append_child_value(
        "experiment_json",
        json.dumps(request_kw, allow_nan=False),
    )
    return StreamOutlet(info)


def run_simulator(
    inlet_name: str,
    toml_path: str | Path | None = None,
    *,
    config: dict | None = None,
    log_format: str = "%(name)s - %(message)s",
    log_level: int | str = logging.INFO,
):
    """
    Run a simulated experiment against the onMEP agent over LSL.

    The simulator connects to the agent, generates synthetic responses from
    a saved population posterior at the proposed intensities, and sends
    those responses back. It runs until the agent signals completion or
    the simulator is interrupted.

    Parameters
    ----------
    inlet_name : str
        Inlet name passed to ``onmep.run_agent``.
    toml_path : str or pathlib.Path, optional
        Path to the TOML file that specifies the experiment settings.
    config : dict, optional
        Experiment configuration with the same structure as the TOML file.
        Provide exactly one of ``toml_path`` or ``config``.
    log_format : str
        Format string for log messages.
    log_level : int or str
        Logging level, such as ``logging.INFO`` or ``"DEBUG"``.
    """
    if (toml_path is None) == (config is None):
        raise ValueError("Provide exactly one of toml_path or config")

    mep.enable_logging(level=log_level, format=log_format)
    names = one.stream_names(inlet_name)

    if toml_path is not None:
        toml_path = Path(toml_path).expanduser().resolve()
        with toml_path.open("rb") as file:
            config = tomllib.load(file)
        config_dir = toml_path.parent
        logger.info("Simulator TOML: %s", toml_path)
    else:
        config_dir = Path.cwd()

    request_kw = config["onmep"]
    simulator_kw = request_kw["simulator"]
    
    model_dir = (
        config_dir / Path(simulator_kw["model_dir"]).expanduser()
    ).resolve()
    seed = simulator_kw.get("seed", 310)
    num_response = simulator_kw.get("num_response", 1)
    min_interval = simulator_kw.get("min_interval", 1.0)
    schedule_features = simulator_kw.get("schedule_features", False)
    base_kw = request_kw.get("base_agent", {})

    K = base_kw.get("K", 1)
    N0 = base_kw.get("N0", 8)
    safe_max = base_kw.get("safe_max", 100.0)
    if isinstance(safe_max, str) and "," in safe_max:
        safe_max = safe_max.split(",")
    caps = (
        [float(cap) for cap in safe_max]
        if isinstance(safe_max, list)
        else [float(safe_max)] * K
    )

    response_labels = ("PKPK_APB", "PKPK_ECR", "PKPK_FCR")
    if K < 1 or len(caps) != K:
        raise ValueError(f"Expected one cap per feature for K={K}, got {caps}")
    if not 1 <= num_response <= len(response_labels):
        raise ValueError("simulator.num_response must be between 1 and 3")
    if min_interval < 0:
        raise ValueError("simulator.min_interval must be nonnegative")

    channels = [
        ChannelConfig("is_handshake", "", "is_handshake", "bool"),
        ChannelConfig("TMSIntensity", "MSOPCT", "intensity_used"),
        *[
            ChannelConfig(f"intensity_max_{k}", "MSOPCT", "intensity_max")
            for k in range(K)
        ],
        *[
            ChannelConfig(label, "mV", "response")
            for label in response_labels[:num_response]
        ],
    ]
    if K > 1:
        channels.append(ChannelConfig("feature_used", "", "feature_used", "int"))
    if schedule_features:
        channels.append(
            ChannelConfig("feature_scheduled", "", "feature_scheduled", "int")
        )

    logger.info("Simulator outlet: %s", names["input"])
    logger.info("Proposal inlet: %s", names["proposal"])
    logger.info("Simulator posterior directory: %s", model_dir)

    num_envs = K * num_response
    pool_size = max(64, num_envs)
    key, draw_key = random.split(random.key(seed))
    draws = random.randint(draw_key, shape=(pool_size,), minval=0, maxval=1000)
    _, env_key = random.split(key)
    env_keys = random.split(env_key, num=pool_size)
    envs = [
        one.Simulator(key=key, model_dir=str(model_dir), draw=draw)
        for draw, key in zip(draws[:num_envs], env_keys[:num_envs], strict=True)
    ]

    handshake = [1.0, 0.0, *caps, *([0.0] * num_response)]
    if K > 1:
        handshake.append(0.0)
    if schedule_features:
        handshake.append(float("nan"))

    outlet = _make_outlet(names["input"], channels, config)
    inlet = None
    try:
        streams = resolve_byprop(
            prop="name", value=names["proposal"], timeout=FOREVER
        )
        inlet = StreamInlet(streams[0])

        while True:
            outlet.push_sample(handshake)
            logger.info("Sent handshake trigger. Waiting for reply...")
            sample, _ = inlet.pull_sample(timeout=1.0)
            if sample is not None:
                logger.info("Handshake successful")
                break

        time.sleep(10)

        last_stim_time = None
        num_samples = 0
        while sample is not None:
            intensity, feature, model_idx, model_stop = sample
            if model_stop:
                logger.info("Agent reported completion.")
                break

            feature_used = int(feature)
            if not 0 <= feature_used < K:
                raise ValueError(f"Unexpected feature index {feature_used}")
            if intensity > caps[feature_used]:
                raise ValueError(
                    f"Feature {feature_used}: proposed {intensity} "
                    f"exceeds cap {caps[feature_used]}"
                )

            if last_stim_time is not None:
                wait_time = min_interval - (time.monotonic() - last_stim_time)
                if wait_time > 0:
                    time.sleep(wait_time)

            responses = []
            for response_idx in range(num_response):
                env = envs[feature_used * num_response + response_idx]
                obs = env._step(intensity=intensity, features=np.array([0]))
                responses.append(float(np.asarray(obs.response).reshape(-1)[0]))
                if bool(obs.id):
                    logger.info("Outlier generated: %s", obs.response.tolist())

            num_samples += 1
            out_sample = [0.0, intensity, *caps, *responses]
            if K > 1:
                out_sample.append(float(feature_used))
            if schedule_features:
                feature_scheduled = ((num_samples - N0 - 1) // 12) % K
                out_sample.append(float(feature_scheduled))

            last_stim_time = time.monotonic()
            outlet.push_sample(out_sample)
            logger.info(
                "Trial %s, model %s: sent %s",
                num_samples, int(model_idx), np.round(out_sample, 2),
            )
            sample, _ = inlet.pull_sample(timeout=FOREVER)

    except KeyboardInterrupt:
        logger.info("Simulator stopping...")
    finally:
        if inlet is not None:
            inlet.close_stream()
        del outlet
