import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

if "LSLAPICFG" in os.environ:
    lsl_cfg = os.environ["LSLAPICFG"]
else:
    print("LSLAPICFG not found in OS environment.")
    lsl_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), "lsl_api.cfg"))
    if not os.path.exists(lsl_cfg):
        raise FileNotFoundError(f"CRITICAL: LSL configuration file NOT FOUND at: {lsl_cfg}")
    else:
        print(f"Found LSLAPICFG {lsl_cfg}")
os.environ["LSLAPICFG"] = lsl_cfg

import sys
import time
import logging
from functools import partial

import hbmep as mep
import numpy as np
from jax import random
from pylsl import StreamInlet, resolve_byprop, FOREVER

from util_node import (
    ChannelConfig,
    make_outlet,
    hardware_fn,
    build_simenv,
    simulate_fn,
)

from constants import (
    UNIQUE_ID,
    OUTLET_NAME as INLET_NAME,
    INLET_NAME as OUTLET_NAME,
    FORMAT,
)

logger = logging.getLogger("NODE")

# For simulations
MODEL_DIR = "/home/vishu/reports/hbmep/notebooks/learn_posterior/num_response_01"

# SEED = 168
SEED = 306
SEED = 310

SOURCE_ID = ""
MIN_INTERVAL = 1.0

## Base kw
K = 1
N0 = 8
N1 = 3
SHARE_ZERO = True

## Custom kw
M = 1
USE_MIXTURE = False
INDEPENDENT_FEATURES = False
HBMEP_MODEL = "rl_gamma"
INTENSITY_MAX = [100.0, 40.0]

# # Test 1: one model, one response
# REQUESTED_MODELS="eig"
# REQUESTED_SAMPLES="40"

## Test 2: one model, many responses
# M = 3
# REQUESTED_MODELS="eig"
# REQUESTED_SAMPLES="40"

# Test 3: many models, one response
REQUESTED_MODELS="uniform,eig,pest"
REQUESTED_SAMPLES="40,40,40"

# # Test 4: many models, many responses
# M = 3
# REQUESTED_MODELS="uniform,eig,pest"
# REQUESTED_SAMPLES="40,40,40"

# ## Test 5: one model, one response, with independent features
# K = 16
# REQUESTED_MODELS="eig"
# REQUESTED_SAMPLES="12"
# INDEPENDENT_FEATURES = True

# ## Test 6: intensity max per feature
# K = 2
# M = 1
# INDEPENDENT_FEATURES = True
# REQUESTED_MODELS = "eig"
# REQUESTED_SAMPLES = "40"


def make_outlet_custom(reset_on_connect, logger):
    vec_entries = [
        ChannelConfig(label="is_handshake", unit="float", type="is_handshake"),
        ChannelConfig(label="tms_intensity", unit="MSOPCT", type="intensity_used"),

        *[
            ChannelConfig(
                label=f"intensity_max_{k}", unit="MSOPCT", type="intensity_max"
            )
            for k in range(K)
        ],

        # Responses
        *[
            ChannelConfig(label="PKPK_APB", unit="mV", type="response"),
            ChannelConfig(label="PKPK_ECR", unit="mV", type="response"),
            ChannelConfig(label="PKPK_FCR", unit="mV", type="response"),
        ][:M],

        *(
            [
                ChannelConfig(label="feature0", unit="integer", type="feature_used"),
                ChannelConfig(label="feature0", unit="integer", type="feature_scheduled"),
            ]
            if INDEPENDENT_FEATURES
            else []
        ),
    ]

    request = dict(
        participant_id="P01",
        request_reset=str(reset_on_connect).lower(),
        hbmep_model=HBMEP_MODEL,
        requested_models=REQUESTED_MODELS,
        requested_samples=REQUESTED_SAMPLES,
        independent_features=str(INDEPENDENT_FEATURES).lower(),
        use_mixture=str(USE_MIXTURE).lower(),
        base_kw=dict(
            K=K,
            N0=N0,
            N1=N1,
            share_zero=SHARE_ZERO,
        ),
        pest_kw=dict(
            mep_threshold=0.5,
        )
    )

    return make_outlet(
        name=OUTLET_NAME,
        vec_entries=vec_entries,
        request=request,
        logger=logger,
    )


def main(reset_on_connect, stimulation_fn):
    mep.enable_logging(format=FORMAT)
    outlet, vec_entries = make_outlet_custom(reset_on_connect, logger)

    logger.info(f"Looking for {INLET_NAME}...")
    streams = resolve_byprop(prop="name", value=INLET_NAME, timeout=FOREVER)
    inlet = StreamInlet(streams[0])
    logger.info(f"Found source {INLET_NAME}")

    logger.info("Attempting handshake...")
    dummy_vector = [-1.] * len(vec_entries)
    dummy_vector[0] = 1.

    connected = False
    sample = None
    posterior_inlet = None

    while not connected:
        outlet.push_sample(dummy_vector)
        logger.info("Sent handshake trigger. Waiting for reply...")

        sample, _ = inlet.pull_sample(timeout=1.0)

        if sample:
            (
                intensity_proposed,
                feature_proposed,
                model_idx,
                model_stop,
            ) = sample

            in_sample = [
                intensity_proposed,
                int(feature_proposed),
                int(model_idx),
                bool(model_stop),
            ]

            logger.info(
                f"Handshake successful!"
                f" Received {(round(in_sample[0]), 2, *in_sample[1:])}"
            )
            connected = True

        else:
            logger.info("No reply yet. Retrying...")

    last_stim_time = 0.0
    first_run = True
    num_samples = 0

    time.sleep(10)

    try:
        while True:
            if not first_run:
                sample, _ = inlet.pull_sample(timeout=FOREVER)

            first_run = False

            if sample:
                num_samples += 1

                (
                    intensity_proposed,
                    feature_proposed,
                    model_idx,
                    model_stop,
                ) = sample

                in_sample = [
                    intensity_proposed,
                    int(feature_proposed),
                    int(model_idx),
                    bool(model_stop),
                ]

                logger.info(f"Received {(round(in_sample[0]), 2, *in_sample[1:])}")

                # Enforce minimum interval
                time_since_last = time.time() - last_stim_time
                wait_time = MIN_INTERVAL - time_since_last
                if wait_time > 0:
                    time.sleep(wait_time)

                out_sample = stimulation_fn(in_sample, vec_entries, num_samples)
                last_stim_time = time.time()

                outlet.push_sample(out_sample)
                logger.info(f"Sent {np.round(out_sample, 2)}")

    except KeyboardInterrupt:
        logger.info("Hardware stopping...")

    finally:
        if inlet:
            inlet.close_stream()
            del inlet
        
        if posterior_inlet:
            posterior_inlet.close_stream()
            del posterior_inlet

        del outlet 


if __name__ == '__main__':
    args = sys.argv[1:]
    if len(args) == 1:
        reset_on_connect = int(args[0])
        if reset_on_connect == 0:
            reset_on_connect = "false"
        else:
            reset_on_connect = "true"
    else:
        reset_on_connect = "true"

    hardware_fn = partial(hardware_fn, logger=logger)

    key, envs, true_a = build_simenv(
        key=random.key(SEED),
        model_dir=MODEL_DIR,
        num=64,
        outlier_prob=0.,
    )
    simulate_fn = partial(
        simulate_fn,
        K=K,
        envs=envs,
        logger=logger,
        intensity_max=INTENSITY_MAX[:K],
    )

    # stimulation_fn = hardware_fn
    stimulation_fn = simulate_fn

    main(reset_on_connect, stimulation_fn)
