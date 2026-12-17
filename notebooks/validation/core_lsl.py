import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.99")
# os.environ["CUDA_VISIBLE_DEVICES"] = ""
import time
from datetime import datetime
import logging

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

import matplotlib as mpl
os.environ.setdefault("MPLBACKEND", "Agg")
mpl.use("Agg", force=True)

import hbmep as mep
import onmep as one
import numpy as np
from jax import numpy as jnp

import xmltodict
from pylsl import StreamInlet, resolve_byprop

from constants import (
    UNIQUE_ID,
    OUTLET_NAME,
    INLET_NAME,
    PLOTTER_NAME,
    POSTERIOR_NAME,
    FORMAT
)

logger = logging.getLogger("ONMEP")

BUILD_DIR = os.path.expanduser(
    f"~/reports/onmep-trial-deployment/onmep/notebooks/validation/main/"
    f"{UNIQUE_ID}/{datetime.now().strftime('%Y%m%d')}"
)


def main():
    outlet = one.lsl.make_outlet(name=OUTLET_NAME)

    current_inlet = None
    current_uid = None
    current_info = None

    model = None
    ckpt = None
    tel = None

    plotter_outlet = None
    posterior_outlet = None

    try:
        while True:
            streams = resolve_byprop(prop='name', value=INLET_NAME, timeout=1.0)

            if streams:
                new_stream = streams[-1]
                new_uid = new_stream.uid()

                if current_uid != new_uid:
                    logger.info(
                        f"New hardware source detected"
                        f" (UID: {new_uid}, ID: {new_stream.source_id()})"
                    )

                    if current_inlet:
                        current_inlet.close_stream()
                        del current_inlet
                        current_inlet = None
                    
                    try:
                        current_inlet = StreamInlet(new_stream)
                        current_info = xmltodict.parse(current_inlet.info().as_xml())["info"]
                        current_uid = new_uid

                        one.lsl.empty_out(current_inlet)

                        custom = current_info["desc"].get("custom", {})
                        custom = one.lsl.LSLkw(**custom)

                        source_id = current_info.get("source_id", "default_source")
                        # recording_id from custom config has higher priority than LSL source_id
                        source_id = custom.recording_id or source_id

                        log_file = os.path.join(BUILD_DIR, source_id, "logs.log")
                        mep.enable_logging(log_file, format=FORMAT)
                        logger.setLevel(logging.DEBUG)

                        channels = current_info["desc"]["channels"]["channel"]
                        parser = one.lsl.PacketParser().from_channels(channels)

                        if custom.request_reset or model is None:
                            logger.info(one.lsl.term_color("Building model ...", 32))
                            model = one.lsl.build_model(channels=channels, custom=custom)
                            model.build_dir = os.path.join(BUILD_DIR, source_id)
                            logger.info(one.lsl.term_color(f"Output directory: {model.build_dir}", 32))

                            for i, m in enumerate(model.models):
                                logger.debug(
                                    f"{i}, {model.model_names[i]}, "
                                    f"{(m.N0, m.N1, m.K, m._model.__name__, m.use_mixture, m.mcmc_kw)}",
                                )

                            target_samples = [model.ref.N0 + u for u in model.model_samples]
                            total_samples = sum(target_samples)
                            if model.share_zero:
                                total_samples -= (model.num_models - 1) * model._num_zero
                            if model.share_warm:
                                total_samples -= (model.num_models - 1) * model._num_warm

                            if tel:
                                tel.close()

                            ckpt_dir = os.path.join(model.build_dir, "checkpoints")
                            ckpt = one.CheckpointManager(ckpt_dir)

                            timings_path = os.path.join(model.build_dir, "timings.ndjson")
                            tel = one.Telemetry(timings_path, mode="ndjson", flush_every=1)

                            # Posterior outlet
                            if posterior_outlet:
                                logger.info("Closing old posterior outlet...")
                                del posterior_outlet
                                posterior_outlet = None

                            posterior_outlet = one.lsl.make_posterior_outlet(
                                name=POSTERIOR_NAME,
                                model=model,
                                logger=logger,
                            )

                            if plotter_outlet:
                                logger.info("Closing old plotter outlet...")
                                del plotter_outlet
                                plotter_outlet = None

                            plotter_outlet = one.lsl.make_plotter_outlet(
                                name=PLOTTER_NAME,
                                model=model,
                                request_reset=custom.request_reset,
                                logger=logger,
                            )

                    except Exception as e:
                        logger.exception(f"Error initializing model for UID {new_uid}.")
                        current_uid = None  # Force retry next loop

            if current_inlet and model:
                t_iter0 = one._now_ns()
                try:
                    sample, ts = current_inlet.pull_sample(timeout=0.0)
                except Exception as e:
                    logger.exception(f"Error pulling from inlet.")
                    sample = None

                if sample is not None:
                    st = one.StepTimes(step=len(model.data) + 1, tags={**current_info, "lsl_timestamp_s": ts},)
                    in_sample = parser.parse(sample)
                    if parser.packet_id is not None or parser.payload_hash is not None:
                        logger.info(f"packet_id {in_sample.packet_id}, payload_hash {in_sample.payload_hash}")
                    if in_sample.payload_hash_ok is False:
                        # Packet does not match its hash (of the rest of the
                        # packet): do not learn from it, but still propose so
                        # the hardware side does not stall.
                        logger.error(one.lsl.term_color(
                            f"payload_hash mismatch (packet_id {in_sample.packet_id}): received "
                            f"{sample[parser.payload_hash]!r}, expected {in_sample.payload_hash_expected}"
                            f" -> treated as invalid. Packet: {list(sample)}",
                            31
                        ))

                    if in_sample.is_handshake or not in_sample.trial_valid or in_sample.payload_hash_ok is False:
                        # No update on handshake / invalid / corrupted packet, send proposal without update
                        t0 = one._now_ns()
                        action = model.propose()
                        if not custom.independent_features:
                            action = model.propose()
                        else:
                            action = model.propose(feature0=in_sample.feature_scheduled)
                        model_stop = model.should_stop()
                        st.t_update_ns = 0
                        st.t_propose_ns = one._now_ns() - t0

                    else:
                        # Parse sample
                        logger.debug("before parse sample")
                        obs = one.Observation(
                            intensity=in_sample.intensity_used,
                            features=jnp.asarray(
                                [in_sample.feature_used],
                                dtype=model.ref.data.dtype_f
                            ),
                            response=jnp.asarray(
                                in_sample.response,
                                dtype=model.ref.data.dtype_y
                            ),
                        )
                        logger.debug(f"received {in_sample}")
                        logger.debug(f"processed into {obs}")
                        logger.debug("after parse sample")

                        # Update
                        logger.debug("before update")
                        t0 = one._now_ns()
                        if not custom.independent_features:
                            model_stop = model.update(obs)
                        else:
                            model_stop = model.update(obs, feature0=in_sample.feature_scheduled)
                        st.t_update_ns = one._now_ns() - t0
                        model_idx = model.current_model_idx
                        logger.debug(
                            f"{len(model.data)}/{total_samples}: "
                            f"updated ({model_idx}, {model.model_names[model_idx]}, "
                            f"{len(model.models[model_idx].data)}/"
                            f"{target_samples[model_idx]})",
                        )
                        logger.debug("after update")

                        # Send observed data for plotting
                        if plotter_outlet:
                            logger.debug("before plotter send")
                            plotter_sample = [
                                in_sample.intensity_used,
                                float(in_sample.feature_used),
                                *in_sample.response.tolist(),
                                float(model.current_model_idx),
                                float(model._last_proposal.shared),
                                float(model.models[model.current_model_idx]._last_proposal.shared),
                            ]
                            plotter_outlet.push_sample(plotter_sample)
                            logger.debug("after plotter send")
                        
                        # Send updated posterior
                        if model.posterior is not None and posterior_outlet:
                            logger.debug("before posterior send")
                            posterior_sample = []
                            for k in model.sample_sites:
                                v = np.asarray(model.posterior[k])
                                posterior_sample.extend(
                                    v.flatten(order='F')
                                    .astype(np.float32)
                                    .tolist()
                                )
                            model_idx = model.current_model_idx
                            logger.debug(
                                f"{len(model.data)}/{total_samples}: "
                                f"pushing ({model_idx}, {model.model_names[model_idx]}, "
                                f"{len(model.models[model_idx].data)}/"
                                f"{target_samples[model_idx]})",
                            )
                            posterior_sample.append(float(in_sample.feature_used))
                            posterior_sample.append(float(model_idx))
                            posterior_outlet.push_sample(posterior_sample)
                            logger.debug("after posterior send")

                        # Propose
                        logger.debug("before propose")
                        t0 = one._now_ns()
                        caps = in_sample.intensity_max
                        if not np.array_equal(model.grid_max_eff, caps):
                            model.grid_max_eff = caps
                            logger.info(f"grid_max_eff changed to {caps.tolist()}")
                        if not custom.independent_features:
                            action = model.propose()
                        else:
                            action = model.propose(feature0=in_sample.feature_scheduled)
                        st.t_propose_ns = one._now_ns() - t0
                        logger.debug("after propose")

                    # Network send
                    logger.debug("before network send")
                    t0 = one._now_ns()
                    out_sample = [
                        action.x,
                        float(action.f[0]),
                        float(model.current_model_idx),
                        float(model_stop),
                    ]
                    logger.debug(
                        f"{len(model.data)}/{total_samples}: "
                        f"sending {out_sample} ...",
                    )
                    outlet.push_sample(out_sample)
                    st.t_step_ns = one._now_ns() - t0
                    logger.debug("after network send")

                    # Checkpoint
                    logger.debug("before checkpoint")
                    t0 = one._now_ns()
                    ckpt.save(
                        step=len(model.data),
                        agent_state=model.state_dict(),
                        env_state={
                            "stream_info": current_info,
                            "sample": sample,
                            "in_sample": in_sample.state_dict(),
                            "out_sample": out_sample,
                        },
                    )
                    st.t_ckpt_ns = one._now_ns() - t0
                    logger.debug("after checkpoint")

                    # Write iteration timings
                    st.t_iter_ns = one._now_ns() - t_iter0
                    if tel:
                        tel.add(st)

                    logger.info(one.lsl.term_color(
                        f"{len(model.data)}/{total_samples}: "
                        f"update: {st.t_update_ns / 1e9:.3f}s, "
                        f"propose: {st.t_propose_ns / 1e9:.3f}s, "
                        f"send: {st.t_step_ns / 1e9:.3f}s, "
                        f"iter: {st.t_iter_ns / 1e9:.3f}s",
                        32
                    ))

                    status = ", ".join(
                        (
                            f"{one.lsl.term_color(f'[{i}]', 35)}{name}: "
                            f"{len(m.data)}/{tot}"
                        )
                        for i, (name, m, tot) in enumerate(zip(
                            model.model_names, model.models, target_samples
                        ))
                    )
                    logger.info(
                        f"{len(model.data)}/{total_samples}: "
                        f"progress {status}"
                    )
 
            time.sleep(0.01)
    
    except KeyboardInterrupt:
        logger.exception("Shutdown signal received. Cleaning up ...")

    finally:
        if model is not None:
            logger.info(one.lsl.term_color(f"Finishing...", 32))
            logger.info(one.lsl.term_color(f"Output directory: {model.build_dir}", 32))

        if tel:
            tel.close()

        if current_inlet:
            current_inlet.close_stream()
            del current_inlet

        if posterior_outlet:
            del posterior_outlet

        if plotter_outlet:
            del plotter_outlet

        del outlet

        one._shutdown_executors()
        logger.info("Agent shutdown complete.")


if __name__ == '__main__':
    main()
