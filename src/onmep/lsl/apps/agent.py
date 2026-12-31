import os
import json
import time
import logging

import hbmep as mep
import onmep as one
from onmep.lsl.default_kw import LSL_kw
import numpy as np
from jax import numpy as jnp

import xmltodict
from pylsl import StreamInlet, resolve_byprop

logger = logging.getLogger("ONMEP")


def run_agent(
    inlet_name: str,
    *,
    output_dir: str | os.PathLike,
    config_cls: type[LSL_kw] = LSL_kw,
    log_format: str = "%(name)s - %(message)s",
    log_level: int | str = logging.INFO,
):
    """
    Run the onMEP agent and listen for experiment requests over LSL.

    A stimulator sends the experiment settings and trial
    observations. The agent updates the requested models, publishes stimulus
    proposals and viewer streams, and saves checkpoints. The call blocks
    until interrupted.

    Parameters
    ----------
    inlet_name : str
        Name of the LSL stream published by the stimulator.
        The agent derives its outlet names from this name.
    output_dir : str or os.PathLike
        Parent directory for recording logs, checkpoints, and timing data.
        Each recording is saved in a subdirectory named by its recording ID
        sent by the stimulator.
    config_cls : type[LSL_kw], default=LSL_kw
        Schema used to validate incoming experiment requests. Pass a subclass
        with validators to enforce fixed settings before the scheduler is built.
    log_format : str
        Format string for log messages.
    log_level : int or str
        Logging level, such as ``logging.INFO`` or ``"DEBUG"``.
    """
    output_dir = os.path.expanduser(output_dir)
    stream_names = one.stream_names(inlet_name)

    mep.enable_logging(level=log_level, format=log_format)
    logger.info("Agent inlet: %s", stream_names["input"])
    logger.info("Proposal outlet: %s", stream_names["proposal"])
    logger.info("Plotter outlet: %s", stream_names["plotter"])
    logger.info("Posterior outlet: %s", stream_names["posterior"])

    outlet = one.make_outlet(name=stream_names["proposal"])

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
            streams = resolve_byprop(
                prop='name', value=stream_names["input"], timeout=1.0
            )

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

                        one.empty_out(current_inlet)

                        desc = current_info["desc"]
                        request_kw = json.loads(desc["onmep"]["experiment_json"])

                        hbmep_kw = request_kw.pop("hbmep", {})
                        session_kw = {
                            key: request_kw.pop(key)
                            for key in ("recording_id", "reset_connection", "seed")
                            if key in request_kw
                        }

                        custom = config_cls(
                            **session_kw,
                            onmep=request_kw,
                            hbmep=hbmep_kw,
                        )
                        source_id = custom.recording_id or current_info.get("source_id", "default_source")
                        log_file = os.path.join(output_dir, source_id, "logs.log")
                        mep.enable_logging(log_file, level=log_level, format=log_format)

                        channels = current_info["desc"]["channels"]["channel"]
                        parser = one.PacketParser.from_channels(channels)

                        if custom.reset_connection or model is None:
                            logger.info(one.term_color("Building model ...", 32))
                            model = one.build_scheduler(channels=channels, custom=custom)
                            model.output_dir = os.path.join(output_dir, source_id)
                            logger.info(one.term_color(f"Output directory: {model.output_dir}", 32))

                            for i, m in enumerate(model.models):
                                logger.debug(
                                    f"{i}, {model.model_names[i]}, "
                                    f"{(m.N0, m.N1, m.K, m._model.__name__, m.use_mixture, m.mcmc_kw)}",
                                )

                            target_samples = [model.ref.N0 + u for u in model.model_samples]
                            total_samples = sum(target_samples)
                            total_samples -= (model.num_models - 1) * (
                                model._num_zero + model._num_warm
                            )

                            if tel:
                                tel.close()

                            ckpt_dir = os.path.join(model.output_dir, "checkpoints")
                            os.makedirs(ckpt_dir, exist_ok=True)
                            ckpt = one.CheckpointManager(ckpt_dir)

                            timings_path = os.path.join(model.output_dir, "timings.ndjson")
                            tel = one.Telemetry(timings_path, mode="ndjson", flush_every=1)

                            # Posterior outlet
                            if posterior_outlet:
                                logger.info("Closing old posterior outlet...")
                                del posterior_outlet
                                posterior_outlet = None

                            posterior_outlet = one.make_posterior_outlet(
                                name=stream_names["posterior"],
                                model=model,
                                logger=logger,
                            )

                            if plotter_outlet:
                                logger.info("Closing old plotter outlet...")
                                del plotter_outlet
                                plotter_outlet = None

                            plotter_outlet = one.make_plotter_outlet(
                                name=stream_names["plotter"],
                                model=model,
                                reset_connection=custom.reset_connection,
                                recording_id=source_id,
                                logger=logger,
                            )

                    except Exception as e:
                        logger.exception(f"Error initializing model for UID {new_uid}.")
                        current_uid = None  # Force retry next loop

            if current_uid is not None and current_inlet and model:
                t_iter0 = one._now_ns()
                try:
                    sample, ts = current_inlet.pull_sample(timeout=0.0)
                except Exception as e:
                    logger.exception(f"Error pulling from inlet.")
                    sample = None

                if sample is not None:
                    st = one.StepTimes(
                        step=len(model.data) + 1,
                        tags={**current_info, "lsl_timestamp_s": ts},
                    )
                    in_sample = parser.parse(sample)

                    if in_sample.is_handshake or not in_sample.trial_valid:
                        # Send proposal without update on handshake or trial invalid
                        t0 = one._now_ns()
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
                        model_stop = model.update(obs, feature0=in_sample.feature_used)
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
                        if caps.size and not np.array_equal(model.safe_max, caps):
                            model.safe_max = caps
                            logger.info(f"safe_max changed to {caps.tolist()}")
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

                    logger.info(one.term_color(
                        f"{len(model.data)}/{total_samples}: "
                        f"update: {st.t_update_ns / 1e9:.3f}s, "
                        f"propose: {st.t_propose_ns / 1e9:.3f}s, "
                        f"send: {st.t_step_ns / 1e9:.3f}s, "
                        f"iter: {st.t_iter_ns / 1e9:.3f}s",
                        32
                    ))

                    status = ", ".join(
                        (
                            f"{one.term_color(f'[{i}]', 35)}{name}: "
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
            logger.info(one.term_color(f"Finishing...", 32))
            logger.info(one.term_color(f"Output directory: {model.output_dir}", 32))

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
