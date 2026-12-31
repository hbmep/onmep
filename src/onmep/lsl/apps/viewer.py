import logging

import hbmep as mep
import matplotlib.pyplot as plt
import onmep as one
import xmltodict
from pylsl import StreamInlet, resolve_byprop

logger = logging.getLogger("VIEWER")


def run_viewer(
    inlet_name: str,
    *,
    log_format: str = "%(name)s - %(message)s",
    log_level: int | str = logging.INFO,
):
    """
    Display live observations and estimated curves from the onMEP agent.

    The viewer subscribes to the agent's plotter and posterior streams.
    It updates the figure as data arrive and runs until interrupted.
    A graphical desktop is required to display the figure.

    Parameters
    ----------
    inlet_name : str
        Inlet name passed to ``onmep.run_agent``. The viewer derives
        both stream names from it.
    log_format : str
        Format string for log messages.
    log_level : int or str
        Logging level, such as ``logging.INFO`` or ``"DEBUG"``.
    """
    mep.enable_logging(level=log_level, format=log_format)

    steam_names = one.stream_names(inlet_name)
    logger.info("Plotter inlet: %s", steam_names["plotter"])
    logger.info("Posterior inlet: %s", steam_names["posterior"])

    current_inlet = None
    current_uid = None
    figure = None

    posterior_inlet = None
    posterior_uid = None
    posterior_custom = None

    try:
        while True:
            streams = resolve_byprop(
                prop="name",
                value=steam_names["plotter"],
                timeout=1.0,
            )

            if streams:
                new_stream = streams[-1]
                new_uid = new_stream.uid()

                if current_uid != new_uid:
                    logger.info(
                        f"New hbmep source detected"
                        f" (UID: {new_uid}, ID: {new_stream.source_id()})"
                    )

                    if current_inlet is not None:
                        current_inlet.close_stream()
                        current_inlet = None

                    try:
                        current_inlet = StreamInlet(new_stream)
                        current_info = xmltodict.parse(
                            current_inlet.info().as_xml()
                        )["info"]

                        one.empty_out(current_inlet)

                        custom = one.Plotter_kw(
                            **(current_info["desc"].get("custom") or {})
                        )

                        if custom.reset_connection or figure is None:
                            plt.close("all")
                            logger.info("Building figure ...")
                            figure = one.Figure(custom=custom)

                        if custom.recording_id:
                            figure.fig.canvas.manager.set_window_title(
                                custom.recording_id
                            )

                        current_uid = new_uid

                    except Exception:
                        logger.exception(f"Error initializing plotter for UID {new_uid}.")
                        if current_inlet is not None:
                            current_inlet.close_stream()
                            current_inlet = None
                        current_uid = None

            post_streams = resolve_byprop(
                prop="name",
                value=steam_names["posterior"],
                timeout=1.0,
            )

            if post_streams:
                new_post_stream = post_streams[-1]
                new_post_uid = new_post_stream.uid()

                if posterior_uid != new_post_uid:
                    logger.info(
                        f"New posterior source detected"
                        f" (UID: {new_post_uid}, ID: {new_post_stream.source_id()})"
                    )

                    if posterior_inlet is not None:
                        posterior_inlet.close_stream()
                        posterior_inlet = None

                    try:
                        posterior_inlet = StreamInlet(new_post_stream)
                        posterior_info = xmltodict.parse(
                            posterior_inlet.info().as_xml()
                        )["info"]

                        one.empty_out(posterior_inlet)

                        posterior_custom = one.Posterior_kw(
                            **(posterior_info["desc"].get("custom") or {})
                        )
                        posterior_uid = new_post_uid

                    except Exception:
                        logger.exception(
                            f"Error initializing posterior for UID {new_post_uid}."
                        )
                        if posterior_inlet is not None:
                            posterior_inlet.close_stream()
                            posterior_inlet = None
                        posterior_uid = None
                        posterior_custom = None

            samples = None
            if current_inlet is not None and figure is not None:
                try:
                    samples, _ = current_inlet.pull_chunk(timeout=0.0)
                except Exception as exc:
                    logger.info(f"Error pulling from inlet: {exc}")

            if samples:
                for sample in samples:
                    figure.plot_sample(sample=sample)

                figure.fig.canvas.draw_idle()

            latest_post = None
            if posterior_inlet is not None and figure is not None:
                while True:
                    post_sample, _ = posterior_inlet.pull_sample(timeout=0.0)
                    if post_sample is None:
                        break
                    latest_post = post_sample

            if latest_post is not None and posterior_custom is not None:
                figure.plot_posterior(sample=latest_post, custom=posterior_custom)
                figure.fig.canvas.draw_idle()

            plt.pause(0.03)

    except KeyboardInterrupt:
        logger.info("Shutdown signal received. Cleaning up ...")

    finally:
        if current_inlet is not None:
            current_inlet.close_stream()

        if posterior_inlet is not None:
            posterior_inlet.close_stream()

        if figure is not None:
            plt.close("all")

        logger.info("Figure shutdown complete.")
