import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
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

import hbmep as mep
import onmep as one

import xmltodict
from pylsl import StreamInlet, resolve_byprop
import matplotlib.pyplot as plt

from constants import (
    UNIQUE_ID,
    PLOTTER_NAME,
    POSTERIOR_NAME,
    FORMAT
)

logger = logging.getLogger("PLOTTER")


def main():
    mep.enable_logging(format=FORMAT)

    current_inlet = None
    current_uid = None
    current_info = None

    figure = None

    posterior_inlet = None
    posterior_uid = None
    posterior_info = None
    posterior_custom = None

    try:
        while True:
            streams = resolve_byprop(
                prop='name',
                value=PLOTTER_NAME,
                timeout=1.0
            )

            if streams:
                new_stream = streams[-1]
                new_uid = new_stream.uid()

                if current_uid != new_uid:
                    logger.info(
                        f"New hbmep source detected"
                        f" (UID: {new_uid}, ID: {new_stream.source_id()})"
                    )
                
                    if current_inlet:
                        current_inlet.close_stream()
                        del current_inlet
                        current_inlet = None

                    try:
                        current_inlet = StreamInlet(new_stream)
                        current_info = xmltodict.parse(
                            current_inlet.info().as_xml()
                        )["info"]
                        current_uid = new_uid

                        one.lsl.empty_out(current_inlet)

                        custom = current_info["desc"].get("custom", {})
                        custom = one.lsl.Plotterkw(**custom)

                        if custom.request_reset or figure is None:
                            plt.close("all")
                            logger.info("Building figure ...")
                            figure = one.lsl.Figure(custom=custom)

                    except Exception as e:
                        logger.exception(f"Error initializing model for UID {new_uid}.")
                        current_uid = None  # Force retry next loop

            post_streams = resolve_byprop(
                prop="name",
                value=POSTERIOR_NAME,
                timeout=0.0,
            )

            if post_streams:
                new_post_stream = post_streams[-1]
                new_post_uid = new_post_stream.uid()

                if posterior_uid != new_post_uid:
                    logger.info(
                        f"New posterior source detected"
                        f" (UID: {new_post_uid}, ID: {new_post_stream.source_id()})"
                    )

                    if posterior_inlet:
                        posterior_inlet.close_stream()
                        del posterior_inlet
                        posterior_inlet = None

                    try:
                        posterior_inlet = StreamInlet(new_post_stream)
                        posterior_info = xmltodict.parse(
                            posterior_inlet.info().as_xml()
                        )["info"]
                        posterior_uid = new_post_uid

                        one.lsl.empty_out(posterior_inlet)

                        posterior_custom = posterior_info["desc"].get("custom", {})
                        posterior_custom = one.lsl.Posteriorkw(**posterior_custom)
                    
                    except Exception as e:
                        logger.exception(f"Error initializing posterior for UID {new_post_uid}.")
                        posterior_uid = None

            samples = None
            if current_inlet and figure:
                try:
                    samples, _ = current_inlet.pull_chunk(timeout=0.0)
                except Exception as e:
                    logger.info(f"Error pulling from inlet: {e}")
                    samples = None

            if samples:
                for sample in samples:
                    figure.plot_sample(sample=sample)

                figure.fig.canvas.draw_idle()
            
            latest_post = None
            if posterior_inlet and figure:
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
        logger.exception("Shutdown signal received. Cleaning up ...")

    finally:
        if current_inlet:
            current_inlet.close_stream()
            del current_inlet

        if posterior_inlet:
            posterior_inlet.close_stream()
            del posterior_inlet

        if figure is not None:
            logger.info("Finishing...")
            plt.close("all")
            del figure

        logger.info("Figure shutdown complete.")


if __name__ == "__main__":
    main()
