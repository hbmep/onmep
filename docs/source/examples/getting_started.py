# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# (getting_started)=
# # Getting Started
#
# onMEP has two main components:
#
# - The **agent** runs continuously and listens for experiment requests.
# - The **stimulator** connects to the agent with an experiment configuration
#   specifying the requested adaptive design, the number of samples,
#   and other settings.
#   It sends each trial's observations back to the agent.
#
# An optional **live viewer** listens to streams published by the agent.
# It plots the collected observations and the estimated recruitment curves.
#


# %% [markdown]
# ## Start the agent
#
# Start the agent by specifying an inlet name and an output directory.
# The agent listens on that inlet and proposes stimuli according to the
# experiment settings sent by the stimulator that connects to it.
# After each new observation, the agent saves a checkpoint in the output
# directory.
# Each checkpoint records the experiment's progress up to that
# point, including the collected data and estimated curves.
# Later, we'll show how to load these checkpoints after the session ends.

# %% tags=["remove-output"]
import os
import multiprocessing as mp

import onmep as one

if __name__ == "__main__":
    # Choose inlet name
    inlet_name = "onmep_connection"

    # Choose output directory
    current_dir = os.getcwd()
    output_dir = os.path.join(current_dir, "onmep-getting-started")
    os.makedirs(output_dir, exist_ok=True)
    
    # Start the agent in background
    context = mp.get_context("spawn")
    agent = context.Process(
        target=one.run_agent,
        kwargs=dict(inlet_name=inlet_name, output_dir=output_dir)
    )
    agent.start()


# %% [markdown]
# ## Start the live viewer
#
# Optionally, start the viewer with the same inlet name on a machine with
# a graphical desktop.
# It waits for the agent's streams and opens the figure when the
# stimulator connects.


# %% tags=["remove-output"]
if __name__ == "__main__":
    # Start the viewer in background
    viewer = context.Process(
        target=one.run_viewer,
        kwargs=dict(inlet_name=inlet_name)
    )
    viewer.start()


# %% [markdown]
# ## Connect a stimulator
#
# The agent is now listening, along with the viewer if you started it.
# The stimulator has to initiate the connection. In this example, we use the
# built-in simulator in place of a physical stimulator. It generates
# realistic synthetic responses at the stimuli proposed by the agent.
#
# This simulator uses a population posterior estimated from TMS data
# collected from 13 healthy participants. Download and extract the
# [posterior](https://github.com/hbmep/hbmep/releases/download/v0.10.0/learn_posterior.zip)
# in the output directory.

# %% tags=["skip-execution"]
from shutil import unpack_archive
from urllib.request import urlretrieve

if __name__ == "__main__":
    # Download and extract the posterior
    os.makedirs(output_dir, exist_ok=True)
    url = "https://github.com/hbmep/hbmep/releases/download/v0.10.0/learn_posterior.zip"
    archive = os.path.join(output_dir, "learn_posterior.zip")
    urlretrieve(url, archive)
    unpack_archive(archive, output_dir)


# %% tags=["remove-cell"]
from shutil import unpack_archive
from urllib.request import urlretrieve

if __name__ == "__main__":
    os.makedirs(output_dir, exist_ok=True)
    model_dir = os.path.join(output_dir, "learn_posterior")

    if not (
        os.path.isfile(os.path.join(model_dir, "model_state.pkl"))
        and os.path.isdir(os.path.join(model_dir, "posterior"))
    ):
        url = "https://github.com/hbmep/hbmep/releases/download/v0.10.0/learn_posterior.zip"
        archive = os.path.join(output_dir, "learn_posterior.zip")
        urlretrieve(url, archive)
        unpack_archive(archive, output_dir)


# %% [markdown]
# The extracted posterior is now in `learn_posterior/` inside
# the output directory.
# The simulator will load it to generate synthetic responses,
# as described below.

# %% [markdown]
# ## Making the connection
#
# The recommended way to connect is via a TOML configuration file that describes
# the experiment.
# Begin by downloading [experiment.toml](https://raw.githubusercontent.com/hbmep/onmep/refs/heads/docs-data/configs/experiment.toml)
# into the output directory.
# It contains the minimal settings needed to connect.
# The simulator reads the file and sends the experiment request
# to the agent.
# For a template with additional scheduler, agent, and inference settings,
# see {ref}`configuration`.

# %% tags=["remove-output"]
if __name__ == "__main__":
    # Download the TOML file
    url = (
        "https://raw.githubusercontent.com/hbmep/onmep/refs/heads/"
        "docs-data/configs/experiment.toml"
    )
    toml_path = os.path.join(output_dir, "experiment.toml")
    urlretrieve(url, toml_path)

# %% [markdown]
# ```toml
# [onmep]
# recording_id = "experiment01"
# reset_connection = true
# seed = 324
#
# [onmep.scheduler]
# models = "eig"
# samples = "40"
#
# [onmep.base_agent]
# N0 = 8
# N1 = 3
#
# [onmep.hbmep.model]
# model = "rectified_logistic"
# use_mixture = true
#
# [onmep.simulator]
# model_dir = "./learn_posterior"
# seed = 310
# ```
#
# - `recording_id` names the recording folder. In this example, the agent
#   saves its output in `experiment01/` within the output directory.
#   `reset_connection = true` requests a fresh session.
#   The top-level `seed = 324` sets the agent's random seed. We specify it
#   here for reproducibility. You can omit it for a typical session.
# - `models = "eig"` selects the expected information gain (EIG) adaptive
#   design. `samples = "40"` sets the sample budget after the initial
#   zero-intensity trials. `N0` sets the number of zero-intensity trials,
#   and `N1` sets the number of uniformly sampled warm-up trials within
#   that budget. In total, the agent will collect `N0 + 40` observations,
#   of which `40 - N1` are collected at stimuli proposed using EIG.
# - `model = "rectified_logistic"` selects the rectified-logistic
#   generative model.
#   `use_mixture = true` enables the outlier component.
# - `[onmep.simulator]` sets the posterior directory and the simulator's
#   random seed.
#   This block is ignored when connecting a hardware stimulator.

# %% [markdown]
# ## Start the simulator and connect to the agent
#
# Finally, we start the simulator with the agent's inlet name. It handshakes
# with the agent, receives a proposal, and sends back a simulated response.
# This repeats until the agent sends a stop signal.
# In this example, the simulator respects the agent's stop signal and ends
# the experiment after collecting `N0 + 40` observations.
# A hardware stimulator may ignore the stop signal and continue collecting
# observations as needed.

# %% tags=["skip-execution"]
if __name__ == "__main__":
    # Start the simulator in foreground
    one.run_simulator(inlet_name, toml_path=toml_path)


# %% tags=["remove-cell"]
from pathlib import Path

if __name__ == "__main__":
    checkpoint_dir = Path(output_dir) / "experiment01" / "checkpoints"
    has_step_48 = any(
        path.is_file() and path.stem.removeprefix("step_").lstrip("0") == "48"
        for path in checkpoint_dir.glob("step_*.pkl")
    )
    if not has_step_48:
        one.run_simulator(inlet_name, toml_path=toml_path)


# %% [markdown]
# The screenshot below shows what it looks like when we start the three
# processes in separate terminal panes. Each pane shows the log messages
# from the agent, viewer, or simulator. The live plot shows the estimated
# curves at the final checkpoint, as rendered by the viewer.
#
# In the plot, the red circle marks the most recently collected observation.
# The vertical red dashed line shows the estimated threshold, along with a
# posterior density plot that is too narrow to see clearly because there
# is little uncertainty in the threshold estimate.
# The shaded band shows the 95% highest density interval for the estimated
# recruitment curve. Note that this is different from the posterior predictive
# intervals, which are meant to capture most of the data. We omit them because
# they are computationally demanding to display live.
#

# %% tags=["remove-input"]
from pathlib import Path
from urllib.request import urlopen

from IPython.display import Image, display

if __name__ == "__main__":
    screen_path = Path(output_dir) / "screen.png"
    screen_path.parent.mkdir(parents=True, exist_ok=True)

    screen_url = (
        "https://raw.githubusercontent.com/hbmep/onmep/"
        "refs/heads/docs-data/data/screen.png"
    )
    with urlopen(screen_url, timeout=30) as response:
        screen_path.write_bytes(response.read())

    display(Image(filename=str(screen_path), embed=True))


# %% [markdown]
# ## Loading the saved checkpoints
#
# The agent saves checkpoints in `experiment01/checkpoints/` within the
# output directory. This session collects `N0 + 40 = 48` observations, so
# the final checkpoint is at step 48.
#
# We load it with `CheckpointManager` and use its `agent_state` entry to
# restore the scheduler and the EIG agent, including the observations collected
# during the session.

# %% tags=["remove-output"]
if __name__ == "__main__":
    # Load the latest checkpoint
    checkpoint_dir = os.path.join(output_dir, "experiment01", "checkpoints")
    manager = one.CheckpointManager(checkpoint_dir)
    checkpoint = manager.load_step(48)

    # Restore the scheduler
    scheduler = one.Scheduler()
    scheduler.load_state_dict(checkpoint["agent_state"])

    # Access the EIG adaptive agent
    model = scheduler.models[0]

    # Access the collected observations as a dataframe
    df = model.data.to_df(**model.variables)

    # Access the parameters
    posterior = model.posterior.as_dict()


# %% [markdown]
# ## Visualizing the curves
#
# Since every onMEP agent is also an
# [hbMEP model](https://hbmep.github.io/hbmep/examples/getting_started.html),
# we can use it to generate posterior predictions and plot the estimated
# curves. The plot is saved as `curves.pdf` in the output directory.

# %% tags=["remove-output"]
if __name__ == "__main__":
    # Create prediction dataframe
    prediction_df = model.make_prediction_dataset(df=df, num_points=1000)

    # Use the model to predict on the prediction dataframe
    predictive = model.predict(df=prediction_df, posterior=posterior)

    # Plot estimated curves
    output_path = os.path.join(output_dir, "curves.pdf")
    model.plot_curves(
        df=df,
        output_path=output_path,
        prediction_df=prediction_df,
        predictive=predictive,
        posterior=posterior,
    )


# %% tags=["remove-input"]
import hbmep as mep
from util import plot

if __name__ == "__main__":
    plot(
        df=df,
        **model.variables,
        posterior=posterior,
        prediction_df=prediction_df,
        predictive=predictive,
        predictive_hdi_var=mep.site.obs,
        predictive_hdi_prob=0.95,
    )


# %% [markdown]
# In this plot, the shaded band shows the 95% highest density interval
# of the posterior predictive distribution and contains most of the data.


# %% [markdown]
# ## Stop the agent and viewer
#
# The agent and viewer will continue listening for new requests in the
# background.
# However, we will stop them now that the example is complete.

# %% tags=["remove-output"]
if __name__ == "__main__":
    for process in (locals().get("viewer"), agent):
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join()


# %% [markdown]
# ## The trial packet
#
# The stimulator declares its channels in the LSL stream metadata. It sends
# float64 values in the declared order.
#
# | Channel type | Decoded type | Meaning |
# | --- | --- | --- |
# | is_handshake | bool | `1.0` marks a handshake. `0.0` marks a trial. |
# | intensity_used | float | Stimulus intensity used for the trial. |
# | intensity_max | float | Updated intensity cap for subsequent proposals. |
# | response | float | One measured value per response channel. |
#
# The maximum stimulation intensity may change during an experiment
# based on the participant’s tolerance.
# Including `intensity_max` in each trial packet lets the stimulator
# update the cap. The agent uses the latest cap when proposing the next
# intensity, which can be at or below that cap.
#
# The agent always replies with a proposed intensity, feature index,
# model index, and stop flag, in that order.
# Most users will run experiments with a single feature level and a
# single model, as in this example.
# In that case, both indices are always 0 and can be ignored.
#
# However, when an experiment uses multiple stimulation configurations, such as
# different electrode combinations in a spinal cord stimulation array,
# the feature index identifies the proposed configuration.
# When multiple models are requested, say for model comparison or an ensemble,
# the model index identifies which model made the proposal.
# See {ref}`lsl-protocol` for the full packet structure and
# {ref}`experiment-configuration` for the full TOML template
# for configuring these settings.
#
# Lastly, review the implementation of [`onmep.run_simulator`](https://github.com/hbmep/onmep/blob/main/src/onmep/lsl/apps/simulator.py)
# as a reference for connecting a hardware stimulator to the agent,
# exchanging packets, and implementing your own stopping rule.
#
# The stimulator, agent, and viewer are typically run on separate computers.
# See [Using LSL to connect to a remote agent](./connecting_over_lsl.html)
# for a multi-computer setup.
