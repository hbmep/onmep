# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---
#
# %% [markdown]
# (connecting-over-lsl)=
# # Using LSL to connect to a remote agent
#
# The agent can run on one computer while the stimulator runs on another.
# This example uses the simulator from {ref}`getting_started` to test the
# connection. Each code block is a separate command to run on the
# indicated computer.
#
# ## Choose an inlet name
#
# Use the same inlet name on both computers. Here we use
# `onmep_connection`. The agent discovers the stimulator's stream by
# this name, and the stimulator listens for proposals on
# `onmep_connection_proposal`.
#
# ## Configure stream discovery
#
# If LSL already discovers streams across the two computers, you can
# start the agent and simulator below. If discovery fails, create an
# `lsl_api.cfg` file on both computers and list their reachable IP
# addresses under `KnownPeers`.
#
# ```ini
# [lab]
# KnownPeers = {192.168.1.17, 192.168.1.18}
# SessionID = onmep-demo
# ```
#
# Replace the example addresses with those of your two computers. Use
# the same `SessionID` on both. Both computers need to discover each
# other because each publishes a stream that the other reads.
#
# On each computer, save the configuration as `lsl_api.cfg`. Change
# to the directory containing that file before launching the agent,
# stimulator, or viewer. LSL looks for `lsl_api.cfg` in the current
# working directory.
#
# Alternatively, to launch from another directory, set `LSLAPICFG` to the absolute
# path of the configuration file before launching Python. A valid file
# specified by `LSLAPICFG` takes precedence over the file in the working
# directory.
#
# In Bash, run:
#
# ```bash
# export LSLAPICFG="/absolute/path/to/lsl_api.cfg"
# ```
#
# In PowerShell, run:
#
# ```powershell
# $env:LSLAPICFG = "C:\path\to\lsl_api.cfg"
# ```
#
# Launch Python from the same terminal where you set the variable.
# For details, see the [LSL configuration guide](https://labstreaminglayer.readthedocs.io/projects/liblsl/guide/configuration.html).
#
# ## Start the agent
#
# On the agent computer, launch the agent in its own terminal. The agent
# saves checkpoints under the output directory on this computer.
#
# ```python
# from pathlib import Path
#
# import onmep as one
#
# output_dir = os.path.join(os.getcwd(), "agent-computer")
# os.makedirs(output_dir, exist_ok=True)
# one.run_agent("onmep_connection", output_dir=output_dir)
# ```
#
# ## Start the simulator
#
# On the second computer, follow {ref}`getting_started` to download the
# TOML file and extract the population posterior. Keep `learn_posterior/`
# next to `experiment.toml` in `onmep-getting-started/` so the simulator
# can resolve the posterior path relative to the TOML file.
#
# From the directory containing `onmep-getting-started/`, run:
#
# ```python
# import onmep as one
#
# one.run_simulator(
#     "onmep_connection",
#     toml_path="onmep-getting-started/experiment.toml",
# )
# ```
#
# Once the handshake succeeds, the simulator logs `Handshake successful`
# and starts sending simulated observations. If the handshake stalls,
# check the inlet name, the `SessionID` on both computers, and whether
# the network permits LSL traffic between them. See the
# [LSL network troubleshooting guide](https://labstreaminglayer.readthedocs.io/info/network-connectivity.html).
#
# ## Start the live viewer (optional)
#
# On a computer with a graphical desktop, start the viewer in a separate
# terminal with the same inlet name. If the viewer runs on a third
# computer and needs `KnownPeers` for discovery, include the agent
# computer's address in the viewer's LSL configuration and use the same
# `SessionID`.
#
# ```python
# import onmep as one
#
# one.run_viewer("onmep_connection")
# ```
#
# Press Ctrl+C in the agent and viewer terminals when you are done.
# For the stream metadata and packet layouts used by a hardware client,
# see {ref}`lsl-protocol`.
