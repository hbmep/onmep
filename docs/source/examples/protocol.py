# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---
#
# %% [markdown]
# (lsl-protocol)=
# # LSL protocol
#
# This page describes how a stimulator connects to an onMEP agent,
# receives proposals, and sends back observations. The simulator in
# {ref}`getting_started` uses the same protocol.

# %% [markdown]
# ## Stream names
#
# Choose one inlet name for the experiment and use it for the agent,
# stimulator, and optional viewer. With `onmep_connection` as the inlet
# name, the streams are:
#
# | Stream name | Publisher | Subscriber | Contents |
# | --- | --- | --- | --- |
# | onmep_connection | Stimulator | Agent | Handshake and trial packets |
# | onmep_connection_proposal | Agent | Stimulator | Proposals and stop flag |
# | onmep_connection_plotter | Agent | Viewer | Collected observations and plotting metadata |
# | onmep_connection_posterior | Agent | Viewer | Posterior samples |
#
# The stimulator uses the first two streams. The viewer uses the last two.

# %% [markdown]
# ## Describe the experiment
#
# The agent reads the experiment request from the stimulator outlet's LSL
# metadata. The simulator loads the request settings from a TOML file.
#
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
# [onmep.hbmep.model]
# model = "rectified_logistic"
# use_mixture = true
#
# [onmep.base_agent]
# K = 1
# N0 = 8
# N1 = 3
# ```
#
# This requests expected information gain (EIG) with 40 observations after
# the initial eight zero-intensity trials. The 40 include three uniformly
# sampled warm-up trials. `recording_id` names the recording directory,
# `reset_connection = true` requests a fresh session, and `seed` sets the
# agent's random seed.
#
# `K` sets the number of feature levels, indexed from `0` to `K - 1`.
# A feature level can represent a stimulation configuration, such as an
# electrode combination. With `K = 1`, the agent always proposes feature
# index `0`.
# The {ref}`two-feature channel layout below <two-feature-channel-layout>`
# uses `K = 2`, with feature levels `0` and `1`.
#
# The stimulator sends one `intensity_max` value per feature level, in
# feature order. When `K > 1`, `feature_used` reports the level used for
# the completed trial. The optional `feature_scheduled` field specifies
# the level for the next proposal. If omitted or set to `NaN`, the agent
# chooses the level.
#
# To write the request, take the contents of the outer `[onmep]` table,
# omit its `simulator` table if present, and serialize the remaining
# dictionary as JSON. Store that JSON string in `desc/onmep/experiment_json`
# on the stimulator outlet. For example, `[onmep.scheduler]` becomes
# `scheduler` in the JSON, and `[onmep.hbmep.model]` becomes `hbmep.model`.
#
# For example, in Python, given a TOML dictionary `config` and the stimulator's
# `StreamInfo` object `info`, write the request before creating the outlet:
#
# ```python
# import json
#
# request = dict(config["onmep"])
# request.pop("simulator", None)
# info.desc().append_child("onmep").append_child_value(
#     "experiment_json", json.dumps(request, allow_nan=False)
# )
# ```
#
# See {ref}`experiment-configuration` for the full TOML template and
# how to request multiple feature levels or models.

# %% [markdown]
# ## Declare the trial channels
#
# Use a float64 LSL stream (`cf_double64`). Under `desc/channels`, add one
# `channel` entry per value in wire order. Each entry declares a `label`
# and a `type`.
# The agent uses each channel's `type` to interpret its value and its
# `label` to name the corresponding variable. For example, `type="response"`
# marks a measured response, `label="PKPK_APB"` names it.
#
# | Channel type | Decoded type | Required? | Meaning |
# | --- | --- | --- | --- |
# | is_handshake | bool | Yes | `1.0` marks a handshake. `0.0` marks a trial. |
# | intensity_used | float | Yes | Stimulus intensity used for the trial. |
# | intensity_max | float | Yes, one per feature level | Updated intensity cap for subsequent proposals. Send caps in feature order. |
# | response | float | Yes, one per response | Measured response for the trial. Send in response order. |
# | feature_used | int | Only with multiple feature levels `K>1` | Zero-based index of the configuration used for the trial. If omitted, the agent uses 0. |
# | feature_scheduled | int or None | No | Zero-based feature index for the next proposal. Omit the channel or send `NaN` to let the agent choose. |
#
# The maximum stimulation intensity may change during an experiment based
# on the participant's tolerance. Including `intensity_max` in the trial
# packet lets the stimulator update the cap as the experiment proceeds.
# After a valid trial, the agent applies the cap before proposing the next
# intensity.
#
# `feature_used` describes the trial that just happened.
# `feature_scheduled` constrains the proposal for the next trial.
# If `feature_scheduled` is omitted or set to `NaN`, the agent chooses
# both the feature level and the intensity for that level. If the stimulator
# supplies a scheduled feature index, the agent chooses the intensity for that feature
# level and returns the supplied index in the proposal packet.
# This way, either the user can control which feature levels the agent explores,
# for example in brain mapping, or let the agent decide which feature
# levels to explore, for example in SCS array optimization.
#
# For example, with one feature level and three muscles, the simulator
# declares six channels in this order:
#
# | Label | Type | dtype | Unit |
# | --- | --- | --- | --- |
# | is_handshake | is_handshake | bool | |
# | TMSIntensity | intensity_used | float | MSOPCT |
# | intensity_max_0 | intensity_max | float | MSOPCT |
# | PKPK_APB | response | float | mV |
# | PKPK_ECR | response | float | mV |
# | PKPK_FCR | response | float | mV |
#
# The `dtype` and `unit` fields are optional for the channels shown here.
#
# (two-feature-channel-layout)=
# ### Two-feature channel layout
#
# For a two-feature experiment with one muscle, the layout below shows
# both feature channels. The cap channels appear in feature order.
#
# | Label | Type | dtype | Unit |
# | --- | --- | --- | --- |
# | is_handshake | is_handshake | bool | |
# | TMSIntensity | intensity_used | float | MSOPCT |
# | intensity_max_0 | intensity_max | float | MSOPCT |
# | intensity_max_1 | intensity_max | float | MSOPCT |
# | PKPK_APB | response | float | mV |
# | feature_used | feature_used | int | |
# | feature_scheduled | feature_scheduled | int | |
#
# Keep the declared packet layout throughout the session. A handshake uses
# the same layout, with placeholders for the completed trial's intensity,
# response, and feature index. If you declare `feature_scheduled`, you can
# also use it in the handshake to select the feature level for the first
# proposal.

# %% [markdown]
# ## Read the proposal
#
# The agent always sends four float64 values in this order:
#
# | Position | Value | Meaning |
# | --- | --- | --- |
# | 0 | Proposed&nbsp;intensity | Intensity for the next trial. |
# | 1 | Proposed feature | Zero-based feature level for the next trial. If the stimulator supplied `feature_scheduled`, this is that feature level. |
# | 2 | Model index | Zero-based index into the requested model list. |
# | 3 | Stop flag | `1.0` means the agent reports completion because the requested sample budget has been reached. `0.0` means the experiment can continue. If the stimulator ignores the stop flag and keeps sending trials, the agent continues processing trials and proposing stimuli. |
#
# The feature and model indices encode integers, and the stop flag encodes
# a boolean. All four values are transmitted as float64.

# %% [markdown]
# ## Exchange a trial
#
# 1. Create the stimulator outlet with the experiment request and channel
#    metadata. Connect to the agent's proposal outlet.
# 2. Send a handshake and wait for the first proposal. With the single-feature,
#    three-muscle layout above, an example handshake is
#    `[1.0, 0.0, 100.0, 0.0, 0.0, 0.0]`. The simulator resends the
#    handshake if it times out waiting for a reply.
# 3. Read the proposal. For example, a later proposal of
#    `[42.0, 0.0, 0.0, 0.0]` specifies 42% MSO for feature level 0,
#    using model 0.
# 4. Send the intensity used, the current caps, and the measured responses
#    in the declared channel order. For the single-feature, three-muscle
#    layout, `[0.0, 42.0, 100.0, 0.35, 0.21, 0.18]` reports responses
#    of 0.35, 0.21, and 0.18 mV for PKPK_APB, PKPK_ECR, and PKPK_FCR, respectively.
#    For the two-feature, one-muscle layout, the trial packet
#    `[0.0, 42.0, 100.0, 90.0, 0.35, 0.0, 1.0]` reports a trial at
#    feature level 0 and requests the next intensity for feature level 1.
#    In this case, the agent would return feature index 1 in its next proposal.
# 5. Wait for the next proposal and repeat. The built-in simulator exits
#    when the agent sends the stop flag. A hardware client can apply its
#    own stopping rule.
#
# Review the implementation of [`onmep.run_simulator`](https://github.com/hbmep/onmep/blob/main/src/onmep/lsl/apps/simulator.py)
# as a reference for connecting a hardware stimulator to the agent,
# exchanging packets, and implementing your own stopping rule.
# For a multi-computer setup, see {ref}`connecting-over-lsl`.

# %% [markdown]
# ## Additional optional trial channels
#
# Declare any of these channels in the stimulator's LSL metadata before
# creating the outlet. Once declared, include a value for the channel in
# every packet, including handshakes.
#
# | Channel type | Decoded type | Meaning |
# | --- | --- | --- |
# | trial_valid | bool | `1.0` marks a valid trial. `0.0` asks the agent to resend the previous proposal without updating the model from this trial. Defaults to `True` if omitted. |
# | packet_id | int | Identifier assigned by the stimulator, such as a packet counter. Defaults to `None` if omitted. |
# | packet_hash | int | Optional 48-bit checksum of the packet values. The parser checks it and raises an error if it does not match. |
# | extra | float, int, or bool | Additional values supplied by the stimulator. Declare each with `type="extra"`, a unique `label`, and a `dtype` of `float`, `int`, or `bool`. The parser stores the values by label in `Packet.extra`. |
#
# Declare at most one channel each for `trial_valid`, `packet_id`, and
# `packet_hash`. You can declare multiple `extra` channels.
#
# To populate `packet_hash`, pass all other packet values to `payload_hash`
# in their declared order, including any `packet_id` and `extra` values.
# Insert the returned integer in the `packet_hash` channel. The 48-bit
# value can be represented exactly in the float64 packet.
# See our [`payload_hash`](https://github.com/hbmep/onmep/blob/main/src/onmep/lsl/parser.py#L7)
# for the exact byte encoding and how NaN and signed zero are handled.
