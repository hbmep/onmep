# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---
#
# %% [markdown]
# (experiment-configuration)=
# # Experiment configuration
#
# This template shows how to configure the scheduler, adaptive agents,
# inference, and simulator. Copy it into `experiment.toml` and adjust it
# for your experiment. For a minimal working example, see
# {ref}`getting_started`.
#
# ## TOML template
#
# ```toml
# [onmep]
# recording_id = "experiment01"
# reset_connection = true
#
# [onmep.scheduler]
# models = "eig"
# samples = "40"
# policy = "block"
# use_combined_data = false
#
# [onmep.base_agent]
# K = 1
# N0 = 8
# N1 = 3
# grid_n = 101
# grid_min = 0.0
# grid_max = 100.0
# safe_max = 100.0
#
# [onmep.uniform]
# use_acquisition = false
#
# [onmep.eig]
# batch_size = 51
#
# [onmep.focused_eig]
# batch_size = 51
# focus_parameters = "a,b,h"
# kernel = "gaussian_cov"
#
# [onmep.evr]
# batch_size = 51
# target_parameter = "a"
#
# [onmep.pest]
# method = "mle1"
# mep_threshold = 0.05
#
# [onmep.hbmep.model]
# model = "rectified_logistic"
# use_mixture = true
#
# [onmep.hbmep.mcmc_kw]
# num_chains = 4
# num_warmup = 400
# num_samples = 400
# thinning = 1
#
# [onmep.hbmep.nuts_kw]
# target_accept_prob = 0.8
# max_tree_depth = "10,10"
# dense_mass = false
#
# [onmep.simulator]
# model_dir = "./learn_posterior"
# seed = 310
# num_response = 1
# ```
#
# ## Recording and scheduler
#
# `recording_id` names the folder where the agent saves the recording
# within its output directory. `reset_connection = true` requests a
# fresh session. Use `reset_connection = false` to continue the session
# currently held in memory by the agent.
#
# Under `[onmep.scheduler]`, `models` selects the agent design and
# `samples` sets its observation budget. Here, `models = "eig"` selects
# expected information gain (EIG), and `samples = "40"` requests 40
# observations after the initial `N0` zero-intensity trials. The 40
# include the `N1` uniform warm-up trials.
#
# To request multiple designs, list the design names and their observation
# budgets in the same order. For example, `models = "uniform,eig,pest"`
# and `samples = "40,60,20"` assign 40 observations to uniform sampling,
# 60 to EIG, and 20 to ML-PEST.
#
# In this case, we can set `use_combined_data = true` so each agent uses
# all observations collected so far in the session to make proposals.
# With `use_combined_data = false`, each agent uses its own observation
# buffer, including the shared zero-intensity and warm-up trials.
#
# With `policy = "block"`, the scheduler visits eligible agents once per
# block in randomized order.
# With `policy = "weighted"`, the scheduler selects the next agent at
# random, with probability proportional to its remaining observation
# budget.
#
# ## Shared design settings
#
# `K` sets the number of feature levels, indexed from `0` to `K - 1`.
# A feature level can represent a stimulation configuration, such as an
# electrode combination. With `K = 1`, the agent always proposes feature
# index `0`.
#
# For an experiment with two feature levels, set `K = 2`. Send one
# `intensity_max` value per level, in feature order, and use `feature_used`
# to report which level was used for the completed trial. The optional
# `feature_scheduled` field selects the feature level for the next proposal.
# If omitted or set to `NaN`, the agent chooses the level. See the
# {ref}`two-feature channel layout <two-feature-channel-layout>` for the
# corresponding packet fields.
#
# `N0` sets the number of initial zero-intensity trials per feature level,
# and `N1` sets the number of uniform warm-up trials per feature level.
# `grid_min`, `grid_max`, and `grid_n` define the candidate intensity grid.
# `safe_max` sets the initial proposal intensity cap. With `K = 2`, for
# example, `safe_max = "90,100"` sets the initial caps for feature levels
# `0` and `1` to 90 and 100, respectively. The stimulator can update the
# caps for subsequent proposals through `intensity_max` in its trial packets.
#
# ## Design-specific settings
#
# Each design reads its own table when selected in `models`. The
# `focused_eig` and `evr` tables show settings for designs you can select
# in a different run. When changing `models`, provide a matching entry
# in `samples` for each design.
#
# | Table | Settings |
# | --- | --- |
# | onmep.uniform | `use_acquisition = false` continues uniform grid proposals beyond warm-up. |
# | onmep.eig | `batch_size` sets how many candidate intensities are evaluated per batch. |
# | onmep.focused_eig | `focus_parameters` selects the parameters of interest, and `kernel` selects the kernel. |
# | onmep.evr | `target_parameter` selects the parameter for which expected variance reduction is computed. |
# | onmep.pest | `method` selects the PEST method, and `mep_threshold` sets the amplitude cutoff for a positive response (0.05 mV in this example). |
#
# ## Model and inference
#
# `[onmep.hbmep.model]` selects the generative hbMEP model and controls
# whether the outlier mixture is enabled.
# `[onmep.hbmep.mcmc_kw]` sets the number of chains, warm-up iterations,
# posterior samples, and thinning. These settings
# control inference.
# `[onmep.hbmep.nuts_kw]` configures the NUTS sampler, including the
# target acceptance probability, maximum tree depth, and mass matrix
# structure.
#
# ## Simulator
#
# `[onmep.simulator]` supplies settings used locally by the simulator.
# `model_dir` points to the population posterior and is resolved relative
# to the TOML file. With this template, place `learn_posterior/` next to
# `experiment.toml`. The `seed` in this table controls the simulator's
# random draws, and `num_response` sets the number of response channels.
#
# Omit `[onmep.simulator]` when preparing a configuration for a hardware
# client. See {ref}`lsl-protocol` for how to send the contents of `[onmep]`
# as JSON under `desc/onmep/experiment_json` and declare the trial channels.
