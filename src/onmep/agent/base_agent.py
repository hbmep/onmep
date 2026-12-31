import uuid
import logging
from functools import partial
from dataclasses import replace

import hbmep as mep
import numpy as np
import pandas as pd
from jax import random, Array, numpy as jnp
from scipy.stats import qmc
from numpyro.infer import NUTS, MCMC
from numpyro.infer.util import unconstrain_fn

from onmep import Observation, ObsArrays
from onmep.agent.generative import GenerativeMixin
from onmep.agent.likelihood import LikelihoodMixin
from onmep.agent.dtypes import Action, Proposal, MCMCState, Posterior
from onmep.agent.multiprocessing import _get_executor, _mcmc_one

logger = logging.getLogger(__name__)


class BaseAgent(GenerativeMixin, LikelihoodMixin, mep.BaseModel):
    """
    Base class for onMEP agents.

    This class provides core functionality for proposing stimulus intensities,
    storing observations, and updating the posterior as new data arrive.

    Parameters
    ----------
    key : jax.Array or None, optional
        JAX key used to initialize the random number generators for update
        and proposal.
    config : dict or None, optional
        Configuration for the underlying hbMEP generative model.
    toml_path : str or None, optional
        Path to a TOML configuration for the underlying hbMEP generative model.
    use_mixture : bool, default=False
        Enable the outlier mixture in the generative model.
    K : int, default=1
        Number of levels of the feature, indexed from 0 to ``K - 1``.
    N0 : int, default=8
        Number of initial zero-intensity trials per feature level.
    N1 : int, default=3
        Number of uniform warm-up trials per feature level.
    grid_n : int, default=101
        Number of points in the intensity grid.
    grid_min, grid_max : float
        Lower and upper endpoints of the intensity grid. Default to 0 and 100,
        respectively.
    safe_max : float or list of float, default=100
        Proposal intensity cap, shared across features or specified per
        feature level. Uniform proposals use the lowest cap.
    update_every : int, default=1
        Update the posterior every this many trials. Set to 0 to disable
        posterior updates.
    use_acquisition : bool, default=True
        Use the agent's acquisition rule after warm-up. If False, continue
        using uniform grid proposals.
    initial_capacity : int, default=32
        Initial capacity of the observation buffer.
    infer : str, default="mcmc"
        Posterior inference method. Currently supports MCMC with NUTS.

    Notes
    -----
    - Subclasses using ``use_acquisition=True`` must implement the
      ``_compute_acquisition`` method to score candidate stimuli.
    - Set ``use_acquisition=False`` to continue using uniform grid proposals
      after warm-up.

    """
    def __init__(
        self,
        *,
        key: Array | None = None,
        config: dict | None = None,
        toml_path: str | None = None,
        use_mixture: bool = False,

        K: int = 1,     # number of levels of features[0] (indexed 0 through K - 1).
        N0: int = 8,    # number of proposals at zero intensity for baseline
        N1: int = 3,    # number of uniform proposals for warmup
        grid_n: int = 101,      # number of points in the intensity grid
        grid_min: float = 0.,   # lower endpoint of the intensity grid
        grid_max: float = 100., # upper endpoint of the intensity grid
        safe_max: float | list[float] = 100.,   # maximum proposed intensity, shared or per feature level

        update_every: int = 1,          # update the posterior every N trials. Use 0 to disable updates (e.g. for uniform)
        use_acquisition: bool = True,   # if False, use uniform grid proposals after warmup, up to safe_max
        initial_capacity: int = 32,     # initial capacity of ObsArrays
        infer: str = "mcmc",            # posterior update method. Currently only MCMC with NUTS is supported
                                        # TODO: add other inference methods
    ):
        mep.BaseModel.__init__(self, key=key, config=config, toml_path=toml_path)

        if self.num_features > 1:
            raise NotImplementedError(f"Not implemented for > 1 features.")

        # RNG: key: mep.BaseModel (for update)
        # _key: BaseAgent (for proposal)
        self.key, self._key = random.split(self.key)

        self.use_mixture = use_mixture

        implemented = ("mcmc",)
        if infer not in implemented:
            raise NotImplementedError(f"infer must be in {implemented}, got {infer}")

        self.infer = infer
        self._executor_id = uuid.uuid4().hex

        self.data = ObsArrays(
            D=self.num_features,
            R=self.num_response,
            initial_capacity=initial_capacity
        )

        self.K = K
        self.N0 = N0
        self.N1 = N1

        self.grid_n = grid_n
        self.grid_x = jnp.linspace(grid_min, grid_max, grid_n, dtype=self.data.dtype_x)
        self.grid_f = jnp.arange(self.K, dtype=self.data.dtype_f)
        self.grid_r = jnp.arange(self.num_response, dtype=jnp.int32)
        self.safe_max = self._normalize_safe_max(safe_max)

        self.update_every = update_every
        self.use_acquisition = use_acquisition

        self._perm_x: np.ndarray | None = None
        self._perm_x_i: int = 0
        self._last_proposal: Proposal | None = None

        self._mcmc: MCMCState = {
            "state": None,
            "kernel": None,
            "model": None,
        }
        self.posterior: Posterior | None = None
        self._posterior_u: Posterior | None = None
        return

    def _normalize_safe_max(self, value) -> Array:
        caps = np.atleast_1d(np.asarray(value, dtype=float))
        if caps.ndim != 1 or caps.size not in (1, self.K):
            raise ValueError("safe_max must contain one value or K values")
        return jnp.asarray(caps)

    @property
    def _num_zero(self) -> int:
        return self.N0 * self.K

    @property
    def _num_warm(self) -> int:
        return self.N1 * self.K

    @property
    def _num_start(self) -> int:
        return self._num_zero + self._num_warm

    @property
    def _in_zero_phase(self) -> bool:
        return self.data.n < self._num_zero

    @property
    def _in_warm_phase(self) -> bool:
        return self._num_zero <= self.data.n < self._num_start

    @property
    def _in_postwarm_phase(self) -> bool:
        return self.data.n >= self._num_start

    def _zero_propose(self) -> Action:
        return Action(x=0., f=[self.data.n % self.K])

    @staticmethod
    def _init_perm_x(*, key, N0, grid_x, grid_max):
        """
        Initialize a scrambled Halton ordering of grid_x indices for uniform
        proposals, so that prefix subsequences are roughly equispaced.

        If grid_x starts at 0 and N0 > 0, index 0 is excluded so that
        the random policy never proposes zero intensity.
        """
        seed = int(random.randint(key, (), 0, 2 ** 31 - 1))
        sampler = qmc.Halton(d=1, scramble=True, seed=seed)
        x = sampler.random(n=grid_x.shape[0])[:, 0]
        perm = np.argsort(x)

        grid_x = np.asarray(grid_x)
        valid = grid_x <= grid_max

        if grid_x.min() == 0. and N0 > 0:
            valid = valid & (grid_x != 0.)

        perm = perm[valid[perm]]
        return perm

    def _uniform_propose(self) -> Action:
        if (self._perm_x is None) or (self._perm_x_i >= self._perm_x.shape[0]):
            self._key, sub = random.split(self._key)
            perm = self._init_perm_x(
                key=sub,
                N0=self.N0,
                grid_x=self.grid_x,
                grid_max=min(self.safe_max),
            )
            if perm.size == 0:
                raise ValueError("No uniform grid points satisfy safe_max")
            self._perm_x = perm
            self._perm_x_i = 0

        idx = self._perm_x[self._perm_x_i]
        x = float(self.grid_x[idx])
        k = self.data.n % self.K

        if k == self.K - 1:
            self._perm_x_i += 1

        return Action(x=x, f=[k])

    def _compute_acquisition(
        self,
        *,
        feature0: int | None = None,
        response: int | None = None,
    ) -> jnp.ndarray:
        """
        Compute acquisition values over the (K, N) grid.

        Returns
        -------
        vals : shape (K, N)
            Values for each feature k and grid point x, where
            K = self.K and N = self.grid_x.shape[0].

            vals[k, i] corresponds to the value at feature k and grid_x[i].
            The proposal is chosen by taking the argmax over vals,
            i.e., higher values are more favorable.
        """
        raise NotImplementedError

    def _propose(
        self,
        *,
        feature0: int | None = None,
        response: int | None = None
    ) -> Action:
        vals = self._compute_acquisition(feature0=feature0, response=response)  # (K, G)

        caps = self.safe_max
        mask_x = self.grid_x[None, :] <= caps[:, None]
        masked = jnp.where(mask_x, vals, -jnp.inf)
        if not jnp.any(masked > -jnp.inf):
            raise ValueError("No eligible acquisition candidate under safe_max")

        flat = jnp.argmax(masked)
        G = self.grid_x.shape[0]

        ix_best = int(flat % G)
        x_best = float(self.grid_x[ix_best])
        k_best = int(flat // G)

        return Action(x=x_best, f=[k_best], vals=vals)

    def propose(
        self,
        *,
        feature0: int | None = None,
        response: int | None = None
    ) -> Action:
        use_last = (
            self._last_proposal is not None
            and self._last_proposal.is_pending
        )

        if use_last:
            return self._last_proposal.action

        if self._in_zero_phase:
            phase = "zero"
            shared = True
            action = self._zero_propose()

        elif self._in_warm_phase:
            phase = "warm"
            shared = False
            action = self._uniform_propose()

        elif self.use_acquisition:
            phase = "postwarm"
            shared = False
            action = self._propose(feature0=feature0, response=response)

        else:
            phase = "postwarm"
            shared = False
            action = self._uniform_propose()

        self._last_proposal = Proposal(
            action=action, phase=phase, shared=shared, is_pending=True
        )
        return action

    @staticmethod
    def _require_data(data: ObsArrays, msg: str):
        if not data.n:
            raise ValueError(msg)
        return

    @staticmethod
    def _model_kwargs(data: ObsArrays, use_capacity=False):
        if use_capacity:
            return dict(
                intensity=data._X,
                features=data._F,
                response=data._Y,
                num_used=data.n,
            )
        return dict(
            intensity=data.X,
            features=data.F,
            response=data.Y,
        )

    def _get_model_fixed(self, **kw):
        if self._mcmc["model"] is None:
            self._mcmc["model"] = partial(self._model, **kw)
        return self._mcmc["model"]

    def _update_mcmc(
        self,
        key,
        *,
        data: ObsArrays,
        extra_fields=(),
        init_params=None,
        **kw
    ) -> Posterior:
        self._require_data(data, "No observations in buffer, collect data before run_mcmc().")
        model_kw = self._model_kwargs(data)

        if self._mcmc["kernel"] is None:
            model_fixed = self._get_model_fixed(**kw)
            self._mcmc["kernel"] = NUTS(model_fixed, **self.nuts_kw.model_dump())

        mcmc = MCMC(self._mcmc["kernel"], **self.mcmc_kw.model_dump())
        mcmc.run(key, **model_kw, extra_fields=extra_fields, init_params=init_params)
        self._mcmc["state"] = mcmc

        samples = mcmc.get_samples()
        named_params = list(self._args)

        if extra_fields:
            samples.update(mcmc.get_extra_fields())
            named_params += list(extra_fields)

        return Posterior.from_dict(
            posterior=samples,
            named_params=named_params,
        )

    def trace(
        self,
        df: pd.DataFrame | None = None,
        key: Array | None = None,
        **kw
    ):
        row = [0.0] + [0] * self.num_features + [1.0] * self.num_response
        df = pd.DataFrame([row], columns=self.regressors + self.response)

        num_features = [1]
        num_response = self.num_response
        use_mixture = self.use_mixture

        trace = super().trace(
            df=df,
            key=key,
            num_features=num_features,
            num_response=num_response,
            use_mixture=use_mixture
        )
        return trace

    def append_obs(self, obs: Observation):
        shared = self._last_proposal.shared

        if not shared:
            self.data.append_obs(obs)
            return

        for k in range(self.K):
            obs_k = replace(obs, features=obs.features.at[0].set(k))
            self.data.append_obs(obs_k)

        return

    def _empty_like_posterior(self, posterior: Posterior) -> Posterior:
        return Posterior(
            array=jnp.full(
                (posterior.P, posterior.S, self.K, self.num_response),
                jnp.nan,
                dtype=posterior.array.dtype,
            ),
            named_params=posterior.named_params,
        )

    def _update_posterior(
        self,
        *,
        data: ObsArrays | None = None,
        feature0: int | None = None,
        response: int | None = None,
        extra_fields=(),
    ):
        if data is None:
            data = self.data

        copy_baseline = False
        if self.posterior is None:
            self._require_data(data, "No observations to initialize the posterior.")
            copy_baseline = (
                data is self.data
                and self.K > 1
                and self.N0 > 0
                and self.N1 == 0
                and data.n == self._num_zero
            )
            feature0 = 0 if copy_baseline else None
            response = None

        num_features = [self.K]
        num_response = self.num_response
        use_mixture = self.use_mixture

        if feature0 is not None:
            data = data.at_feature0(feature0, remap=True)
            num_features = [1]

        if response is not None:
            data = data.at_response(response)
            num_response = 1

        update_kw = dict(
            data=data,
            num_features=num_features,
            num_response=num_response,
            use_mixture=use_mixture,
        )

        self.key, sub = random.split(self.key)

        match self.infer:
            case "mcmc":
                if (
                    update_kw["num_features"][0] == 1
                    and update_kw["num_response"] == 1
                ):
                    posterior_new = self._update_mcmc(
                        sub,
                        **update_kw,
                        extra_fields=extra_fields,
                    )
                else:
                    data = update_kw.pop("data")
                    num_features = update_kw.pop("num_features")
                    num_response = update_kw.pop("num_response")
                    fs = np.unique(np.asarray(data.F[:, 0])).tolist()
                    if not fs:
                        raise ValueError("No observed features to fit")
                    rs = list(range(num_response))

                    tasks = [(fi, ri) for fi in fs for ri in rs]
                    keys = random.split(sub, len(tasks))
                    jobs = [
                        (
                            self,
                            data,
                            np.asarray(random.key_data(key)),
                            fi,
                            ri,
                            update_kw,
                            extra_fields,
                        )
                        for (fi, ri), key in zip(tasks, keys)
                    ]

                    executor = _get_executor(self._executor_id, len(tasks))
                    results = list(executor.map(_mcmc_one, jobs))

                    first = results[0][2]
                    posterior_new = Posterior(
                        array=jnp.full(
                            (
                                first.P,
                                first.S,
                                num_features[0],
                                num_response,
                            ),
                            jnp.nan,
                            dtype=first.array.dtype,
                        ),
                        named_params=first.named_params,
                    )
                    for fi, ri, posterior_i in results:
                        posterior_new.array = posterior_new.array.at[
                            :, :, fi:fi + 1, ri:ri + 1
                        ].set(posterior_i.array)

                        posterior_new.logw = posterior_new.logw.at[
                            :, fi:fi + 1, ri:ri + 1
                        ].set(posterior_i.logw)

            case _:
                raise NotImplementedError

        if feature0 is None and response is None:
            self.posterior = posterior_new
            return

        if self.posterior is None:
            self.posterior = self._empty_like_posterior(posterior_new)

        fs = slice(feature0, feature0 + 1) if feature0 is not None else slice(None)
        rs = slice(response, response + 1) if response is not None else slice(None)

        self.posterior.array = self.posterior.array.at[:, :, fs, rs].set(
            posterior_new.array
        )
        self.posterior.logw = self.posterior.logw.at[:, fs, rs].set(
            posterior_new.logw
        )

        if copy_baseline:
            self.posterior.array = jnp.broadcast_to(
                posterior_new.array, self.posterior.array.shape
            )
            self.posterior.logw = jnp.broadcast_to(
                posterior_new.logw, self.posterior.logw.shape
            )

        return

    def should_stop(self):
        return False

    def _should_update(
        self,
        *,
        feature0: int | None = None,
        response: int | None = None,
    ) -> bool:
        if not self._in_postwarm_phase:
            return False
        n_after_zero = self.data.n - self._num_zero
        should_update = (
            self.update_every > 0
            and n_after_zero % self.update_every == 0
        )
        return should_update

    def update(
        self,
        obs: Observation,
        *,
        feature0: int | None = None,
        response: int | None = None,
    ):
        self.append_obs(obs)
        if self._last_proposal is not None:
            self._last_proposal.is_pending = False

        should_update = self._should_update(feature0=feature0, response=response)
        if should_update:
            self._update_posterior(feature0=feature0, response=response)
            self._posterior_u = None

        return self.should_stop()

    @property
    def posterior_dict(self) -> dict[str, jnp.ndarray]:
        return dict(zip(self._args, self.posterior.array[:len(self._args)]))

    @property
    def posterior_u(self) -> Posterior:
        if self.posterior is None:
            return None

        if self._posterior_u is None:
            model_kw = self._model_kwargs(self.data)
            model_fixed = partial(
                self._model,
                num_features=[self.K],
                num_response=self.num_response,
                use_mixture=self.use_mixture,
            )
            z = unconstrain_fn(
                model_fixed,
                model_args=(),
                model_kwargs=model_kw,
                params=self.posterior_dict,
            )
            self._posterior_u = Posterior.from_dict(
                posterior=z,
                named_params=self._args,
                logw=self.posterior.logw
            )

        return self._posterior_u

    def _on_response_changed(self, old, new):
        if getattr(self, "data", None) is not None:
            self.data.resize_R(len(new))
        self.grid_r = jnp.arange(len(new), dtype=jnp.int32)
        return

    def __getstate__(self):
        d = self.__dict__.copy()
        d.pop("_mcmc", None)
        return d

    def _reset_mcmc(self):
        self._mcmc = {
            "state": None,
            "kernel": None,
            "model": None,
        }
        return

    def __setstate__(self, d):
        self.__dict__.update(d)
        self._reset_mcmc()
        return

    def state_dict(self, include_posterior: bool = True) -> dict:
        key_data = random.key_data(self._key)

        perm_x = None
        if self._perm_x is not None:
            perm_x = np.asarray(self._perm_x, dtype=int).tolist()

        last_proposal = None
        if self._last_proposal is not None:
            last_proposal = self._last_proposal.state_dict()

        out = {
            "base_model": super().state_dict(),
            "_key_data": key_data.tolist(),
            "_key_dtype": str(key_data.dtype.name),

            "use_mixture": self.use_mixture,

            "infer": self.infer,

            "data": self.data.state_dict(),
            "K": self.K,
            "N0": self.N0,
            "N1": self.N1,

            "grid_n": self.grid_n,
            "grid_min": np.asarray(self.grid_x).min(),
            "grid_max": np.asarray(self.grid_x).max(),
            "safe_max": np.asarray(self.safe_max),

            "update_every": self.update_every,
            "use_acquisition": self.use_acquisition,

            "_perm_x": perm_x,
            "_perm_x_i": self._perm_x_i,
            "_last_proposal": last_proposal,
        }

        if include_posterior:
            out["posterior_state"] = (
                None
                if self.posterior is None
                else self.posterior.state_dict()
            )

        return out

    def load_state_dict(self, state: dict):
        super().load_state_dict(state.get("base_model", {}))

        key_data = state.get("_key_data", [0, 0])
        key_dtype = jnp.dtype(state.get("_key_dtype", jnp.uint32))
        self._key = random.wrap_key_data(jnp.array(key_data, dtype=key_dtype))

        self.use_mixture = state.get("use_mixture", self.use_mixture)

        self.infer = state.get("infer", self.infer)

        self.data = ObsArrays.from_state(state["data"])
        self.K = state.get("K", self.K)
        self.N0 = state.get("N0", self.N0)
        self.N1 = state.get("N1", self.N1)

        grid_min = state.get("grid_min", 0.)
        grid_max = state.get("grid_max", 100.)
        self.grid_n = state.get("grid_n", self.grid_n)
        self.grid_x = jnp.linspace(grid_min, grid_max, self.grid_n, dtype=self.data.dtype_x)
        self.grid_f = jnp.arange(self.K, dtype=self.data.dtype_f)
        self.grid_r = jnp.arange(self.num_response, dtype=jnp.int32)
        self.safe_max = self._normalize_safe_max(
            state.get("safe_max", self.safe_max)
        )

        self.update_every = state.get("update_every", self.update_every)
        self.use_acquisition = state.get("use_acquisition", self.use_acquisition)

        perm_x = state.get("_perm_x", self._perm_x)
        perm_x_i = state.get("_perm_x_i", 0)
        if perm_x is None:
            self._perm_x = None
            self._perm_x_i = 0
        else:
            arr = np.asarray(perm_x, dtype=int)
            self._perm_x = arr
            self._perm_x_i = min(perm_x_i, arr.shape[0])

        last_proposal = state.get("_last_proposal", self._last_proposal)
        if last_proposal is not None:
            last_proposal = Proposal.from_state(last_proposal)
        self._last_proposal = last_proposal

        posterior_state = state.get("posterior_state", self.posterior)
        if posterior_state is None:
            posterior = state.get("posterior", self.posterior)
            if posterior is not None:   # TODO: legacy code, remove later
                logw = state.get("logw", None)
                if logw is not None:
                    if logw.ndim != 1:
                        raise ValueError
                    if self.num_response != 1:
                        raise ValueError
                    if self.K != 1 and logw.sum() != 0:
                        raise ValueError
                    logw = logw[:, None, None]
                    logw = np.broadcast_to(logw, (logw.shape[0], self.K, self.num_response))
                posterior = Posterior.from_dict(
                    posterior=posterior,
                    named_params=self._args,
                    logw=logw
                )
        else:
            posterior = Posterior.from_state(posterior_state)
        self.posterior = posterior

        self._posterior_u = None
        self._reset_mcmc()
        return self

    def _plot_curves(
        self,
        output_path: str,
        num_points=100
    ):
        if self.posterior is None:
            raise ValueError("No posterior available. Run update first.")

        df = self.data.to_df(**self.variables)
        posterior = self.posterior_dict
        prediction_df = self.make_prediction_dataset(df, num_points=num_points)
        ppd = self.predict(
            df=prediction_df,
            posterior=posterior,
            num_response=self.num_response,
            num_features=[self.K],
            use_mixture=self.use_mixture,
        )
        self.plot_curves(
            df=df,
            output_path=output_path,
            prediction_df=prediction_df,
            predictive=ppd,
            posterior=posterior,
            posterior_vars=None,
            posterior_x_vars=[mep.site.a],
        )
        return
