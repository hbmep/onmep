import os
import warnings
from dataclasses import dataclass

import hbmep as mep
import numpy as np
from jax import random, Array, numpy as jnp

from onmep import Observation, ObsArrays
from onmep.agent.base_agent import BaseAgent, Action
from onmep.agent import EIG, EVR, PEST, TTD
from onmep.protocols.independent_features import make_independent_features


@dataclass
class Proposal:
    action: Action
    phase: str
    shared: bool = False
    is_pending: bool = True
    propose_model_idx: int = 0
    update_model_idx: int | None = None

    def state_dict(self):
        d = {
            "action": self.action.state_dict(),
            "phase": self.phase,
            "shared": self.shared,
            "is_pending": self.is_pending,
            "propose_model_idx": self.propose_model_idx,
            "update_model_idx": self.update_model_idx,
        }
        return d

    @classmethod
    def from_state(cls, state):
        return cls(
            action=Action.from_state(state["action"]),
            phase=state["phase"],
            shared=state.get("shared", False),
            is_pending=state.get("is_pending", True),
            propose_model_idx=state.get("propose_model_idx", 0),
            update_model_idx=state.get("update_model_idx", None),
        )


class Scheduler():
    def __init__(
        self,
        *,
        key: Array | None = None,
        models: list[BaseAgent] | None = None,
        model_samples: list[int] | None = None,
        model_names: list[str] | None = None,
        policy: str = "block",      # "block" "weighted", "exhaust"
        share_zero: bool = True,
        share_warm: bool = True,
        use_combined_data: bool = False,
    ):
        self.name: str = "scheduler"
        self.build_dir: str = ""
        self.key = random.key(0) if key is None else key

        self.models = [] if models is None else models
        self.model_samples = [] if model_samples is None else model_samples
        self.model_names = [] if model_names is None else model_names

        self.ref: BaseAgent | None = None
        self.data: ObsArrays | None = None

        self.policy = policy
        self._block_order = None
        self._block_i = 0

        self.share_zero = share_zero
        self.share_warm = share_warm
        self.use_combined_data = use_combined_data

        self._last_proposal: Proposal | None = None
        self._validate()
        return

    def _validate(self):
        if not self.models:
            return

        if self.ref is None:
            self.ref = self.models[0]

        if self.data is None:
            self.data = ObsArrays(
                D=self.num_features,
                R=self.num_response,
                initial_capacity=32,
            )

        if self.num_models > 1 and self.K > 1:
            raise NotImplementedError(
                f"{self.name} currently only supports K=1 with multiple models"
            )

        if self.num_response > 1 and self.K > 1:
            raise NotImplementedError(
                f"{self.name} currently only supports K=1 with multiple response"
            )

        if self.num_models != len(self.model_samples):
            raise ValueError(f"{self.name} received incompatible model samples")

        for model_idx, model in enumerate(self.models):
            if (
                model.K != self.K
                or model.N0 != self.N0
                or model.N1 != self.N1
            ):
                raise ValueError(f"Model {model_idx} has incompatible K/N0/N1")

        if self.policy == "block" and len(set(self.model_samples)) != 1:
            warnings.warn(
                f"policy={self.policy} with unequal "
                f"model_samples={self.model_samples} will result in "
                f"imbalanced scheduling."
            )
        
        sample_sites = None
        for model in self.models:
            model.sites.update(model.trace())
            current_sites = model.sites.sample

            if sample_sites is None:
                sample_sites = list(current_sites)
            elif sample_sites != current_sites:
                raise ValueError(
                    f"Model {type(model).__name__} has incompatible sample sites.\n"
                    f"Expected: {sample_sites}\n"
                    f"Received: {current_sites}"
                )

        return

    def _reset_block_order(self):
        self.key, sub = random.split(self.key)
        order = random.permutation(sub, self.num_models)
        self._block_order = order.tolist()
        self._block_i = 0
        return

    @property
    def num_models(self):
        return len(self.models)

    @property
    def targets(self):
        targets = np.array([
            max(0, num_samples - (model.data.n - self.ref._num_zero))
            for model, num_samples in zip(self.models, self.model_samples)
        ])
        return targets

    def _choose_block(self):
        if self._block_order is None or self._block_i >= len(self._block_order):
            self._reset_block_order()

        targets = self.targets
        while self._block_i < len(self._block_order):
            model_idx = int(self._block_order[self._block_i])
            self._block_i += 1
            if targets[model_idx] > 0:
                return model_idx

        self._reset_block_order()
        while self._block_i < len(self._block_order):
            model_idx = int(self._block_order[self._block_i])
            self._block_i += 1
            if targets[model_idx] > 0:
                return model_idx

        warnings.warn("All models are exhausted. Falling back to reference model 0.")
        return 0

    def _choose_weighted(self):
        deficits = self.targets
        eligible = deficits > 0

        if not np.any(eligible):
            warnings.warn("All models are exhausted. Falling back to reference model 0.")
            return 0
 
        eligible_idx = np.flatnonzero(eligible)
        weights = deficits[eligible_idx]
        weights = weights / weights.sum()

        self.key, sub = random.split(self.key)
        model_idx = int(
            random.choice(
                sub,
                jnp.asarray(eligible_idx),
                p=jnp.asarray(weights),
            )
        )
        return model_idx

    def _choose_exhaust(self):
        targets = self.targets
        eligible = np.flatnonzero(targets > 0)

        if len(eligible):
            return int(eligible[0])

        warnings.warn("All models are exhausted. Falling back to reference model 0.")
        return 0
    
    def choose_next_model(self):
        if self.policy == "block":
            return self._choose_block()

        elif self.policy == "weighted":
            return self._choose_weighted()

        elif self.policy == "exhaust":
            return self._choose_exhaust() 

        else:
            raise ValueError(f"Unknown policy={self.policy!r}")

    def propose(
        self,
        *,
        feature0: int | None = None,
        response: int | None = None,
    ) -> Action:
        use_last = (
            self._last_proposal is not None
            and self._last_proposal.is_pending
        )

        if use_last:
            return self._last_proposal.action

        if self.ref._in_zero_phase:
            phase = "zero"
            shared = self.share_zero

        elif self.ref._in_warm_phase:
            phase = "warm"
            shared = self.share_warm

        else:
            phase = "postwarm"
            shared = False

        if shared:
            actions = [
                m.propose(feature0=feature0, response=response)
                for m in self.models
            ]
            model_idx = 0
            action = actions[0]
        else:
            model_idx = self.choose_next_model()
            action = self.models[model_idx].propose(
                feature0=feature0, response=response
            )

        self._last_proposal = Proposal(
            action=action,
            phase=phase,
            shared=shared,
            is_pending=True,
            propose_model_idx=model_idx,
        )
        return action

    def should_stop(self):
        return bool(sum(self.targets) == 0)
    
    def update(
        self,
        obs: Observation,
        *,
        feature0: int | None = None,
        response: int | None = None,
    ):
        if (
            self._last_proposal is None
            or not self._last_proposal.is_pending
        ):
            raise RuntimeError("Update requires a pending proposal.")

        model_idx = self._last_proposal.propose_model_idx
        obs_id = model_idx
        if self._last_proposal.shared:
            obs_id = -1

        self.data.append(
            intensity=obs.intensity,
            features=obs.features,
            response=obs.response,
            id=obs_id,
        )

        data = self.data if self.use_combined_data else None

        if self._last_proposal.shared:
            for i, model in enumerate(self.models):
                model.append_obs(obs)
                if model._last_proposal is not None:
                    model._last_proposal.is_pending = False
                if not i:
                    should_update = model._should_update(
                        feature0=feature0,
                        response=response,
                    )
                    if should_update:
                        model._update_posterior(
                            data=data,
                            feature0=feature0,
                            response=response,
                        )
                        model._posterior_u = None
                elif self.ref.posterior is not None:
                    model.posterior = type(self.ref.posterior).from_state(
                        self.ref.posterior.state_dict()
                    )
                    model._posterior_u = None

        else:
            model = self.models[model_idx]
            model.append_obs(obs)
            if model._last_proposal is not None:
                model._last_proposal.is_pending = False
            should_update = model._should_update(
                feature0=feature0,
                response=response,
            )
            if should_update:
                model._update_posterior(
                    data=data,
                    feature0=feature0,
                    response=response,
                )
                model._posterior_u = None

        self._last_proposal.is_pending = False
        self._last_proposal.update_model_idx = model_idx
        return self.should_stop()

    @property
    def current_model_idx(self):
        if self._last_proposal is None:
            return 0

        if self._last_proposal.update_model_idx is not None:
            return self._last_proposal.update_model_idx

        return self._last_proposal.propose_model_idx

    @property
    def posterior(self):
        return self.models[self.current_model_idx].posterior

    def _plot_curves(
        self,
        output_path: str | None = None,
        *args,
        **kw,
    ):
        if output_path:
            ...
        elif self.build_dir:
            output_path = os.path.join(self.build_dir, "curves.pdf")
        else:
            return
        return self.models[self.current_model_idx]._plot_curves(
            output_path=output_path, *args, **kw,
        )

    def state_dict(self, *args, **kw) -> dict:
        key_data = random.key_data(self.key)

        model_states = []
        model_classes = []
        for model in self.models:
            model_state = model.state_dict(*args, **kw)
            model_states.append(model_state)
            model_class = type(model).__name__
            model_classes.append(model_class)
        
        last_proposal = None
        if self._last_proposal is not None:
            last_proposal = self._last_proposal.state_dict()
        
        out = {
            "name": self.name,
            "build_dir": self.build_dir,
            "key_data": key_data.tolist(),
            "key_dtype": str(key_data.dtype.name),

            "model_classes": model_classes,
            "model_states": model_states,
            "model_samples": self.model_samples,
            "model_names": self.model_names,

            "data": self.data.state_dict() if self.data is not None else None,

            "policy": self.policy,
            "_block_order": self._block_order,
            "_block_i": self._block_i,

            "share_zero": self.share_zero,
            "share_warm": self.share_warm,
            "use_combined_data": self.use_combined_data,

            "_last_proposal": last_proposal,
        }
        return out

    def load_state_dict(self, state: dict):
        self.name = state.get("name", self.name)
        self.build_dir = state.get("build_dir", self.build_dir)

        key_data = state.get("key_data", [0, 0])
        key_dtype = jnp.dtype(state.get("key_dtype", jnp.uint32))
        self.key = random.wrap_key_data(jnp.array(key_data, dtype=key_dtype))

        model_classes = state.get("model_classes", [])
        model_states = state.get("model_states", [])

        cls_map = {
            "BaseAgent": BaseAgent,
            "EIG": EIG,
            "EVR": EVR,
            "PEST": PEST,
            "TTD": TTD,
        }

        models = []
        for model_state, model_class in zip(model_states, model_classes):
            # if model_class not in cls_map:
            #     raise ValueError(f"Unknown model class {model_class!r}")

            prefix = "IndependentFeatures"
            base_name = model_class.removeprefix(prefix)
            agent_cls = cls_map.get(base_name)
            if agent_cls is None:
                raise ValueError(f"Unknown model class {model_class!r}")

            # if model_class.startswith(prefix) or "independent_features" in model_state:
            #     K = len(model_state["independent_features"]["_feature_counts"])
            #     model = make_independent_features(agent_cls)(K=K)
            # else:
            #     model = agent_cls()
            model = agent_cls()

            # model = cls_map[model_class]()
            model.load_state_dict(model_state)
            models.append(model)

        self.models = models
        self.model_samples = state.get("model_samples", self.model_samples)
        self.model_names = state.get("model_names", self.model_names)

        data = state.get("data")
        if data is not None:
            self.data = ObsArrays.from_state(data)

        self.policy = state.get("policy", self.policy)
        self._block_order = state.get("_block_order", self._block_order)
        self._block_i = state.get("_block_i", self._block_i)

        self.share_zero = state.get("share_zero", self.share_zero)
        self.share_warm = state.get("share_warm", self.share_warm)
        self.use_combined_data = state.get("use_combined_data", self.use_combined_data)

        last_proposal = state.get("_last_proposal", None)
        if last_proposal is not None:
            last_proposal = Proposal.from_state(last_proposal)
        self._last_proposal = last_proposal

        self.ref = None
        self._validate()
        return self

    @property
    def intensity(self):
        return self.ref.intensity

    @property
    def features(self):
        return self.ref.features

    @property
    def response(self):
        return self.ref.response

    @property
    def variables(self):
        return self.ref.variables
    
    @property
    def num_features(self):
        return self.ref.num_features

    @property
    def num_response(self):
        return self.ref.num_response

    @property
    def sample_sites(self):
        return self.ref.sites.sample
    
    @property
    def _model(self):
        return self.ref._model
   
    @property
    def mcmc_kw(self):
        return self.ref.mcmc_kw

    @property
    def nuts_kw(self):
        return self.ref.nuts_kw

    @property
    def K(self):
        return self.ref.K

    @property
    def N0(self):
        return self.ref.N0

    @property
    def N1(self):
        return self.ref.N1

    @property
    def grid_max(self):
        return self.ref.grid_max

    @grid_max.setter
    def grid_max(self, value):
        for model in self.models:
            model.grid_max = value

    @property
    def _num_zero(self):
        return self.ref._num_zero

    @property
    def _num_warm(self):
        return self.ref._num_warm

    @property
    def _num_start(self):
        return self.ref._num_start

    @property
    def _in_zero_phase(self):
        return self.ref._in_zero_phase

    @property
    def _in_warm_phase(self):
        return self.ref._in_warm_phase

    def __getattr__(self, name):
        ref = self.__dict__.get("ref", None)
        if ref is None:
            raise AttributeError(
                f"{type(self).__name__!r} has no attribute {name!r}"
            )
        return getattr(ref, name)

    @property
    def grid_max_eff(self):
        return self.ref.grid_max_eff

    @grid_max_eff.setter
    def grid_max_eff(self, value):
        caps = self.ref._normalize_grid_max_eff(value)
        for model in self.models:
            model.grid_max_eff = caps
