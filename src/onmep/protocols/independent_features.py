from dataclasses import replace

import numpy as np
from jax import random

from onmep import Observation
from onmep.agent import Action, Proposal


class IndependentFeaturesMixin:
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        protocol = "IndependentFeaturesMixin"

        if self.num_response > 1:
            raise RuntimeError(f"{protocol} only supports one response.")

        if self.infer != "mcmc":
            raise NotImplementedError(f"{protocol} only supports infer=mcmc.")

        if not self.K > 1:
            raise NotImplementedError(f"{protocol} not needed for K=1.")

        if self.update_every != 1:
            raise NotImplementedError(f"{protocol} requires update_every=1.")

        if not self.share_zero:
            raise NotImplementedError(f"{protocol} requires share_zero=True.")

        if self.share_warm:
            raise NotImplementedError(f"{protocol} requires share_warm=False.")

        self._feature_counts = [0 for _ in range(self.K)]
        self._perm_x_feature = [None for _ in range(self.K)]
        self._perm_x_i_feature = [0 for _ in range(self.K)]
        return

    def _in_warm_phase_feature0(self, feature0: int):
        return (
            (self._feature_counts[feature0] >= self.N0)
            and (self._feature_counts[feature0] < self.N0 + self.N1)
        )

    def _require_feature0(self, feature0: int | None = None):
        if feature0 is None:
            raise ValueError(
                f"feature0 must be provided for IndependentFeaturesMixin"
            )

        if not (0 <= feature0 < self.K):
            raise ValueError(
                f"feature0 must be in [0, {self.K}), got {feature0}."
            )

        return feature0

    def _should_update(self, feature0, response=None) -> bool:
        return (
            not self._in_zero_phase
            and not self._in_warm_phase_feature0(feature0)
        )

    def append_obs(self, obs: Observation):
        shared = self._last_proposal.shared

        if not shared:
            self._feature_counts[obs.features[0]] += 1
            self.data.append_obs(obs)
            return

        for k in range(self.K):
            obs_k = replace(obs, features=obs.features.at[0].set(k))
            self._feature_counts[obs_k.features[0]] += 1
            self.data.append_obs(obs_k)

        return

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

        feature0 = self._require_feature0(feature0)
        should_update = self._should_update(feature0=feature0)
        if should_update:
            self._update_posterior(feature0=feature0)
            self._posterior_u = None

        return self.should_stop()

    def _uniform_propose_feature0(self, feature0: int) -> Action:
        if (
            (self._perm_x_feature[feature0] is None)
            or (self._perm_x_i_feature[feature0] >= self._perm_x_feature[feature0].shape[0])
        ):
            self._key, sub = random.split(self._key)
            perm = self._init_perm_x(
                key=sub,
                N0=self.N0,
                grid_x=self.grid_x,
                grid_max=float(self.grid_max_eff[feature0]),
            )
            self._perm_x_feature[feature0] = perm
            self._perm_x_i_feature[feature0] = 0

        perm = self._perm_x_feature[feature0]
        perm_x_i = self._perm_x_i_feature[feature0]

        idx = perm[perm_x_i]
        x = float(self.grid_x[idx])

        self._perm_x_i_feature[feature0] += 1
        return Action(x=x, f=[feature0])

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

        use_last = use_last and self._last_proposal.action.f[0] == feature0

        if use_last:
            return self._last_proposal.action

        if self._in_zero_phase:
            phase = "zero"
            shared = self.share_zero    # True
            action = self._zero_propose()
            proposal = Proposal(
                action=action,
                phase=phase,
                shared=shared,
                is_pending=True,
            )
            self._last_proposal = proposal
            return action

        if feature0 is None:
            feature0 = self._last_proposal.action.f[0]
        feature0 = self._require_feature0(feature0)

        # Warm phase for THIS feature
        if self._in_warm_phase_feature0(feature0):
            phase = "warm"
            shared = self.share_warm    # False
            action = self._uniform_propose_feature0(feature0)
            proposal = Proposal(
                action=action,
                phase=phase,
                shared=shared,
                is_pending=True,
            )
            self._last_proposal = proposal
            return action

        # Postwarm
        if self.use_acquisition:
            action = self._propose(feature0=feature0)
        else:
            action = self._uniform_propose_feature0(feature0)

        proposal = Proposal(
            action=action,
            phase="postwarm",
            shared=False,
            is_pending=True,
        )
        self._last_proposal = proposal
        return action

    def state_dict(self, include_posterior=True):
        d = super().state_dict(include_posterior=include_posterior)
        perm_x = [
            None if p is None else np.asarray(p).tolist()
            for p in self._perm_x_feature
        ]
        d["independent_features"] = {
            "_feature_counts": self._feature_counts,
            "_perm_x_feature": perm_x,
            "_perm_x_i_feature": self._perm_x_i_feature,
        }
        return d

    def load_state_dict(self, state):
        super().load_state_dict(state)
        d = state.get("independent_features", {})

        self._feature_counts = d.get("_feature_counts", self._feature_counts)

        perm_x = d.get("_perm_x_feature", None)
        if perm_x is not None:
            self._perm_x_feature = [
                None if p is None else np.asarray(p, dtype=int)
                for p in perm_x
            ]

        self._perm_x_i_feature = d.get("_perm_x_i_feature", self._perm_x_i_feature)
        return self
    

def make_independent_features(agent_cls):
    class IndependentFeaturesAgent(IndependentFeaturesMixin, agent_cls):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)

    IndependentFeaturesAgent.__name__ = f"IndependentFeatures{agent_cls.__name__}"
    IndependentFeaturesAgent.__qualname__ = IndependentFeaturesAgent.__name__
    return IndependentFeaturesAgent
