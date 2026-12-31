import hbmep as mep
import onmep as one
from jax import random, numpy as jnp


class Simulator():
    def __init__(self, key, model_dir, draw):
        self.key = key
        self.model_dir = model_dir
        self.draw = draw
        self.inf: mep.InferenceResult = None
        self._init_draw()
        return

    def _init_draw(self):
        inf = mep.load(
            self.model_dir,
            model_class=mep.StandardHB,
            memmap_draw=self.draw,
        )
        model = inf.model

        population = {
            name: inf.posterior[name]
            for name in model.population_sites
        }

        df = inf.df.iloc[[0]].reset_index(drop=True).copy()
        df[model.features[0]] = 0
        df[model.intensity] = 0.0

        self.key, sub = random.split(self.key)
        ppd = model.predict.__wrapped__(
            model,
            df,
            posterior=population,
            key=sub,
        )
        ppd.pop(mep.site.mu, None)
        ppd.pop(mep.site.obs, None)

        self.inf = mep.InferenceResult(
            model=model,
            posterior={**population, **ppd},
            df=df,
        )
        return

    def state_dict(self) -> dict:
        d = {}
        key_data = random.key_data(self.key)
        d["simulation_env"] = {
            "key_data": key_data.tolist(),
            "key_dtype": str(key_data.dtype.name),
            "model_dir": self.model_dir,
            "draw": self.draw,
        }
        return d

    def load_state_dict(self, state: dict):
        d = state.get("simulation_env", {})
        key_data = d.get("key_data", [0, 0])
        key_dtype = jnp.dtype(d.get("key_dtype", jnp.uint32))
        self.key = random.wrap_key_data(jnp.array(key_data, dtype=key_dtype))
        self.model_dir = d.get("model_dir", self.model_dir)
        self.draw = d.get("draw", self.draw)
        self._init_draw()
        return self

    def _step(self, intensity: float, features: list[int]) -> one.Observation:
        self.inf.df.loc[0, self.inf.model.intensity] = intensity
        self.inf.df.loc[0, self.inf.model.features[-1]] = features[0]

        self.key, sub = random.split(self.key)
        model = self.inf.model
        obs = model.predict.__wrapped__(
            model,
            df=self.inf.df,
            posterior=self.inf.posterior,
            return_sites=[mep.site.obs],
            key=sub,
        )
        obs = obs[mep.site.obs].reshape(-1,)
        assert obs.shape[0] == self.inf.model.num_response

        return one.Observation(
            intensity=intensity,
            features=jnp.asarray(features),
            response=obs,
            info={"draw": self.draw},
        )

    def step(self, action: one.Action) -> one.Observation:
        intensity = action.x
        features = action.f
        obs = self._step(intensity=intensity, features=features)
        return obs

    def stop(self):
        return False
