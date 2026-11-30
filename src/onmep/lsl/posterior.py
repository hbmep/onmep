import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hbmep as mep
import numpy as np
import seaborn as sns
from pylsl import StreamInfo, StreamOutlet, cf_double64

from onmep.agent.base_agent import BaseAgent
from onmep.protocols.scheduler import Scheduler
from onmep.lsl.default_kw import Posteriorkw


def make_posterior_outlet(
    *,
    name: str,
    model: BaseAgent | Scheduler,
    logger=None,
):
    num_samples = (
        model.mcmc_kw.num_chains
        * (
            model.mcmc_kw.num_samples
            // model.mcmc_kw.thinning
        )
    )

    num_channels = (
        len(model.sample_sites)
        * num_samples
        * model.num_response
        * model.K
    )

    info = StreamInfo(
        name=name,
        channel_count=num_channels + 2,
        nominal_srate=0,
        channel_format=cf_double64,
    )

    desc = info.desc()
    config = desc.append_child("custom")

    if isinstance(model, Scheduler):
        model_names = model.model_names
    else:
        model_names = [model.name]

    request = dict(
        N0=str(model.N0),
        N1=str(model.N1),
        K=str(model.K),

        intensity=model.intensity,
        features=",".join(model.features),
        response=",".join(model.response),

        model_names=",".join(model_names),
        num_channels=str(num_channels),
        num_samples=str(num_samples),

        sample_sites=(
            ","
            .join(model.sample_sites)
            .replace("₁", "1")
            .replace("₂", "2")
        )
    )

    for u, v in request.items():
        config.append_child_value(u, v)

    outlet = StreamOutlet(info)
    if logger is not None:
        logger.info(
            f"Created posterior outlet with {num_channels} + 2 channels "
            f"({len(model.sample_sites)} params * {num_samples} samples * "
            f"K ({model.K}) * {model.num_response} responses + feature0 + model_idx)"
        )
    return outlet


class PosteriorMixin:

    def unpack_posterior(self, sample, custom: Posteriorkw):
        arr = np.asarray(sample, dtype=np.float64)
        post = arr[:-2]
        feature_used = int(arr[-2])
        model_idx = int(arr[-1])

        num_samples = custom.num_samples
        sample_sites = custom.sample_sites
        num_response = self.num_response
        K = self.K

        site_shape = (num_samples, K, num_response)
        site_size = num_samples * K * num_response

        posterior = {}
        i = 0
        for name in sample_sites:
            chunk = post[i:i + site_size]
            if chunk.size != site_size:
                raise ValueError(f"{name}: expected {site_size} values, got {chunk.size}")
            posterior[name] = chunk.reshape(site_shape, order="F")
            i += site_size

        if i != post.size:
            raise ValueError(f"Consumed {i} values but received {post.size}")

        posterior = {
            u: v[:, feature_used: feature_used + 1]
            for u, v in posterior.items()
        }
        return posterior, model_idx, feature_used

    def compute_curves(self, posterior: dict):
        posterior.pop("c1", None)
        posterior.pop("c2", None)
        return np.asarray(mep.functional.rectified_logistic(
            self.x_grid[:, None, None, None],
            **{name: value[None] for name, value in posterior.items()}
        ))    

    def draw_threshold_kde(self, ax2, a_samples):
        ax2.cla()

        a_samples = np.asarray(a_samples).reshape(-1)
        if a_samples.size < 2 or np.allclose(a_samples.std(), 0):
            ax2.set_xlim(*self.xlim)
            return

        sns.kdeplot(x=a_samples, ax=ax2, alpha=0.4)

        median = np.median(a_samples)
        ax2.axvline(median, linestyle="--", color="r")
        ax2.text(
            median,
            ax2.get_ylim()[1] * 0.95,
            f"{median:.2f}",
            color="r",
            ha="right",
            va="top",
            rotation=90,
        )

        ax2.set_xlim(*self.xlim)
        ax2.set_ylim(0, ax2.get_ylim()[1])
        return

    def plot_posterior(self, *, sample, custom: Posteriorkw):
        post, model_idx, feature_used = self.unpack_posterior(
            sample=sample, custom=custom
        )

        if not (0 <= model_idx < self.num_models):
            return
        
        if not (0 <= feature_used < self.K):
            return

        y = self.compute_curves(post)
        y = y[:, :, 0, :]   # (N, S, R)

        a = post.get(mep.site.a, None)  # (S, 1, R)

        for k in range(self.num_response):
            _, row, col = self._get_idx(model_idx, feature_used, k)

            yk = y[..., k]
            y_med = np.median(yk, axis=1)
            y_lo = np.quantile(yk, 0.025, axis=1)
            y_hi = np.quantile(yk, 0.975, axis=1)

            ax = self.axes[row][col]
            self.median_lines[row][col].set_data(self.x_grid, y_med)

            old_poly = self.band_polys[row][col]
            if old_poly is not None:
                old_poly.remove()

            self.band_polys[row][col] = ax.fill_between(
                self.x_grid,
                y_lo,
                y_hi,
                color="grey",
                alpha=0.15,
                zorder=1,
            )

            if a is not None:
                ak = a[:, 0, k]
                self.draw_threshold_kde(self.ax2s[row][col], ak)

        return
