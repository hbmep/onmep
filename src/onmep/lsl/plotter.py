import math

import hbmep as mep
import numpy as np
from pylsl import StreamInfo, StreamOutlet, cf_double64

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from onmep.protocols.scheduler import Scheduler
from onmep.lsl.posterior import PosteriorMixin
from onmep.lsl.default_kw import Plotter_kw

XLIM = (-5, 105)


def make_plotter_outlet(
    *,
    name: str,
    model: Scheduler,
    reset_connection: bool = True,
    recording_id: str | None = None,
    logger=None,
):
    # (x, feature0, *responses, model_idx, shared_across_models, shared_across_feature0)
    channel_count = 2 + model.num_response + 3
    info = StreamInfo(
        name=name,
        channel_count=channel_count,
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
        reset_connection=str(reset_connection).lower(),

        intensity=model.intensity,
        features=",".join(model.features),
        response=",".join(model.response),

        K=str(model.K),
        N0=str(model.N0),
        N1=str(model.N1),
        grid_min=str(float(model.ref.grid_x.min())),
        grid_max=str(float(model.ref.grid_x.max())),

        model_names=",".join(model_names),
    )

    if recording_id is not None:
        request["recording_id"] = recording_id

    for u, v in request.items():
        config.append_child_value(u, v)

    outlet = StreamOutlet(info)
    if logger is not None:
        logger.info(f"Created plotter outlet: {name}")
    return outlet


class Figure(PosteriorMixin):
    def __init__(self, *, custom: Plotter_kw):
        self.K = custom.K
        self.N0 = custom.N0
        self.N1 = custom.N1
        self.model_names = custom.model_names
        self.response = custom.response
        self.features = custom.features

        lo, hi = custom.grid_min, custom.grid_max
        padding = 0.05 * (hi - lo)
        self.xlim = (lo - padding, hi + padding)

        self.fontsize = 8
        self.labelsize = 7

        if self.K == 1:
            nr, nc = self.num_models, self.num_response

            if self.num_models == 1:
                figsize = (4 * nc, 2.4 * nr)
            else:
                figsize = (3 * nc, 1.6 * nr)
            
        else:
            if self.num_models > 1:
                raise ValueError
            
            if self.num_response > 1:
                raise ValueError
            
            nr = math.ceil(math.sqrt(self.K))
            nc = math.ceil(self.K / nr)
            
            figsize = (2.5 * nc, 2 * nr)

        x_grid = np.linspace(lo, hi, 1001)

        plt.ion()
        fig, axes = plt.subplots(
            *(nr, nc),
            squeeze=False,
            sharex=True,
            constrained_layout=True,
            figsize=figsize,
        )

        points_x = [[[] for _ in range(nc)] for _ in range(nr)]
        points_y = [[[] for _ in range(nc)] for _ in range(nr)]
        shared_x = [[[] for _ in range(nc)] for _ in range(nr)]
        shared_y = [[[] for _ in range(nc)] for _ in range(nr)]
        sample_counts = [[0 for _ in range(nc)] for _ in range(nr)]

        scatters = [[None for _ in range(nc)] for _ in range(nr)]
        shared_scatters = [[None for _ in range(nc)] for _ in range(nr)]
        median_lines = [[None for _ in range(nc)] for _ in range(nr)]
        band_polys = [[None for _ in range(nc)] for _ in range(nr)]
        ax2s = [[None for _ in range(nc)] for _ in range(nr)]

        for i in range(nr):
            for j in range(nc):
                ax = axes[i][j]
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.set_xlim(*self.xlim)
                ticks = np.linspace(lo, hi, 6)
                ax.set_xticks(ticks)
                ax.set_xticklabels([f"{value:g}" for value in ticks])
                ax.tick_params(
                    axis="both",
                    left=True,
                    labelleft=True,
                    bottom=True,
                    labelbottom=True,
                    labelsize=self.labelsize,
                )

                scatters[i][j] = ax.scatter([], [], alpha=0.8, zorder=3)
                shared_scatters[i][j] = ax.scatter([], [], color="green", alpha=0.9, zorder=4)
                median_lines[i][j], = ax.plot([], [], zorder=2)

                ax2 = inset_axes(
                    ax,
                    width="100%",
                    height="70%",
                    loc="lower left",
                    bbox_to_anchor=(0, 0, 1, 1),
                    bbox_transform=ax.transAxes,
                    borderpad=0,
                )
                ax2.sharex(ax)
                ax.set_zorder(1)
                ax2.set_zorder(5)
                ax2.set_facecolor("none")
                ax2.set_xlabel("")
                ax2.set_ylabel("")
                ax2.spines[["right", "top", "left", "bottom"]].set_visible(False)
                ax2.tick_params(
                    axis="both",
                    left=False,
                    labelleft=False,
                    bottom=False,
                    labelbottom=False,
                )
                ax2s[i][j] = ax2

        self.fig = fig
        self.axes = axes
        self.latest_markers = [
            [
                ax.plot(
                    [], [],
                    marker="o",
                    linestyle="none",
                    markersize=10,
                    markerfacecolor="none",
                    markeredgecolor="red",
                    markeredgewidth=1.8,
                    zorder=10,
                )[0]
                for ax in row
            ]
            for row in axes
        ]
        self.nr = nr
        self.nc = nc

        self.x_grid = x_grid
        self.points_x = points_x
        self.points_y = points_y
        self.shared_x = shared_x
        self.shared_y = shared_y
        self.sample_counts = sample_counts
        self.scatters = scatters
        self.shared_scatters = shared_scatters
        self.median_lines = median_lines
        self.band_polys = band_polys
        self.ax2s = ax2s

        self.update_titles()
        return

    @property
    def num_response(self) -> int:
        return len(self.response)

    @property
    def num_models(self) -> int:
        return len(self.model_names)

    def unpack_plotter_sample(self, *, sample):
        arr = np.asarray(sample, dtype=np.float32)

        expected = 5 + self.num_response
        if arr.size != expected:
            raise ValueError(f"Expected plotter sample length {expected}, got {arr.size}")

        (
            intensity_used,
            feature_used,
            *response,
            model_idx,
            shared_across_models,
            shared_across_feature0,
        ) = arr

        return (
            float(intensity_used),
            int(feature_used),
            response,
            int(model_idx),
            bool(shared_across_models),
            bool(shared_across_feature0),
        )
    
    def _get_idx(self, model: int, feature0: int, response: int):
        idx = (
            model * (self.K * self.num_response)
            + feature0 * self.num_response
            + response
        )
        row = idx // self.nc
        col = idx % self.nc        
        return idx, row, col

    def update_title(self, model: int, feature0: int, response: int):
        _, row, col = self._get_idx(model, feature0, response)
        self.axes[row][col].set_title(
            f"{self.model_names[model]}, f0={feature0}, M={response}"
            f" | n={self.sample_counts[row][col]}",
            fontsize=self.fontsize
        )
        return

    def update_titles(self):
        for i in range(self.num_models):
            for j in range(self.K):
                for k in range(self.num_response):
                    self.update_title(i, j, k)
        return

    def update_scatter(self, model: int, feature0: int, response: int):
        _, row, col = self._get_idx(model, feature0, response)
        xs = self.points_x[row][col]
        ys = self.points_y[row][col]
        scatter = self.scatters[row][col]
        if len(xs) == 0:
            scatter.set_offsets(np.empty((0, 2)))
        else:
            scatter.set_offsets(np.column_stack([xs, ys]))
        return

    def plot_sample(self, *, sample):
        (
            intensity_used,
            feature_used,
            response,
            model_idx,
            shared_across_models,
            shared_across_feature0,
        ) = self.unpack_plotter_sample(sample=sample)

        for row in self.latest_markers:
            for marker in row:
                marker.set_data([], [])

        models = [model_idx]
        if shared_across_models:
            models = list(range(self.num_models))
        
        features = [feature_used]
        if shared_across_feature0:
            features = list(range(self.K))
        
        for i in models:
            for j in features:
                for k in range(self.num_response):
                    _, row, col = self._get_idx(i, j, k)
                    self.sample_counts[row][col] += 1
                    self.points_x[row][col].append(intensity_used)
                    self.points_y[row][col].append(response[k])
                    self.update_scatter(i, j, k)
                    self.update_title(i, j, k)
                    self.latest_markers[row][col].set_data(
                        [intensity_used],
                        [response[k]],
                    )
