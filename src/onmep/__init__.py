import hbmep

from importlib.metadata import version
__version__ = version("onmep")

from onmep.checkpoint import CheckpointManager
from onmep.structures import Observation, ObsArrays
from onmep.telemetry import _now_ns, StepTimes, Telemetry
from onmep.agent.multiprocessing import _shutdown_executors

from onmep.agent import (
    Action,
    Proposal,
    Posterior,
    BaseAgent,
    EIG,
    FocusedEIG,
    EVR,
    PEST,
)
from onmep.protocols.scheduler import Scheduler
from onmep.environment import Simulator

from onmep.lsl import (
    PacketParser,
    make_outlet, build_scheduler,
    make_plotter_outlet, Figure,
    make_posterior_outlet, PosteriorMixin,
    LSL_kw, Plotter_kw, Posterior_kw,
    empty_out, term_color, stream_names,
)

from onmep.lsl.apps import run_agent, run_viewer, run_simulator
