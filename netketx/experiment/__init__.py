"""Declarative VMC experiments: typed configurations, runs addressed by them.

>>> from netketx.experiment import *
>>> e = Experiment(
...     problem=Heisenberg(L=4, dim=2),
...     ansatz=MPDO(bond_dim=8),
...     objective=Renyi(beta=0.4),
...     steps=500,
... )
>>> run = train(e)  # runs/MPDO-Heisenberg-Renyi-<hash>/; train(e) again resumes
>>> warmer = replace(e, objective=Renyi(beta=0.5), start=FromRun(run=run.id))

Run ``python -m netketx.experiment --help`` for the command line.
"""

from msgspec.structs import replace

from .ansatz import *  # noqa: F403
from .ansatz import Ansatz, AnyAnsatz, Mixed
from .config import Choice, Config, load
from .problems import *  # noqa: F403
from .problems import AnyProblem, Problem
from .spec import (
    SGD,
    SR,
    Adam,
    DoubledSR,
    Experiment,
    Fresh,
    FromRun,
    GroundState,
    Identity,
    ImaginaryTime,
    MaxEntropy,
    MinEnergy,
    Renyi,
    Resources,
    Sampling,
    TargetEnergy,
)
from .store import ROOT, Run, runs, table
from .vmc import evaluate, train
