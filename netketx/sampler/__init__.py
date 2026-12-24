"""Replica proposals for log kernels, plus legacy raw-amplitude adapters."""

from netket.sampler import MetropolisRule

from . import rules
from .exact import ExactSampler
from .metropolis import (
    MetropolisExchange,
    MetropolisHamiltonian,
    MetropolisLocal,
    MetropolisSamplerPsi,
)
from .peps import MetropolisPEPS
from .spin import weighted_spin_exchange
from .strings import MetropolisStrings
from .thermal import HubbardRule, ReplicaRule, renyi_samplers

Metropolis = MetropolisSampler = MetropolisSamplerPsi
