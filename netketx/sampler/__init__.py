"""Replica proposals for log kernels, plus legacy raw-amplitude adapters."""

from netket.sampler import MetropolisRule

from . import rules
from .direct import DirectSampler
from .exact import ExactSampler
from .fermionic_pepdo import MetropolisFermionicPEPDO
from .fermionic_peps import MetropolisFermionicPEPS
from .metropolis import (
    MetropolisExchange,
    MetropolisHamiltonian,
    MetropolisLocal,
    MetropolisSamplerPsi,
)
from .peps import MetropolisPEPS
from .spin import weighted_spin_exchange
from .strings import MetropolisStrings
from .sweep import SweepSampler
from .thermal import (
    FlipRule,
    HubbardRule,
    ReplicaRule,
    UniformExchangeRule,
    renyi_samplers,
)

MetropolisSampler = MetropolisSamplerPsi
