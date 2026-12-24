"""Contraction of open PEPS for variational Monte Carlo, in four layers.

- ``kernels``: the few contractions that take the time, once per implementation.
- ``boundary``: truncated boundaries of all rows, the amplitude and its derivative.
- ``network``: ``Ket``, one object with the tensors, the boundary bond dimension and the kernels. The
  sampler, the operators and the drivers need nothing else from an ansatz. ``density`` has the same
  for a density matrix.
- ``energy``: local estimators from the environments of a network.
- ``gauge``: the equivalent tensors that suit an optimization.
- ``purification``: the density matrix of a purified PEPS applied to the purification, for the purity.

A model only supplies ``network()``. A new implementation is a module in ``kernels``.
"""

from .density import density_network
from .energy import local_energy, local_energy_and_derivative, patch_terms
from .gauge import balance
from .network import Ket
from .purification import log_density_times_purification, log_trace

__all__ = [
    "Ket",
    "balance",
    "density_network",
    "local_energy",
    "local_energy_and_derivative",
    "log_density_times_purification",
    "log_trace",
    "patch_terms",
]
