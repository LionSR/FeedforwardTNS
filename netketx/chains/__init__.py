"""Products of matrix product chains for variational Monte Carlo: string-bond states and MPS.

- ``network``: ``Chains``, one object with the tensors, the path of every chain and the kernels. The
  sampler, the operators and the driver need nothing else from an ansatz.
- ``energy``: local estimators of terms on one and two sites from the partial products.
- ``schedule``: the order of the moves of a sweep, and which partial products it has to renew.
- ``kernels``: the contractions that take the time, once per implementation.

A model only supplies ``network()``.
"""

from .energy import (
    diagonal_energy,
    local_energy,
    local_energy_and_factors,
    pair_terms,
)
from .network import Chains, as_paths, double, pack

__all__ = [
    "Chains",
    "as_paths",
    "diagonal_energy",
    "double",
    "local_energy",
    "local_energy_and_factors",
    "pack",
    "pair_terms",
]
