"""Contraction of open PEPS for variational Monte Carlo, in four layers.

- ``kernels``: the few contractions that take the time, once per implementation.
- ``boundary``: truncated boundaries of all rows, the amplitude and its derivative.
- ``network``: ``Ket``, one object with the tensors, the boundary bond dimension and the kernels. The
  sampler, the operators and the drivers need nothing else from an ansatz. ``density`` has the same
  for a density matrix.
- ``energy``: local estimators from the environments of a network.
- ``connected``: the elements of a density matrix that an operator connects to its diagonal.
- ``electron_density``: the density matrix of electrons, in two layers of ``electrons``.
- ``electrons``: the network of spinful electrons in blocks of conserved parities, on ``fermions`` for the
  signs, ``z2`` for the blocks and ``hubbard`` for the terms of an operator. ``simple_update`` prepares its
  tensors, and ``projection`` projects a state on the symmetries of the lattice.
- ``gauge``: the equivalent tensors that suit an optimization.

A model only supplies ``network()``. A new implementation is a module in ``kernels``.
"""

from .density import density_network
from .energy import local_energy, local_energy_and_derivative, patch_terms
from .gauge import balance
from .hubbard import electron_terms
from .network import Ket

__all__ = [
    "Ket",
    "balance",
    "density_network",
    "electron_terms",
    "local_energy",
    "local_energy_and_derivative",
    "patch_terms",
]
