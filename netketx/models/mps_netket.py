# Copyright 2021 The NetKet Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
from typing import Any

from flax import linen as nn
from jax import numpy as jnp
from jax.nn.initializers import normal
from netket.graph import AbstractGraph
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc

from ._chain import closed_chain, contract, diagonal_chain
from .utils import _unit_cell_period, local_indices


class MPSPeriodicNK(nn.Module):
    r"""
    A periodic Matrix Product State (MPS) for a quantum state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPS is defined as
    .. math:: \Psi(s_1,\dots s_N) = \mathrm{Tr} \left[ A[s_1]\dots A[s_N] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1]` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    graph: AbstractGraph
    """The graph on which the system is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    diag: bool = False
    """Whether or not to use diagonal matrices in the MPS tensors."""
    symperiod: int | None = None
    """
    Periodicity in the chain of MPS tensors.
    The chain of MPS tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""

    def setup(self):
        L = self.hilbert.size
        phys_dim = self.hilbert.local_size

        self._L = L

        # A periodic chain is a connected cycle. Use the abstract graph API
        # rather than rebuilding two igraph objects on every setup.
        if not self.graph.is_connected() or any(
            len(neighbors) != 2 for neighbors in self.graph.adjacency_list()
        ):
            warnings.warn(
                "Warning: graph is not isomorphic to chain with periodic boundary conditions",
                UserWarning,
                stacklevel=2,
            )

        self._symperiod = _unit_cell_period(L, self.symperiod)
        D = self.bond_dim
        if self.diag:
            # Only the diagonals of the matrices are stored.
            shape, offset = (self._symperiod, phys_dim, D), 1
        else:
            shape = (self._symperiod, phys_dim, D, D)
            offset = jnp.eye(D, dtype=self.param_dtype)
        self.kernel = (
            self.param("kernel", self.kernel_init, shape, self.param_dtype) + offset
        )

    def __call__(self, x):
        labels, batch_shape = local_indices(self.hilbert, x)
        repeats = (self._L // self._symperiod,) + (1,) * (self.kernel.ndim - 1)
        tensors = jnp.tile(self.kernel, repeats)
        kernel = diagonal_chain if self.diag else closed_chain
        return contract(kernel, tensors, labels, log=True).reshape(batch_shape)
