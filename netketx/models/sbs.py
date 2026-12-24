from functools import partial
from math import isqrt
from typing import Any

import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import Array, DType, NNInitFunc

from ._chain import (
    closed_chain,
    concatenate,
    contract_strings,
    diagonal_chain,
    every_string,
    open_chain,
    stack,
)
from .mps import MPSOpen, MPSPeriodic, chain_network
from .utils import local_indices, snake_orderings


def _rows(L):
    """Sites of each row of an L x L lattice in row-major order, [L, L]."""
    return np.arange(L * L).reshape(L, L)


def lifted_strings(module, L, names):
    """Stacked chains of ``module`` vmapped over L strings, one set per name.

    The parameters keep the layout of ``nn.vmap``: one collection per name
    with a leading string axis.
    """
    strings = nn.vmap(
        module,
        variable_axes={"params": 0},
        split_rngs={"params": True},
        in_axes=(),
        axis_size=L,
        methods=["chain"],
    )
    return concatenate([strings(name=name).chain() for name in names])


class Lifted2DSBS(nn.Module):
    """One MPS per row and per column, with parameters stacked along the strings."""

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    pbc: bool = False
    """Whether to use periodic boundary conditions."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    @nn.compact
    def strings(self):
        """Stacked chains and their paths."""
        L = isqrt(self.hilbert.size)
        module = partial(
            MPSPeriodic if self.pbc else MPSOpen,
            hilbert=self.hilbert,
            L=L,
            bond_dim=self.bond_dim,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            log_mode=self.log_mode,
        )
        tensors = lifted_strings(module, L, ("sbs_horizontal", "sbs_vertical"))
        return tensors, np.concatenate((_rows(L), _rows(L).T))

    def network(self, dtype=None, impl="auto"):
        """What the sampler, operator and driver for strings contract, in the precision ``dtype``."""
        return chain_network(*self.strings(), self.pbc, dtype, impl)

    def __call__(self, x):
        tensors, paths = self.strings()
        labels, batch_shape = local_indices(self.hilbert, x)
        kernel = closed_chain if self.pbc else open_chain
        ψ = contract_strings(kernel, tensors, labels[:, paths], log=self.log_mode)
        return ψ.reshape(batch_shape)


class Lines2DSBS(nn.Module):
    """
    The LinesSBSOpen class represents a String Bond State (SBS) model.
    It combines multiple MPSOpen/MPSPeriodic instances, each corresponding to a
    horizontal and vertical string of sites, and computes the
    resulting state as a product of the individual MPSOpen/MPSPeriodic states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    pbc: bool = False
    """Whether to use periodic boundary conditions."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        self._L = L = isqrt(self.hilbert.size)
        module = partial(
            MPSPeriodic if self.pbc else MPSOpen,
            hilbert=self.hilbert,
            L=L,
            bond_dim=self.bond_dim,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            log_mode=self.log_mode,
        )
        self.horizontal_mps_list = [module() for _ in range(L)]
        self.vertical_mps_list = [module() for _ in range(L)]

    def strings(self):
        """The chains and their paths."""
        # The "horizontal" strings historically run along the columns.
        paths = np.concatenate((_rows(self._L).T, _rows(self._L)))
        strings = (*self.horizontal_mps_list, *self.vertical_mps_list)
        return [m.chain() for m in strings], paths

    def network(self, dtype=None, impl="auto"):
        """What the sampler, operator and driver for strings contract, in the precision ``dtype``."""
        tensors, paths = self.strings()
        return chain_network(stack(tensors), paths, self.pbc, dtype, impl)

    def __call__(self, x):
        tensors, paths = self.strings()
        labels, batch_shape = local_indices(self.hilbert, x)
        kernel = closed_chain if self.pbc else open_chain
        ψ = contract_strings(kernel, tensors, labels[:, paths], log=self.log_mode)
        return ψ.reshape(batch_shape)


class SnakeSBS(nn.Module):
    """
    The SnakeSBS class represents a String Bond State (SBS) model.
    It combines multiple MPSOpen/Periodic instances, each corresponding to a
    different snake ordering of sites, and computes the
    resulting state as a product of the individual MPSOpen/Periodic states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    num_strings: int
    """The number of snake orderings (MPSOpen instances) to use, at most four."""
    pbc: bool = False
    """Whether to use periodic boundary conditions."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = True
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        self.orderings = snake_orderings(self.hilbert.size)
        module = MPSPeriodic if self.pbc else MPSOpen
        self.mps_list = [
            module(
                hilbert=self.hilbert,
                bond_dim=self.bond_dim,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
                log_mode=self.log_mode,
            )
            for _ in range(self.num_strings)
        ]

    def strings(self):
        """The chains and their paths."""
        paths = np.stack(self.orderings[: self.num_strings])
        return [m.chain() for m in self.mps_list[: len(paths)]], paths

    def network(self, dtype=None, impl="auto"):
        """What the sampler, operator and driver for strings contract, in the precision ``dtype``."""
        tensors, paths = self.strings()
        return chain_network(stack(tensors), paths, self.pbc, dtype, impl)

    def __call__(self, x):
        tensors, paths = self.strings()
        labels, batch_shape = local_indices(self.hilbert, x)
        kernel = closed_chain if self.pbc else open_chain
        ψ = contract_strings(kernel, tensors, labels[:, paths], log=self.log_mode)
        return ψ.reshape(batch_shape)


class DiagSBS(nn.Module):
    """
    The DiagSBS class represents a String Bond State (SBS) model with diagonal tensors.
    Every string visits all sites in the same order.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    num_strings: int = 2
    """The number of strings"""
    bond_dim: float | int = 2
    """Bond dimension of the MPS tensors."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        shape = (
            self.num_strings,
            self.hilbert.size,
            self.hilbert.local_size,
            self.bond_dim,
        )
        self.all_tensors = (
            self.param("tensors", self.kernel_init, shape, self.param_dtype) + 1
        )

    def __call__(self, x: Array):
        labels, batch_shape = local_indices(self.hilbert, x)
        ψ = contract_strings(
            diagonal_chain,
            self.all_tensors,
            every_string(labels, self.num_strings),
            log=self.log_mode,
        )
        return ψ.reshape(batch_shape)
