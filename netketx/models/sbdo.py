from functools import partial
from math import isqrt
from typing import Any

import numpy as np
from flax import linen as nn
from jax import numpy as jnp
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc

from ._chain import (
    closed_chain_mixed,
    contract_strings,
    diagonal_chain_mixed,
    every_string,
    open_chain_mixed,
    stack,
)
from .mpdo import MPDOOpen, MPDOPeriodic
from .mps import chain_network
from .sbs import _rows, lifted_strings
from .utils import local_indices_mixed, snake_orderings


class Lifted2DSBDO(nn.Module):
    """One MPDO per row and per column, with parameters stacked along the strings."""

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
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
            MPDOPeriodic if self.pbc else MPDOOpen,
            hilbert=self.hilbert,
            L=L,
            bond_dim=self.bond_dim,
            kraus_dim=self.kraus_dim,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            log_mode=self.log_mode,
        )
        tensors = lifted_strings(module, L, ("sbdo_horizontal", "sbdo_vertical"))
        return tensors, np.concatenate((_rows(L), _rows(L).T))

    def network(self, dtype=None, impl="auto"):
        """What ``MetropolisStrings`` contracts, in the precision ``dtype``."""
        tensors, paths = self.strings()
        return chain_network(tensors, paths, self.pbc, dtype, impl, mixed=True)

    def __call__(self, x):
        tensors, paths = self.strings()
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        kernel = closed_chain_mixed if self.pbc else open_chain_mixed
        ρ = contract_strings(
            kernel, tensors, s[:, paths], t[:, paths], log=self.log_mode
        )
        return ρ.reshape(batch_shape)


class Lines2DSBDO(nn.Module):
    """
    The LinesSBDOOpen class represents a String Bond Density Operator (SBDO) model.
    It combines multiple MPDOOpen/MPDOPeriodic instances, each corresponding to a
    horizontal and vertical string of sites, and computes the
    resulting state as a product of the individual MPDOOpen/MPDOPeriodic states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
    pbc: bool = False
    """Whether to use periodic boundary conditions."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the density matrix."""

    def setup(self):
        self._L = L = isqrt(self.hilbert.size)
        module = partial(
            MPDOPeriodic if self.pbc else MPDOOpen,
            hilbert=self.hilbert,
            L=L,
            bond_dim=self.bond_dim,
            kraus_dim=self.kraus_dim,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            log_mode=self.log_mode,
        )
        self.horizontal_mpdo_list = [module() for _ in range(L)]
        self.vertical_mpdo_list = [module() for _ in range(L)]

    def strings(self):
        """The chains and their paths."""
        # The "horizontal" strings historically run along the columns.
        paths = np.concatenate((_rows(self._L).T, _rows(self._L)))
        strings = (*self.horizontal_mpdo_list, *self.vertical_mpdo_list)
        return [m.chain() for m in strings], paths

    def network(self, dtype=None, impl="auto"):
        """What ``MetropolisStrings`` contracts, in the precision ``dtype``."""
        tensors, paths = self.strings()
        return chain_network(stack(tensors), paths, self.pbc, dtype, impl, mixed=True)

    def __call__(self, x):
        tensors, paths = self.strings()
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        kernel = closed_chain_mixed if self.pbc else open_chain_mixed
        ρ = contract_strings(
            kernel, tensors, s[:, paths], t[:, paths], log=self.log_mode
        )
        return ρ.reshape(batch_shape)


class SnakeSBDO(nn.Module):
    """
    The SnakeSBDO class represents a String Bond Density Operator (SBDO) model.
    It combines multiple MPDOOpen/MPDOPeriodic instances, each corresponding to a
    different snake ordering of sites, and computes the
    resulting state as a product of the individual MPDOOpen/MPDOPeriodic states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 2
    """The number of snake orderings (MPDOOpen instances) to use, at most four."""
    pbc: bool = False
    """Whether to use periodic boundary conditions."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        # Both copies follow the same path through the physical lattice.
        self.orderings = snake_orderings(self.hilbert.size)
        module = MPDOPeriodic if self.pbc else MPDOOpen
        self.mpdo_list = [
            module(
                hilbert=self.hilbert,
                bond_dim=self.bond_dim,
                kraus_dim=self.kraus_dim,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
                log_mode=self.log_mode,
            )
            for _ in range(self.num_strings)
        ]

    def strings(self):
        """The chains and their paths."""
        paths = np.stack(self.orderings[: self.num_strings])
        return [m.chain() for m in self.mpdo_list[: len(paths)]], paths

    def network(self, dtype=None, impl="auto"):
        """What ``MetropolisStrings`` contracts, in the precision ``dtype``."""
        tensors, paths = self.strings()
        return chain_network(stack(tensors), paths, self.pbc, dtype, impl, mixed=True)

    def __call__(self, x):
        tensors, paths = self.strings()
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        kernel = closed_chain_mixed if self.pbc else open_chain_mixed
        ρ = contract_strings(
            kernel, tensors, s[:, paths], t[:, paths], log=self.log_mode
        )
        return ρ.reshape(batch_shape)


class DiagSBDO(nn.Module):
    r"""
    A String Bond Density Operator (SBDO) model with diagonal tensors.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 2
    """The number of strings"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        shape = (
            self.num_strings,
            self.hilbert.size,
            self.hilbert.local_size,
            self.bond_dim,
            self.kraus_dim,
        )
        self.all_tensors = (
            self.param("tensors", self.kernel_init, shape, self.param_dtype)
            + 1 / self.bond_dim**2
        )

    def __call__(self, x):
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        ρ = contract_strings(
            diagonal_chain_mixed,
            self.all_tensors,
            every_string(s, self.num_strings),
            every_string(t, self.num_strings),
            log=self.log_mode,
        )
        return ρ.reshape(batch_shape)
