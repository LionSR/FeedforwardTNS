"""String-bond states: products of chains along different paths through the sites."""

from functools import partial

import numpy as np
from flax import linen as nn

from ._base import DensityOperator, TensorLayer, TensorNetwork, option
from ._chain import (
    concatenate,
    contract_strings,
    diagonal_chain,
    diagonal_chain_mixed,
    diagonal_chain_weighted,
    every_string,
    stack,
)
from ._plaquette import lattice_shape
from .mps import MPDOOpen, MPDOPeriodic, MPSOpen, MPSPeriodic, chain_network
from .utils import snake_orderings


def _rows(sites):
    """Sites of each row of an L x L lattice in row-major order, [L, L]."""
    return np.arange(sites).reshape(lattice_shape(sites, 2))


class _Strings(TensorNetwork):
    """A product of chains.

    Subclasses set ``chains``, the classes of the open and the periodic chain, and
    ``names``, which name the parameter collections. They have the fields
    ``bond_dim`` and ``pbc``, and define the method ``strings``. It returns the
    tensors of all chains, as a list or stacked along a leading axis, and the sites
    along every chain, [strings, length].
    """

    log_mode: bool = option(False)
    """Whether to return the complex logarithm of the value."""

    def string(self, L):
        """Constructor of one chain of length ``L`` with the options of this model."""
        kraus = {"kraus_dim": self.kraus_dim} if self.kraus else {}
        return partial(
            self.chains[bool(self.pbc)],
            self.hilbert,
            self.bond_dim,
            L=L,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            **kraus,
        )

    def network(self, dtype=None, impl="auto"):
        """The ``netketx.chains.Chains`` that samplers, operators and drivers contract.

        Args:
            dtype: precision of its tensors, by default that of the parameters.
            impl: implementation of the contractions, see ``netketx.chains.kernels``.
        """
        tensors, paths = self.strings()
        tensors = stack(tensors) if isinstance(tensors, list) else tensors
        return chain_network(tensors, paths, self.pbc, dtype, impl, bool(self.kraus))

    def __call__(self, x):
        tensors, paths = self.strings()
        labels, batch_shape = self.labels(x)
        value = contract_strings(
            self.chains[bool(self.pbc)].kernel,
            tensors,
            *(s[:, paths] for s in labels),
            log=self.log_mode,
        )
        return value.reshape(batch_shape)


class _Separate(_Strings):
    """Every string has its own parameter collection, ``<name>_<i>``.

    Subclasses define ``paths``, the sites of every string, [strings, length], with
    equally many strings for each of ``names``.
    """

    @nn.compact
    def strings(self):
        paths = self.paths()
        string = self.string(paths.shape[1])
        tensors = [
            string(name=f"{name}_{i}").chain()
            for name in self.names
            for i in range(len(paths) // len(self.names))
        ]
        return tensors, paths


class _Snake(_Separate):
    def paths(self):
        return np.stack(snake_orderings(self.hilbert.size)[: self.num_strings])


class _Lines2D(_Separate):
    def paths(self):
        rows = _rows(self.hilbert.size)
        # The "horizontal" strings historically run along the columns.
        return np.concatenate((rows.T, rows))


class _Lifted2D(_Strings):
    """The strings of one direction share a parameter collection, with a string axis."""

    @nn.compact
    def strings(self):
        rows = _rows(self.hilbert.size)
        strings = nn.vmap(
            self.string(len(rows)),
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=(),
            axis_size=len(rows),
            methods=["chain"],
        )
        tensors = concatenate([strings(name=name).chain() for name in self.names])
        return tensors, np.concatenate((rows, rows.T))


class _Diagonal(TensorNetwork):
    """A product of chains of diagonal matrices, all in the same site order.

    Subclasses set ``kernel`` and have the fields ``bond_dim`` and ``num_strings``.
    """

    log_mode: bool = option(False)
    """Whether to return the complex logarithm of the value."""

    @nn.compact
    def __call__(self, x):
        hi, strings = self.hilbert, self.num_strings
        shape = (strings, hi.size, hi.local_size, self.bond_dim, *self.kraus)
        reference = 1 / self.bond_dim**2 if self.kraus else 1
        labels, batch_shape = self.labels(x)
        value = contract_strings(
            self.kernel,
            self.tensor("tensors", shape, reference),
            *(every_string(s, strings) for s in labels),
            log=self.log_mode,
        )
        return value.reshape(batch_shape)


class SnakeSBS(_Snake):
    """The product of one MPS per ordering of the sites in `snake_orderings`."""

    chains = MPSOpen, MPSPeriodic
    names = ("mps_list",)

    bond_dim: int
    """Bond dimension of the MPS tensors."""
    num_strings: int
    """The number of orderings to use, at most four."""
    pbc: bool = False
    """Whether every MPS is periodic."""
    log_mode: bool = option(True)
    """Whether to return the complex logarithm of the amplitude."""


class Lines2DSBS(_Lines2D):
    """The product of one MPS per row and per column, each with its own parameters."""

    chains = MPSOpen, MPSPeriodic
    names = "horizontal_mps_list", "vertical_mps_list"

    bond_dim: int
    """Bond dimension of the MPS tensors."""
    pbc: bool = False
    """Whether every MPS is periodic."""


class Lifted2DSBS(_Lifted2D):
    """One MPS per row and per column, with parameters stacked along the strings."""

    chains = MPSOpen, MPSPeriodic
    names = "sbs_horizontal", "sbs_vertical"

    bond_dim: int
    """Bond dimension of the MPS tensors."""
    pbc: bool = False
    """Whether every MPS is periodic."""


class DiagSBS(_Diagonal):
    """The product of several `DiagMPS` in the same site order."""

    kernel = staticmethod(diagonal_chain)

    num_strings: int = 2
    """The number of strings."""
    bond_dim: int = 2
    """Bond dimension of the MPS tensors."""


class SnakeSBDO(_Snake, DensityOperator):
    """The product of one MPDO per ordering of the sites in `snake_orderings`."""

    chains = MPDOOpen, MPDOPeriodic
    names = ("mpdo_list",)

    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    num_strings: int = 2
    """The number of orderings to use, at most four."""
    pbc: bool = False
    """Whether every MPDO is periodic."""


class Lines2DSBDO(_Lines2D, DensityOperator):
    """The product of one MPDO per row and per column, each with its own parameters."""

    chains = MPDOOpen, MPDOPeriodic
    names = "horizontal_mpdo_list", "vertical_mpdo_list"

    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    pbc: bool = False
    """Whether every MPDO is periodic."""


class Lifted2DSBDO(_Lifted2D, DensityOperator):
    """One MPDO per row and per column, with parameters stacked along the strings."""

    chains = MPDOOpen, MPDOPeriodic
    names = "sbdo_horizontal", "sbdo_vertical"

    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    pbc: bool = False
    """Whether every MPDO is periodic."""


class DiagSBDO(_Diagonal, DensityOperator):
    """The product of several `DiagMPDO` in the same site order."""

    kernel = staticmethod(diagonal_chain_mixed)

    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    num_strings: int = 2
    """The number of strings."""


class DiagSBDOLayer(TensorLayer):
    """A final layer that contracts plaquette features with diagonal MPDOs.

    The input holds one d x d matrix per site, [batch, sites, d, d] or
    [batch, rows, columns, d, d], as produced by the first layer of a deep EPDO.
    """

    num_strings: int = 2
    """The number of strings."""
    bond_dim: int = 2
    """Bond dimension of the MPDO tensors."""
    log_mode: bool = option(False)
    """Whether to return the complex logarithm of the matrix element."""

    @nn.compact
    def __call__(self, x):
        d = x.shape[-1]
        x = x.reshape(len(x), -1, d, d)
        shape = (self.num_strings, x.shape[1], d, self.bond_dim)
        return contract_strings(
            diagonal_chain_weighted,
            self.tensor("tensors", shape),
            every_string(x, self.num_strings),
            log=self.log_mode,
        )
