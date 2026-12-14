"""Final layers that contract plaquette features with diagonal MPDOs.

The input holds one d x d matrix per site, [batch, sites, d, d] or
[batch, rows, columns, d, d], as produced by the first layer of a deep EPDO.
"""

from typing import Any

import jax.numpy as jnp
from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import NNInitFunc

from ._chain import contract, contract_strings, diagonal_chain_weighted, every_string


def _sites(x):
    """Flatten the lattice axes: [batch, ..., d, d] -> [batch, sites, d, d]."""
    return x.reshape(x.shape[0], -1, *x.shape[-2:])


class DiagMPDOLayer(nn.Module):
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    @nn.compact
    def __call__(self, x):
        x = _sites(x)
        shape = (x.shape[1], x.shape[-1], self.bond_dim)
        tensors = self.param("tensors", self.kernel_init, shape, self.param_dtype) + 1
        return contract(diagonal_chain_weighted, tensors, x, log=self.log_mode)


class DiagSBDOLayer(nn.Module):
    num_strings: int = 2
    """The number of strings"""
    bond_dim: int = 2
    """Bond dimension of the MPS tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    @nn.compact
    def __call__(self, x):
        x = _sites(x)
        shape = (self.num_strings, x.shape[1], x.shape[-1], self.bond_dim)
        tensors = self.param("tensors", self.kernel_init, shape, self.param_dtype) + 1
        return contract_strings(
            diagonal_chain_weighted,
            tensors,
            every_string(x, self.num_strings),
            log=self.log_mode,
        )
