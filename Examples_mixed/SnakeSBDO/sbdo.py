from typing import Any
from functools import partial

from flax import linen as nn

from jax import numpy as jnp
from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from netketx.models import MPDOOpen, MPDOPeriodic

# from netketx.models import MPDOPeriodic

from netketx.models.utils import get_orderings_2d_mixed


class SnakeSBDO(nn.Module):
    """
    The SnakeSBDO class represents a String Bond Density Operator (SBDO) model.
    It combines multiple MPDOOpen/MPDOPeriodic instances, each corresponding to a
    different snake ordering of sites, and computes the
    resulting state as a sum of the individual MPDOOpen/MPDOPeriodic states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 2
    """The number of snake orderings (MPDOOpen instances) to use."""
    pbc: bool = False
    """Whether to use periodic boundary conditions."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    @nn.compact
    def __call__(self, x):
        N, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim

        orderings = get_orderings_2d_mixed(N)

        ma_class = partial(
            MPDOPeriodic if self.pbc else MPDOOpen,
            hilbert=self.hilbert,
            bond_dim=D,
            kraus_dim=Χ,
            local_size=d,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            log_mode=self.log_mode,
        )
        VmapSnakeSBDO = nn.vmap(ma_class, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=1)

        x = jnp.atleast_2d(x)

        xs = jnp.array([x[:, orderings[idx]] for idx in range(self.num_strings)])
        xs = xs.transpose(1, 0, 2)
        # print(f"xs.shape = {xs.shape}")

        ρs = VmapSnakeSBDO(name="sbdo_snake")(xs)

        if self.log_mode:
            log_ρ = jnp.sum(ρs, axis=0)
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=0)
            return ρ


class SnakeSBDOShared(nn.Module):
    """
    The SnakeSBDO class represents a String Bond Density Operator (SBDO) model.
    It combines multiple MPDOOpen/MPDOPeriodic instances, each corresponding to a
    different snake ordering of sites, and computes the
    resulting state as a sum of the individual MPDOOpen/MPDOPeriodic states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 2
    """The number of snake orderings (MPDOOpen instances) to use."""
    pbc: bool = False
    """Whether to use periodic boundary conditions."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        N, D, Χ = self.hilbert.size, self.bond_dim, self.kraus_dim
        ma_class = MPDOPeriodic if self.pbc else MPDOOpen

        self.mpdo = ma_class(
            hilbert=self.hilbert,
            bond_dim=D,
            kraus_dim=Χ,
            param_dtype=self.param_dtype,
        )

        self.orderings = get_orderings_2d_mixed(N)

    def __call__(self, x):
        x = jnp.atleast_2d(x)

        if self.log_mode:
            log_ρ = 0.0
            for ordering in self.orderings:
                log_ρ += self.mpdo(x[:, ordering])
            return log_ρ
        else:
            ρ = 1.0
            for ordering in self.orderings:
                ρ *= self.mpdo(x[:, ordering])
            return ρ
