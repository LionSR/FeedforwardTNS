from typing import Any, Optional
from functools import partial

from flax import linen as nn
import jax
from jax import numpy as jnp
from jax import vmap
from jax.nn.initializers import normal

from netket.hilbert import DiscreteHilbert, HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

import math

# from netketx.models import MPDOOpen, MPDOPeriodic
from netketx.models import MPDOPeriodic


class MPDOOpen(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) with open boundary conditions for a quantum mixed state of discrete
    degrees of freedom, wrapped as a Jax machine.

    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \sum_{\alpha_1, \dots, \alpha_{N-1}} A[s_1, s_1']^{\alpha_1} \dots A[s_N, s_N']^{\alpha_{N-1}},

    for arbitrary local quantum numbers :math:`s_i`, where :math:`A^{\alpha_i}[s_i, s_i']` is a tensor
    of dimensions (bdim, bdim), depending on the value of the local quantum number :math:`s_i` and the bond index :math:`\alpha_{i}` connecting the adjacent tensors.

    The open boundary conditions imply that there are no connections between the first and the last tensors:
    .. math:: A[s_1, s_1']^{\alpha_0} = A[s_N, s_N']^{\alpha_N} = \delta_{s_1, s_1'} \delta_{s_N, s_N'}
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    L: Optional[int] = None
    """Number of sites in the MPS chain (which can be used to re-define the length)."""
    unroll: int = 1
    """the number of scan iterations to unroll within a single iteration of a loop."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        L, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        if self.L is not None:
            L = self.L
        self._L, self._d, self._D, self._Χ = L, d, D, Χ
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        self.left_tensors = self.param("left_tensors", self.kernel_init, (d, D, Χ), self.param_dtype)
        self.right_tensors = self.param("right_tensors", self.kernel_init, (d, D, Χ), self.param_dtype)

        # determine shape of unit cell
        unit_cell_shape = (L - 2, d, D, D, Χ)

        self.middle_tensors = self.param("middle_tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        qn_x = self.hilbert.states_to_local_indices(x)
        ρ = jax.vmap(self.trace_mpdo)(qn_x)
        return ρ

    def trace_mpdo(self, qn):
        qn_r, qn_c = jnp.split(qn, 2, axis=-1)

        left_edge = self.left_tensors[qn_r[0], :] @ jnp.conj(self.left_tensors[qn_c[0], :]).T
        right_edge = self.right_tensors[qn_r[-1], :] @ jnp.conj(self.right_tensors[qn_c[-1], :]).T

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor, qn_r, qn_c = pair
            tensor_r = tensor[qn_r, :]
            tensor_c = jnp.conj(tensor[qn_c, :])

            triangle_tensor = jnp.einsum("ijk,il->jkl", tensor_r, edge)
            edge = jnp.einsum("jkl,lmk->jm", triangle_tensor, tensor_c)

            return edge, None

        L = self._L

        edge_from_left, _ = jax.lax.scan(
            scan_func, left_edge, (self.middle_tensors[0 : L // 2 - 2], qn_r[1 : L // 2 - 1], qn_c[1 : L // 2 - 1]), unroll=self.unroll
        )
        edge_from_right, _ = jax.lax.scan(
            scan_func,
            right_edge,
            (self.middle_tensors[L // 2 - 1 : L - 2], qn_r[L // 2 : L - 1], qn_c[L // 2 : L - 1]),
            unroll=self.unroll,
            reverse=True,
        )

        ρ = jnp.einsum("ij,ij->", edge_from_left, edge_from_right)
        return ρ


class Lifted2DSBDO(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    pbc: bool = False
    """Whether to use periodic boundary conditions."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    @nn.compact
    def __call__(self, x):
        N, d, D, Χ = self.hilbert.size, self.local_size, self.bond_dim, self.kraus_dim
        L = math.isqrt(N)
        ma_class = partial(
            MPDOPeriodic if self.pbc else MPDOOpen,
            hilbert=self.hilbert,
            L=L,
            bond_dim=D,
            kraus_dim=Χ,
            local_size=d,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            log_mode=self.log_mode,
        )
        ma_class = nn.checkpoint(ma_class)

        VmapSBDO_horizontal = nn.vmap(ma_class, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=1)
        VmapSBDO_vertical = nn.vmap(ma_class, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=1)

        x = jnp.atleast_2d(x)
        x_shape = x.shape
        xr, xc = jnp.split(x, 2, axis=1)

        xr = xr.reshape(x_shape[0], L, L)
        xc = xc.reshape(x_shape[0], L, L)

        xr_transposed = xr.transpose((0, 2, 1))
        xc_transposed = xc.transpose((0, 2, 1))

        x_horizontal = jnp.concatenate((xr, xc), axis=2)
        x_vertical = jnp.concatenate((xr_transposed, xc_transposed), axis=2)

        # ma_horizontal = VmapSBDO_horizontal(name="sbdo_horizontal")
        # ma_vertical = VmapSBDO_vertical(name="sbdo_vertical")

        # ρ_horizontal = ma_horizontal(x_horizontal)
        # ρ_vertical = ma_vertical(x_vertical)

        ρ_horizontal = VmapSBDO_horizontal(name="sbdo_horizontal")(x_horizontal)
        ρ_vertical = VmapSBDO_vertical(name="sbdo_vertical")(x_vertical)

        if self.log_mode:
            log_ρ = jnp.sum(ρ_horizontal, axis=0) + jnp.sum(ρ_vertical, axis=0)
            return log_ρ
        else:
            ρ = jnp.prod(ρ_horizontal, axis=0) * jnp.prod(ρ_vertical, axis=0)
            return ρ
