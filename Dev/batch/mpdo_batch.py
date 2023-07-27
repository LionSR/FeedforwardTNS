from typing import Any, Optional

from flax import linen as nn
import jax
from jax import numpy as jnp
import numpy as np
from jax.nn.initializers import normal

from netket.hilbert import DiscreteHilbert, HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from typing import Optional

from functools import partial

# from nested_checkpoint_scan import nested_checkpoint_scan


class MPDOOpen(nn.Module):
    # class MPDOOpen(eqx.Module):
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
    unroll: int = 1
    """the number of scan iterations to unroll within a single iteration of a loop."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        L, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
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
        ρ = self.trace_mpdo(qn_x)

        if self.log_mode:
            return jnp.log(ρ.astype(self.param_dtype_cplx))
        else:
            return ρ

        return ρ

    def trace_mpdo(self, qn):
        # qn_r, qn_c = jnp.split(qn, 2, axis=-1)
        
        # qn_r = qn_r.swapaxes(0, 1)
        # qn_c = qn_c.swapaxes(0, 1)
        
        qn = qn.swapaxes(0, 1)
        qn_r, qn_c = jnp.split(qn, 2, axis=0)
        
        left_edge_r = jnp.take(self.left_tensors, qn_r[0, :], axis=0)
        left_edge_c = jnp.take(self.left_tensors, qn_c[0, :], axis=0)

        right_edge_r = jnp.take(self.right_tensors, qn_r[-1, :], axis=0)
        right_edge_c = jnp.take(self.right_tensors, qn_c[-1, :], axis=0)

        left_edge = jnp.einsum("bij,bkj->bik", left_edge_r, jnp.conj(left_edge_c))
        right_edge = jnp.einsum("bij,bkj->bik", right_edge_r, jnp.conj(right_edge_c))

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor, qn_r, qn_c = pair
            tensor_r_take = jnp.take(tensor, qn_r, axis=0)
            tensor_c_take = jnp.conj(jnp.take(tensor, qn_c, axis=0))

            triangle_tensor = jnp.einsum("bijk,bil->bjkl", tensor_r_take, edge)
            edge = jnp.einsum("bjkl,blmk->bjm", triangle_tensor, tensor_c_take)
            
            # edge = jnp.einsum("bijk,bil,blmk->bjm", tensor_r_take, edge, tensor_c_take)
            
            # triangle_tensor = jnp.einsum("bijk,bil->bjlk", tensor_r_take, edge)
            # edge = jnp.einsum("bjlk,blmk->bjm", triangle_tensor, tensor_c_take)
            # slower

            # triangle_tensor = jnp.einsum("bijk,bil->bjlk", tensor_r_take, edge)
            # edge = jnp.einsum("bjlk,blmk->bjm", triangle_tensor, tensor_c_take)
            # slower
            
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (self.middle_tensors, qn_r[1:-1, :], qn_c[1:-1, :]), unroll=self.unroll)
        rho = jnp.einsum("bij, bij->b", edge, right_edge)
        return rho


class MPDOPeriodic(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) with periodic boundary conditions for a quantum mixed state of discrete
    degrees of freedom, wrapped as a Jax machine.

    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \sum_{\alpha_1, \dots, \alpha_{N-1}} A^{\alpha_1}[s_1, s_1'] \dots A^{\alpha_{N-1}}[s_N, s_N'] \dots A^{\alpha_N}[s_1, s_1'],

    for arbitrary local quantum numbers :math:`s_i`, where :math:`A^{\alpha_i}[s_i, s_i']` is a tensor
    of dimensions (bdim, bdim), depending on the value of the local quantum number :math:`s_i` and the bond index :math:`\alpha_{i}` connecting the adjacent tensors.

    The periodic boundary conditions imply that there are connections between the first and the last tensors:
    .. math:: A^{\alpha_N}[s_1, s_1'] = A^{\alpha_1}[s_1, s_1'] \delta_{s_N, s_N'}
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
    symperiod: Optional[bool] = None
    """
    Periodicity in the chain of MPDO tensors.
    The chain of MPDO tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""

    unroll: int = 1
    """the number of scan iterations to unroll within a single iteration of a loop."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""

    def setup(self):
        L, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        if self.L is not None:
            L = self.L
        self._L, self._d, self._D, self._Χ = L, d, D, Χ

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # determine shape of unit cell
        if self.symperiod is None:
            self._symperiod = L
        else:
            self._symperiod = self.symperiod

        if L % self._symperiod == 0 and self._symperiod > 0:
            unit_cell_shape = (self._symperiod, d, D, D, Χ)
        else:
            raise AssertionError("The number of degrees of freedom of the Hilbert space needs to be a multiple of the period of the MPS")

        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        # create all tensors in mps from unit cell
        all_tensors = jnp.tile(self.tensors, (self._L // self._symperiod, 1, 1, 1, 1))

        x = jnp.atleast_2d(x)
        qn_x = self.hilbert.states_to_local_indices(x)

        ρ = self.trace_mpdo(qn_x)
        if self.log_mode:
            return jnp.log(ρ.astype(self.param_dtype_cplx))
        else:
            return ρ

    def trace_mpdo(self, qn):
        qn_r, qn_c = jnp.split(qn, 2, axis=-1)

        edge = jnp.repeat(jnp.eye(self._D**2)[jnp.newaxis, :, :], (qn.shape[0]), axis=0)

        qn_r = qn_r.swapaxes(0, 1)
        qn_c = qn_c.swapaxes(0, 1)

        def scan_func(edge, pair):
            tensor, qn_r, qn_c = pair
            tensor_take_r = jnp.take(tensor, qn_r, axis=0)
            tensor_take_c = jnp.conj(jnp.take(tensor, qn_c, axis=0))
            tensor_contracted = jnp.einsum("bijk,blmk->biljm",tensor_take_r, tensor_take_c)
            matrix = tensor_contracted.reshape(-1, self._D**2, self._D**2)
            edge = jnp.einsum("bij,bjk->bik", edge, matrix)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, edge, (self.tensors, qn_r, qn_c), unroll=self.unroll) 
        rho = jnp.einsum("bij->b", edge)
        return rho