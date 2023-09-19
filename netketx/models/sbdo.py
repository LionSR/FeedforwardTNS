from typing import Any
from functools import partial

from flax import linen as nn
import jax
from jax import numpy as jnp
from jax import vmap
from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from math import isqrt

from .mpdo import MPDOOpen, MPDOPeriodic

from .utils import get_orderings_2d_mixed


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
        L = isqrt(N)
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
        VmapSBDO_horizontal = nn.vmap(ma_class, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=1)
        VmapSBDO_vertical = nn.vmap(ma_class, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=1)

        x_shape = x.shape
        x = jnp.atleast_2d(x)
        xr, xc = jnp.split(x, 2, axis=1)

        xr = xr.reshape(x_shape[0], L, L)
        xc = xc.reshape(x_shape[0], L, L)

        xr_transposed = xr.transpose((0, 2, 1))
        xc_transposed = xc.transpose((0, 2, 1))

        x_horizontal = jnp.concatenate((xr, xc), axis=2)
        x_vertical = jnp.concatenate((xr_transposed, xc_transposed), axis=2)

        ρs_horizontal = VmapSBDO_horizontal(name="sbdo_horizontal")(x_horizontal)
        ρs_vertical = VmapSBDO_vertical(name="sbdo_vertical")(x_vertical)
        if self.log_mode:
            log_ρ = jnp.sum(ρs_horizontal, axis=0) + jnp.sum(ρs_vertical, axis=0)
            return log_ρ
        else:
            ρ = jnp.prod(ρs_horizontal, axis=0) * jnp.prod(ρs_vertical, axis=0)
            return ρ


class Lines2DSBDO(nn.Module):
    """
    The LinesSBDOOpen class represents a String Bond Density Operator (SBDO) model.
    It combines multiple MPDOOpen/MPDOPeriodic instances, each corresponding to a
    horizontal and vertical string of sites, and computes the
    resulting state as a sum of the individual MPDOOpen/MPDOPeriodic states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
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
    """Whether to compute the log of the density matrix."""

    def setup(self):
        N, d, D, Χ = self.hilbert.size, self.local_size, self.bond_dim, self.kraus_dim
        L = isqrt(N)
        self._N, self._d, self._D, self._L = N, d, D, L
        ma_class = MPDOPeriodic if self.pbc else MPDOOpen

        self.horizontal_mpdo_list = [
            ma_class(
                hilbert=self.hilbert,
                L=L,
                bond_dim=D,
                kraus_dim=Χ,
                local_size=d,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
                log_mode=self.log_mode,
            )
            for _ in range(L)
        ]

        self.vertical_mpdo_list = [
            ma_class(
                hilbert=self.hilbert,
                L=L,
                bond_dim=D,
                kraus_dim=Χ,
                local_size=d,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
                log_mode=self.log_mode,
            )
            for _ in range(L)
        ]

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        xr, xc = jnp.split(x, 2, axis=1)
        xr = xr.reshape(x_shape[0], self._L, self._L)
        xc = xc.reshape(x_shape[0], self._L, self._L)

        if self.log_mode:
            log_ρ = 0.0
            for mpdo, idx in zip(self.horizontal_mpdo_list, range(self._L)):
                x_idx = jnp.hstack((xr[:, :, idx], xc[:, :, idx]))
                log_ρ += mpdo(x_idx)
            for mpdo, idx in zip(self.vertical_mpdo_list, range(self._L)):
                x_idx = jnp.hstack((xr[:, idx, :], xc[:, idx, :]))
                log_ρ += mpdo(x_idx)
            return log_ρ
        else:
            ρ = 1.0
            for mpdo, idx in zip(self.horizontal_mpdo_list, range(self._L)):
                x_idx = jnp.hstack((xr[:, :, idx], xc[:, :, idx]))
                ρ *= mpdo(x_idx)
            for mpdo, idx in zip(self.vertical_mpdo_list, range(self._L)):
                x_idx = jnp.hstack((xr[:, idx, :], xc[:, idx, :]))
                ρ *= mpdo(x_idx)
            return ρ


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

    def setup(self):
        N, D, Χ = self.hilbert.size, self.bond_dim, self.kraus_dim
        ma_class = MPDOPeriodic if self.pbc else MPDOOpen

        self.mpdo_list = [
            ma_class(
                hilbert=self.hilbert,
                bond_dim=D,
                kraus_dim=Χ,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
                log_mode=self.log_mode,
            )
            for _ in range(self.num_strings)
        ]

        self.orderings = get_orderings_2d_mixed(N)

    def __call__(self, x):
        x = jnp.atleast_2d(x)

        if self.log_mode:
            log_ρ = 0.0
            for mpdo, ordering in zip(self.mpdo_list, self.orderings):
                log_ρ += mpdo(x[:, ordering])
            return log_ρ
        else:
            ρ = 1.0
            for mpdo, ordering in zip(self.mpdo_list, self.orderings):
                ρ *= mpdo(x[:, ordering])
            return ρ


class DiagSBDO_einsum(nn.Module):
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
        self._L, self._d, self._D, self._Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # define diagonal tensors with correct unit cell shape
        unit_cell_shape = (self.num_strings, self._L, self._d, self._D, self._Χ)
        iden_tensors = jnp.ones(unit_cell_shape, dtype=self.param_dtype) / (self._D**2)
        self.all_tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

        # encountered numerical instability with the following initialization
        # self.all_tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)

        def select_tensor(tensor, index):
            return tensor[index, :]

        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        selected_tensors_r = vmap(vmap(select_all_tensors, (0, None)), (None, 0))(self.all_tensors, qn_r)
        selected_tensors_c = vmap(vmap(select_all_tensors, (0, None)), (None, 0))(self.all_tensors, qn_c)

        contracted_tensors = jnp.einsum("sbnik,sbnlk->sbnil", selected_tensors_r, jnp.conj(selected_tensors_c))

        ρs = jnp.sum(jnp.prod(contracted_tensors, axis=-3), axis=(-2, -1))

        if self.log_mode:
            ρs = ρs.astype(self.param_dtype_cplx)
            log_ρ = jnp.sum(jnp.log(ρs), axis=-1)
            log_ρ = log_ρ.reshape(x_shape[:-1])
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=-1)
            ρ = ρ.reshape(x_shape[:-1])
            # print(f"ρ.shape = {ρ.shape}")
            return ρ


class DiagSBDO_scan(nn.Module):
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
        self._L, self._d, self._D, self._Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # define diagonal tensors with correct unit cell shape
        unit_cell_shape = (self.num_strings, self._L, self._d, self._D, self._Χ)
        iden_tensors = jnp.ones(unit_cell_shape, dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

    def __call__(self, x):
        all_tensors = self.tensors

        x = jnp.atleast_2d(x)
        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)

        def select_tensor(tensor, index):
            return tensor[index, :]

        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        selected_tensors_r = vmap(vmap(select_all_tensors, (None, 0)), (0, None))(all_tensors, qn_r)
        selected_tensors_c = vmap(vmap(select_all_tensors, (None, 0)), (0, None))(all_tensors, qn_c)

        def contract_tensors(up_tensor, down_tensor):
            return jnp.einsum("mik,mlk->mil", up_tensor, jnp.conj(down_tensor))

        def contract_all_tensors(all_tensors_r, all_tensors_c):
            return vmap(contract_tensors)(all_tensors_r, all_tensors_c)

        contracted_tensors = vmap(contract_all_tensors)(selected_tensors_r, selected_tensors_c)

        edges = jnp.repeat(
            jnp.ones((self._D, self._D), dtype=self.param_dtype)[jnp.newaxis, :, :],
            contracted_tensors.shape[1],
            axis=0,
        )

        def contract_diagonal_mpdo(tensors, edge):
            def multiply_tensors(left_tensor, right_tensor):
                return jnp.multiply(left_tensor, right_tensor), None

            edge, _ = jax.lax.scan(multiply_tensors, edge, tensors)
            return jnp.sum(edge)

        ρs = vmap(vmap(contract_diagonal_mpdo), (0, None))(contracted_tensors, edges)
        if self.log_mode:
            # log_ρ = jnp.sum(jnp.log(ρs.astype(self.param_dtype_cplx)), axis=0)
            log_ρ = jnp.sum(custom_log(ρs), axis=0)
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=0)
            return ρ


DiagSBDO = DiagSBDO_einsum



@jax.custom_vjp
def custom_log(x):
    return jnp.log(jnp.complex128(x))

def custom_log_fwd(x):
    return custom_log(x), x

def custom_log_bwd(res, g):
    x = res
    return (g / x,)

custom_log.defvjp(custom_log_fwd, custom_log_bwd)
