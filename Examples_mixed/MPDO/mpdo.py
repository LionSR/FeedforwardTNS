from typing import Any, Optional

from flax import linen as nn
import jax
from jax import numpy as jnp
from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex


class MPDOPeriodic(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) for a quantum mixed state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \mathrm{Tr} \left[ A[s_1,s_1']\dots A[s_N, s_N'] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1, s_1']` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Bond dimension of the MPDO tensors."""
    diag: bool = False
    """Whether or not to use diagonal matrices in the MPDO tensors."""
    symperiod: Optional[bool] = None
    """
    Periodicity in the chain of MPDO tensors.
    The chain of MPDO tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""

    def setup(self):
        L, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        self._L, self._d, self._D, self._Χ = L, d, D, Χ

        # determine shape of unit cell
        if self.symperiod is None:
            self._symperiod = L
        else:
            self._symperiod = self.symperiod

        if L % self._symperiod == 0 and self._symperiod > 0:
            if self.diag:
                unit_cell_shape = (self._symperiod, d, D, Χ)
            else:
                unit_cell_shape = (self._symperiod, d, D, D, Χ)
        else:
            raise AssertionError("The number of degrees of freedom of the Hilbert space needs to be a multiple of the period of the MPS")

        # define diagonal tensors with correct unit cell shape
        if self.diag:
            iden_tensors = jnp.ones((self._symperiod, d, D, Χ), dtype=self.param_dtype)
        else:
            iden_tensors = jnp.repeat(
                jnp.eye(self.bond_dim, dtype=self.param_dtype)[jnp.newaxis, :, :],
                self._symperiod * d * Χ,
                axis=0,
            )
            iden_tensors = iden_tensors.reshape(self._symperiod, d, D, D, Χ)

        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

    def __call__(self, x):
        # expand diagonal to square matrices if diagonal mps
        if self.diag:
            tensors = jnp.einsum("ijkm,kl->ijklm", self.tensors, jnp.eye(self.tensors.shape[-2]))
        else:
            tensors = self.tensors

        # create all tensors in mps from unit cell
        all_tensors = jnp.tile(tensors, (self._L // self._symperiod, 1, 1, 1, 1))

        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)

        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x.shape[-1]))

        qn_x = self.hilbert.states_to_local_indices(x)

        def contract_mpdo(qn):
            edge = jnp.eye(self._D**2, dtype=self.param_dtype)

            def scan_func(edge, pair):
                tensor, qn_r, qn_c = pair
                tensor_up = tensor[qn_r, :]
                tensor_down = tensor[qn_c, :]
                tensor_contracted = jnp.einsum("ijk,lmk->iljm", tensor_up, jnp.conj(tensor_down))
                matrix = tensor_contracted.reshape(self._D**2, self._D**2)
                edge = edge @ matrix
                return edge, None

            qn_r, qn_c = jax.numpy.split(qn, 2, axis=-1)
            edge, _ = jax.lax.scan(scan_func, edge, (all_tensors, qn_r, qn_c))
            return jnp.trace(edge)

        # ρ = jax.vmap(contract_mpdo, (None, 0))(all_tensors, qn_x)
        ρ = jax.vmap(contract_mpdo)(qn_x)
        return jnp.log(ρ)


class MPDOOpen(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) for a quantum mixed state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \mathrm{Tr} \left[ A[s_1,s_1']\dots A[s_N, s_N'] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1, s_1']` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Bond dimension of the MPDO tensors."""
    diag: bool = False
    """Whether or not to use diagonal matrices in the MPDO tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""

    def setup(self):
        L, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim

        self._L, self._d, self._D, self._Χ = L, d, D, Χ

        # determine shape of unit cell
        # self.left_tensors = self.param("left_tensors", self.kernel_init, (d, D, Χ), self.param_dtype)
        # self.right_tensors = self.param("right_tensors", self.kernel_init, (d, D, Χ), self.param_dtype)

        iden_boundary_tensor = jnp.ones((d, D, Χ), dtype=self.param_dtype)
        self.left_tensors = self.param("left_tensors", self.kernel_init, (d, D, Χ), self.param_dtype) + iden_boundary_tensor
        self.right_tensors = self.param("right_tensors", self.kernel_init, (d, D, Χ), self.param_dtype) + iden_boundary_tensor

        if self.diag:
            unit_cell_shape = (L - 2, d, D, Χ)
        else:
            unit_cell_shape = (L - 2, d, D, D, Χ)

        # define diagonal tensors with correct unit cell shape
        if self.diag:
            iden_tensors = jnp.ones((L - 2, d, D, Χ), dtype=self.param_dtype)
        else:
            iden_tensors = jnp.repeat(
                jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :],
                (L - 2) * d * Χ,
                axis=0,
            )
            iden_tensors = iden_tensors.reshape(L - 2, d, D, D, Χ)

        self.middle_tensors = self.param("middle_tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

    def __call__(self, x):
        # expand diagonal to square matrices if diagonal mps
        if self.diag:
            middle_tensors = jnp.einsum(
                "ijkm,kl->ijklm",
                self.middle_tensors,
                jnp.eye(self.middle_tensors.shape[-2]),
            )
        else:
            middle_tensors = self.middle_tensors

        left_tensors = self.left_tensors
        right_tensors = self.right_tensors

        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        qn_x = self.hilbert.states_to_local_indices(x)

        def contract_mpdo(qn):
            # left_tensors, middle_tensors, right_tensors = tensors
            qn_r, qn_c = jax.numpy.split(qn, 2, axis=-1)

            left_edge_up = left_tensors[qn_r[1], :]
            left_edge_down = left_tensors[qn_c[1], :]
            left_edge = jnp.einsum("ik,jk->ij", left_edge_up, jnp.conj(left_edge_down))
            edge = left_edge

            def scan_func(edge, pair):
                tensor, qn_r, qn_c = pair
                tensor_up = tensor[qn_r, :]
                tensor_down = tensor[qn_c, :]
                triangle_tensor = jnp.einsum("ijk,il->jkl", tensor_up, edge)
                edge = jnp.einsum("jkl,lmk->jm", triangle_tensor, jnp.conj(tensor_down))
                return edge, None

            edge, _ = jax.lax.scan(scan_func, edge, (middle_tensors, qn_r[1:-1], qn_c[1:-1]))

            right_edge_up = right_tensors[qn_r[-1], :]
            right_edge_down = right_tensors[qn_c[-1], :]
            right_edge = jnp.einsum("ik,jk->ij", right_edge_up, jnp.conj(right_edge_down))

            # edge = edge.reshape([self._D**2])
            # right_edge = right_edge.reshape([self._D**2])
            # edge = jnp.dot(edge, right_edge)
            edge = jnp.einsum("ij,ij->", edge, right_edge)
            return edge

        # ρ = jax.vmap(contract_mpdo, (None, 0))((left_tensors, middle_tensors, right_tensors), qn_x)
        ρ = jax.vmap(contract_mpdo)(qn_x)

        return jnp.log(ρ)


class MPDOOpen2(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) with open boundary conditions for a quantum mixed state of discrete
    degrees of freedom, wrapped as a Jax machine.

    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \sum_{\alpha_1, \dots, \alpha_{N-1}}
    A[s_1, s_1']^{\alpha_1} \dots A[s_N, s_N']^{\alpha_{N-1}},

    for arbitrary local quantum numbers :math:`s_i`, where :math:`A^{\alpha_i}[s_i, s_i']` is a tensor
    of dimensions (bdim, bdim), depending on the value of the local quantum number :math:`s_i`
    and the bond index :math:`\alpha_{i}` connecting the adjacent tensors.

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
    """Whether to compute the log of the wavefunction."""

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
        ρ = jax.vmap(self.contract_mpdo)(qn_x)
        return ρ

    def contract_mpdo(self, qn):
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
