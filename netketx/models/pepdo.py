from abc import ABC, abstractmethod

from typing import Any

from flax import linen as nn
import jax
from jax import numpy as jnp
from jax.nn.initializers import normal
from jax.lax import dynamic_update_slice

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from math import isqrt


from netketx.nn import tensor_svd, tensor_svd_truncated
from netketx.nn import tensor_svd_eigh, tensor_svd_truncated_eigh

DEFAULT_EPS = 1e-12


class AbstractPEPDOOpen(nn.Module, ABC):
    hilbert: HomogeneousHilbert
    bond_dim: int
    kraus_dim: int
    c: int = 2
    eps: float = DEFAULT_EPS
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        L = isqrt(N)
        self._N, self._d, self._D, self._Χ = N, d, D, Χ
        self._Dmax = self.c * D * D
        self._L = L

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # is the following consistent with the load_from_smaller_model method?

        corner_shape = (d, D, D, Χ)
        iden_corner = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :], d * Χ, axis=0)
        iden_corner = iden_corner.reshape(corner_shape)
        self.left_up_corner = self.param("left_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.left_dn_corner = self.param("left_dn_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_dn_corner = self.param("right_dn_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner

        border_shape = (L - 2, d, D, D, D, Χ)
        iden_border = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :], (L - 2) * d * D * Χ, axis=0)
        iden_border = iden_border.reshape(border_shape)
        self.up_border = self.param("up_border", self.kernel_init, border_shape, self.param_dtype) + iden_border
        self.dn_border = self.param("dn_border", self.kernel_init, border_shape, self.param_dtype) + iden_border
        self.left_border = self.param("left_border", self.kernel_init, border_shape, self.param_dtype) + iden_border
        self.right_border = self.param("right_border", self.kernel_init, border_shape, self.param_dtype) + iden_border

        grid_shape = (L - 2, L - 2, d, D, D, D, D, Χ)
        iden_grid = jnp.repeat(jnp.eye(D**2, dtype=self.param_dtype)[jnp.newaxis, :, :], (L - 2) * (L - 2) * d * Χ, axis=0)
        iden_grid = iden_grid.reshape(grid_shape)
        self.grid = self.param("grid", self.kernel_init, (L - 2, L - 2, d, D, D, D, D, Χ), self.param_dtype) + iden_grid

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)

        qn_r, qn_c = jax.numpy.split(qn_x, 2, axis=-1)

        qn_r = qn_r.reshape(-1, self._L, self._L)
        qn_c = qn_c.reshape(-1, self._L, self._L)

        ρ = jax.vmap(self.contract_pepdo)(qn_r, qn_c)
        ρ = ρ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ρ.astype(self.param_dtype_cplx))
        else:
            return ρ

    @abstractmethod
    def contract_pepdo(self, qn_r, qn_c):
        pass


class PEPDOOpenDummy(AbstractPEPDOOpen):
    def contract_pepdo(self, qn_r, qn_c):
        return 0


class PEPDOOpen(AbstractPEPDOOpen):
    svd_type: str = "eigh"  # default to 'eigh', can also be 'builtin'

    def contract_pepdo(self, qn_r, qn_c):
        L = self._L
        D = self._D
        Dmax = self._Dmax
        Dp0 = D**2

        # Choose the appropriate tensor_svd function based on svd_type
        if self.svd_type == "eigh":
            tensor_svd_func = tensor_svd_eigh
            tensor_svd_truncated_func = tensor_svd_truncated_eigh
        elif self.svd_type == "builtin":
            tensor_svd_func = tensor_svd
            tensor_svd_truncated_func = tensor_svd_truncated
        else:
            raise ValueError(f"Invalid svd_type: {self.svd_type}")

        @jax.checkpoint
        def select_and_contract_corner(tensor, index_r, index_c):
            corner_boundary_tensor = jnp.einsum("ijl,abl->iajb", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            return corner_boundary_tensor.reshape((Dp0, Dp0))

        boundary_left_up = select_and_contract_corner(self.left_up_corner, qn_r[0, 0], qn_c[0, 0])
        boundary_left_dn = select_and_contract_corner(self.left_dn_corner, qn_r[-1, 0], qn_c[-1, 0])
        boundary_right_up = select_and_contract_corner(self.right_up_corner, qn_r[0, -1], qn_c[0, -1])
        boundary_right_dn = select_and_contract_corner(self.right_dn_corner, qn_r[-1, -1], qn_c[-1, -1])

        @jax.checkpoint
        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            boundary_middle = jnp.einsum("ijkl,abcl->iajbkc", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            boundary_middle = boundary_middle.reshape((Dp0, Dp0, Dp0))
            return boundary_middle

        boundary_middle_up = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        boundary_middle_dn = jax.vmap(select_and_contract_border_tensor)(self.dn_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))

        @jax.checkpoint
        def contract_corner_tensors(border_selected, boundary):
            boundary = jnp.einsum("ml,lio->mio", boundary, border_selected)
            boundary = boundary.reshape([-1, Dp0])
            return boundary

        @jax.checkpoint
        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            contracted = jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0, Dp0))
            return contracted

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("lijk,mnl->minjk", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            Dp0 = contracted_shape[-1]
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], Dp0])
            return contracted

        @jax.checkpoint
        def contract_and_pad_left_corner(boundary_tensor1, boundary_tensor2):
            Dp = boundary_tensor2.shape[1]
            boundary_two = jnp.einsum("mo,mnk->onk", boundary_tensor1, boundary_tensor2)
            U, S, Vh = tensor_svd_func(boundary_two, [0], [1, 2])
            boundary1_nopad = jnp.einsum("om,m->mo", U, S)
            boundary1_padded = jnp.zeros((Dmax, Dp0), dtype=self.param_dtype)
            boundary1_padded = dynamic_update_slice(boundary1_padded, boundary1_nopad, (0, 0))
            boundary2_padded = jnp.zeros((Dmax, Dp, Dp0), dtype=self.param_dtype)
            boundary2_padded = dynamic_update_slice(boundary2_padded, Vh, (0, 0, 0))
            return boundary1_padded, boundary2_padded

        @jax.checkpoint
        def contract_and_pad_right_corner(carry_end, boundary):
            boundary_two = jnp.einsum("mo,nmk->onk", boundary, carry_end)
            U, S, Vh = tensor_svd_func(boundary_two, [0], [1, 2])
            boundary_nopad = jnp.einsum("om,m->mo", U, S)
            boundary_padded = jnp.zeros((Dmax, Dp0), dtype=self.param_dtype)
            boundary_padded = dynamic_update_slice(boundary_padded, boundary_nopad, (0, 0))
            boundary2 = jnp.swapaxes(Vh, 0, 1)
            boundary2_padded = jnp.zeros((Dmax, Dmax, Dp0), dtype=self.param_dtype)
            boundary2_padded = dynamic_update_slice(boundary2_padded, boundary2, (0, 0, 0))
            return boundary_padded, boundary2_padded

        @jax.checkpoint
        def scan_fn(carry, inputs):
            carry_next = inputs
            carry_two = jnp.einsum("mio,ijk->mojk", carry, carry_next)
            U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_func(carry_two, [0, 1], [2, 3], Dmax)
            carry_truncated = jnp.einsum("moi,i->mio", U_carry, S_carry)
            return carry_next_truncated, carry_truncated

        for idx in range(L // 2 - 1):
            idx_up, idx_dn = idx, -idx - 1

            left_border_up_selected = select_and_contract_border_tensor(self.left_border[idx_up, ...], (qn_r[idx_up + 1, 0], qn_c[idx_up + 1, 0]))
            left_border_dn_selected = select_and_contract_border_tensor(self.left_border[idx_dn, ...], (qn_r[idx_dn - 1, 0], qn_c[idx_dn - 1, 0]))
            right_border_up_selected = select_and_contract_border_tensor(self.right_border[idx_up, ...], (qn_r[idx_up + 1, -1], qn_c[idx_up + 1, -1]))
            right_border_dn_selected = select_and_contract_border_tensor(self.right_border[idx_dn, ...], (qn_r[idx_dn - 1, -1], qn_c[idx_dn - 1, -1]))

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_up, :], (qn_r[idx_up + 1, 1:-1], qn_c[idx_up + 1, 1:-1]))
            grid_middle_dn_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_dn, :], (qn_r[idx_dn - 1, 1:-1], qn_c[idx_dn - 1, 1:-1]))

            boundary_middle_up_tensors = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn_tensors = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_dn_selected, boundary_middle_dn)

            boundary_left_up2 = boundary_middle_up_tensors[0, ...]
            boundary_left_dn2 = boundary_middle_dn_tensors[0, ...]

            boundary_left_up, boundary_left_up2_padded = contract_and_pad_left_corner(boundary_left_up, boundary_left_up2)
            boundary_left_dn, boundary_left_dn2_padded = contract_and_pad_left_corner(boundary_left_dn, boundary_left_dn2)

            carry_end_up, boundary_middle_up_shifted = jax.lax.scan(scan_fn, boundary_left_up2_padded, boundary_middle_up_tensors[1:, ...])
            carry_end_dn, boundary_middle_dn_shifted = jax.lax.scan(scan_fn, boundary_left_dn2_padded, boundary_middle_dn_tensors[1:, ...])

            boundary_right_up, boundary_right_up2_padded = contract_and_pad_right_corner(carry_end_up, boundary_right_up)
            boundary_right_dn, boundary_right_dn2_padded = contract_and_pad_right_corner(carry_end_dn, boundary_right_dn)

            boundary_right_up2_padded = jnp.expand_dims(boundary_right_up2_padded, axis=0)
            boundary_right_dn2_padded = jnp.expand_dims(boundary_right_dn2_padded, axis=0)
            boundary_middle_up = jnp.concatenate([boundary_middle_up_shifted, boundary_right_up2_padded], axis=0)
            boundary_middle_dn = jnp.concatenate([boundary_middle_dn_shifted, boundary_right_dn2_padded], axis=0)

        left_edge = jnp.einsum("ml,il->mi", boundary_left_dn, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_dn, boundary_right_up)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        rho = jnp.einsum("mi,mi->", edge, right_edge)
        return rho


class PEPDOOpenExactOne(AbstractPEPDOOpen):
    def contract_pepdo(self, qn_r, qn_c):
        L = self._L
        D = self._D
        Dp0 = D**2

        @jax.checkpoint
        def select_and_contract_corner(tensor, index_r, index_c):
            corner_boundary_tensor = jnp.einsum("ijl,abl->iajb", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            return corner_boundary_tensor.reshape((Dp0, Dp0))

        boundary_left_up = select_and_contract_corner(self.left_up_corner, qn_r[0, 0], qn_c[0, 0])
        boundary_left_dn = select_and_contract_corner(self.left_dn_corner, qn_r[-1, 0], qn_c[-1, 0])
        boundary_right_up = select_and_contract_corner(self.right_up_corner, qn_r[0, -1], qn_c[0, -1])
        boundary_right_dn = select_and_contract_corner(self.right_dn_corner, qn_r[-1, -1], qn_c[-1, -1])

        @jax.checkpoint
        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            boundary_middle = jnp.einsum("ijkl,abcl->iajbkc", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            boundary_middle = boundary_middle.reshape((Dp0, Dp0, Dp0))
            return boundary_middle

        boundary_middle_up = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        boundary_middle_dn = jax.vmap(select_and_contract_border_tensor)(self.dn_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))

        @jax.checkpoint
        def contract_corner_tensors(border_selected, boundary):
            boundary = jnp.einsum("ml,lio->mio", boundary, border_selected)
            boundary = boundary.reshape([-1, Dp0])
            return boundary

        @jax.checkpoint
        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            contracted = jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0, Dp0))
            return contracted

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("lijk,mnl->minjk", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            Dp0 = contracted_shape[-1]
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], Dp0])
            return contracted

        for idx in range(L // 2 - 1):
            idx_up, idx_dn = idx, -idx - 1

            left_border_up_selected = select_and_contract_border_tensor(self.left_border[idx_up, ...], (qn_r[idx_up + 1, 0], qn_c[idx_up + 1, 0]))
            left_border_dn_selected = select_and_contract_border_tensor(self.left_border[idx_dn, ...], (qn_r[idx_dn - 1, 0], qn_c[idx_dn - 1, 0]))
            right_border_up_selected = select_and_contract_border_tensor(self.right_border[idx_up, ...], (qn_r[idx_up + 1, -1], qn_c[idx_up + 1, -1]))
            right_border_dn_selected = select_and_contract_border_tensor(self.right_border[idx_dn, ...], (qn_r[idx_dn - 1, -1], qn_c[idx_dn - 1, -1]))

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_up, :], (qn_r[idx_up + 1, 1:-1], qn_c[idx_up + 1, 1:-1]))
            grid_middle_dn_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_dn, :], (qn_r[idx_dn - 1, 1:-1], qn_c[idx_dn - 1, 1:-1]))

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_dn_selected, boundary_middle_dn)

        # these two are equivalent
        # left_edge = jnp.einsum("il,jl->ji", boundary_left_up, boundary_left_dn)
        # right_edge = jnp.einsum("il,jl->ji", boundary_right_up, boundary_right_dn)
        left_edge = jnp.einsum("ml,il->mi", boundary_left_dn, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_dn, boundary_right_up)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            # triangle_tensor = jnp.einsum("ji,ikl->jkl", edge, tensor_up)
            # edge = jnp.einsum("jkl,jml->mk", triangle_tensor, tensor_dn)
            triangle_tensor = jnp.einsum("ji,ikl->jkl", edge, tensor_up)
            edge = jnp.einsum("jkl,jml->mk", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        rho = jnp.einsum("mi,mi->", edge, right_edge)
        return rho


class PEPDOOpenExactUpDn(AbstractPEPDOOpen):
    def contract_pepdo(self, qn_r, qn_c):
        L = self._L
        D = self._D
        Dp0 = D**2

        @jax.checkpoint
        def select_and_contract_corner(tensor, index_r, index_c):
            corner_boundary_tensor = jnp.einsum("ijl,abl->iajb", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            return corner_boundary_tensor.reshape((Dp0, Dp0))

        boundary_left_up = select_and_contract_corner(self.left_up_corner, qn_r[0, 0], qn_c[0, 0])
        boundary_left_dn = select_and_contract_corner(self.left_dn_corner, qn_r[-1, 0], qn_c[-1, 0])
        boundary_right_up = select_and_contract_corner(self.right_up_corner, qn_r[0, -1], qn_c[0, -1])
        boundary_right_dn = select_and_contract_corner(self.right_dn_corner, qn_r[-1, -1], qn_c[-1, -1])

        @jax.checkpoint
        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            contracted = jnp.einsum("ijkl,abcl->iajbkc", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0))
            return contracted

        boundary_middle_up = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        boundary_middle_dn = jax.vmap(select_and_contract_border_tensor)(self.dn_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))

        @jax.checkpoint
        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            contracted = jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0, Dp0))
            return contracted

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            Dp0 = contracted_shape[-1]
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], Dp0])
            return contracted

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor_dn(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            Dp0 = contracted_shape[-1]
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], Dp0])
            return contracted

        @jax.checkpoint
        def contract_corner_tensors_up(border_selected, boundary):
            boundary = jnp.einsum("ijl,mi->jml", border_selected, boundary)
            boundary = boundary.reshape([-1, Dp0])
            return boundary

        @jax.checkpoint
        def contract_corner_tensors_dn(border_selected, boundary):
            boundary = jnp.einsum("ijl,ml->mji", border_selected, boundary)
            boundary = boundary.reshape([-1, Dp0])
            return boundary

        for idx in range(L // 2 - 1):
            idx_up, idx_dn = idx, -idx - 1

            left_border_up_selected = select_and_contract_border_tensor(self.left_border[idx_up, ...], (qn_r[idx_up + 1, 0], qn_c[idx_up + 1, 0]))
            left_border_dn_selected = select_and_contract_border_tensor(self.left_border[idx_dn, ...], (qn_r[idx_dn - 1, 0], qn_c[idx_dn - 1, 0]))
            right_border_up_selected = select_and_contract_border_tensor(self.right_border[idx_up, ...], (qn_r[idx_up + 1, -1], qn_c[idx_up + 1, -1]))
            right_border_dn_selected = select_and_contract_border_tensor(self.right_border[idx_dn, ...], (qn_r[idx_dn - 1, -1], qn_c[idx_dn - 1, -1]))

            boundary_left_up = contract_corner_tensors_up(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors_dn(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors_up(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors_dn(right_border_dn_selected, boundary_right_dn)

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_up, :], (qn_r[idx_up + 1, 1:-1], qn_c[idx_up + 1, 1:-1]))
            grid_middle_dn_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_dn, :], (qn_r[idx_dn - 1, 1:-1], qn_c[idx_dn - 1, 1:-1]))

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor_up)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor_dn)(grid_middle_dn_selected, boundary_middle_dn)

        left_edge = jnp.einsum("il,ml->mi", boundary_left_up, boundary_left_dn)
        right_edge = jnp.einsum("il,ml->mi", boundary_right_up, boundary_right_dn)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        rho = jnp.einsum("mi,mi->", edge, right_edge)
        return rho


PEPDOOpenExact = PEPDOOpenExactOne
# PEPDOOpenExact = PEPDOOpenExactUpDn

