from typing import Any

from flax import linen as nn
import jax
from jax import numpy as jnp

from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from math import isqrt

from svd_safe import tensor_svd, tensor_svd_reduced, tensor_svd_truncated


class PEPSOpenExact_svd(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self._N, self._d, self._D = N, d, D
        L = isqrt(N)
        self._L = L

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        corner_shape = (d, D, D)
        iden_corner = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, ...], d, axis=0)
        iden_corner = iden_corner.reshape(corner_shape)

        self.left_up_corner = self.param("left_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.left_down_corner = self.param("left_down_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_down_corner = self.param("right_down_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner

        border_shape = (L - 2, d, D, D, D)
        self.up_border = self.param("up_border", self.kernel_init, border_shape, self.param_dtype)
        self.left_border = self.param("left_border", self.kernel_init, border_shape, self.param_dtype)
        self.right_border = self.param("right_border", self.kernel_init, border_shape, self.param_dtype)
        self.down_border = self.param("down_border", self.kernel_init, border_shape, self.param_dtype)

        grid_shape = (L - 2, L - 2, d, D, D, D, D)
        self.grid = self.param("grid", self.kernel_init, grid_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = qn_x.reshape((-1, self._L, self._L))

        ψ = jax.vmap(self.contract_peps)(qn_x)
        ψ = ψ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ψ.astype(self.param_dtype_cplx))
        else:
            return ψ

    def contract_peps(self, qn):
        D = self._D

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_down = self.left_down_corner[qn[-1, 0], ...]

        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_down = self.right_down_corner[qn[-1, -1], ...]

        boundary_left_up2 = self.up_border[0, qn[0, 1], ...]
        boundary_left_down2 = self.down_border[0, qn[-1, 1], ...]

        boundary_right_up2 = self.up_border[-1, qn[0, -2], ...]
        boundary_right_down2 = self.down_border[-1, qn[-1, -2], ...]

        def select_tensor(tensor, index):
            return tensor[index, ...]

        def contract_boundary_tensors(border_selected, boundary):
            # boundary = jnp.einsum("lio,ml->mio", border_selected, boundary)
            boundary = jnp.einsum("ml,lio->mio", boundary, border_selected)
            boundary = boundary.reshape([-1, D])
            return boundary

        def contract_middle_mpo_mps_tensor(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("lijk,mnl->minjk", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], -1])
            return contracted

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border[1:-1, ...], qn[0, 2:-2])
        boundary_middle_down = jax.vmap(select_tensor)(self.down_border[1:-1, ...], qn[-1, 2:-2])

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")

            left_border_up_selected = self.left_border[idx, qn[idx + 1, 0], ...]
            left_border_down_selected = self.left_border[-idx - 1, qn[-idx - 2, 0], ...]
            right_border_up_selected = self.right_border[idx, qn[idx + 1, -1], ...]
            right_border_down_selected = self.right_border[-idx - 1, qn[-idx - 2, -1], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_down_selected.shape = {left_border_down_selected.shape}")
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_down_selected.shape = {right_border_down_selected.shape}")

            boundary_left_up = contract_boundary_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_down = contract_boundary_tensors(left_border_down_selected, boundary_left_down)
            boundary_right_up = contract_boundary_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_down = contract_boundary_tensors(right_border_down_selected, boundary_right_down)
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

            left_border_up2_selected = select_tensor(self.grid[idx, 0, ...], qn[idx + 1, 1])
            left_border_down2_selected = select_tensor(self.grid[-idx - 1, 0, ...], qn[-idx - 2, 1])
            right_border_up2_selected = select_tensor(self.grid[idx, -1, ...], qn[idx + 1, -2])
            right_border_down2_selected = select_tensor(self.grid[-idx - 1, -1, ...], qn[-idx - 2, -2])

            boundary_left_up2 = contract_middle_mpo_mps_tensor(left_border_up2_selected, boundary_left_up2)
            boundary_left_down2 = contract_middle_mpo_mps_tensor(left_border_down2_selected, boundary_left_down2)
            boundary_right_up2 = contract_middle_mpo_mps_tensor(right_border_up2_selected, boundary_right_up2)
            boundary_right_down2 = contract_middle_mpo_mps_tensor(right_border_down2_selected, boundary_right_down2)

            boundary_left_up_two = jnp.einsum("mo,mnk->onk", boundary_left_up, boundary_left_up2)
            U_left_up, S_left_up, boundary_left_up2 = tensor_svd(boundary_left_up_two, [0], [1, 2])
            boundary_left_up = jnp.einsum("om,m->mo", U_left_up, S_left_up)

            boundary_left_down_two = jnp.einsum("mo,mnk->onk", boundary_left_down, boundary_left_down2)
            U_left_down, S_left_down, boundary_left_down2 = tensor_svd(boundary_left_down_two, [0], [1, 2])
            boundary_left_down = jnp.einsum("om,m->mo", U_left_down, S_left_down)

            boundary_right_up_two = jnp.einsum("mo,nmk->onk", boundary_right_up, boundary_right_up2)
            U_right_up, S_right_up, V_right_up = tensor_svd(boundary_right_up_two, [0], [1, 2])
            boundary_right_up = jnp.einsum("om,m->mo", U_right_up, S_right_up)
            boundary_right_up2 = V_right_up.transpose([1, 0, 2])

            boundary_right_down_two = jnp.einsum("mo,nmk->onk", boundary_right_down, boundary_right_down2)
            U_right_down, S_right_down, V_right_down = tensor_svd(boundary_right_down_two, [0], [1, 2])
            boundary_right_down = jnp.einsum("om,m->mo", U_right_down, S_right_down)
            boundary_right_down2 = V_right_down.transpose([1, 0, 2])

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx, 1:-1], qn[idx + 1, 2:-2])
            grid_middle_down_selected = jax.vmap(select_tensor)(self.grid[-idx - 1, 1:-1], qn[-idx - 2, 2:-2])
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_down_selected.shape = {grid_middle_down_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_down_selected, boundary_middle_down)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        left_edge = jnp.einsum("ml,il->mi", boundary_left_down, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_down, boundary_right_up)

        triangle_tensor_left = jnp.einsum("mi,ijl->mjl", left_edge, boundary_left_up2)
        left_edge = jnp.einsum("mjl,mnl->nj", triangle_tensor_left, boundary_left_down2)
        triangle_tensor_right = jnp.einsum("mi,jil->mjl", right_edge, boundary_right_up2)
        right_edge = jnp.einsum("mjl,nml->nj", triangle_tensor_right, boundary_right_down2)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        psi = jnp.einsum("mi,mi->", edge, right_edge)
        return psi


class PEPSOpenExact_two(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self._N, self._d, self._D = N, d, D
        if self.Lx is None and self.Ly is None:
            L = isqrt(N)
            self._L = L

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        corner_shape = (d, D, D)
        iden_corner = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, ...], d, axis=0)
        iden_corner = iden_corner.reshape(corner_shape)

        self.left_up_corner = self.param("left_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.left_down_corner = self.param("left_down_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_down_corner = self.param("right_down_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner

        border_shape = (L - 2, d, D, D, D)
        self.up_border = self.param("up_border", self.kernel_init, border_shape, self.param_dtype)
        self.left_border = self.param("left_border", self.kernel_init, border_shape, self.param_dtype)
        self.right_border = self.param("right_border", self.kernel_init, border_shape, self.param_dtype)
        self.down_border = self.param("down_border", self.kernel_init, border_shape, self.param_dtype)

        grid_shape = (L - 2, L - 2, d, D, D, D, D)
        self.grid = self.param("grid", self.kernel_init, grid_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = qn_x.reshape((-1, self._L, self._L))

        ψ = jax.vmap(self.contract_peps)(qn_x)
        ψ = ψ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ψ.astype(self.param_dtype_cplx))
        else:
            return ψ

    def contract_peps(self, qn):
        D = self._D

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_down = self.left_down_corner[qn[-1, 0], ...]

        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_down = self.right_down_corner[qn[-1, -1], ...]

        boundary_left_up2 = self.up_border[0, qn[0, 1], ...]
        boundary_left_down2 = self.down_border[0, qn[-1, 1], ...]

        boundary_right_up2 = self.up_border[-1, qn[0, -2], ...]
        boundary_right_down2 = self.down_border[-1, qn[-1, -2], ...]

        def select_tensor(tensor, index):
            return tensor[index, ...]

        def contract_boundary_tensors(border_selected, boundary):
            # boundary = jnp.einsum("lio,ml->mio", border_selected, boundary)
            boundary = jnp.einsum("ml,lio->mio", boundary, border_selected)
            boundary = boundary.reshape([-1, D])
            return boundary

        def contract_middle_mpo_mps_tensor(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("lijk,mnl->minjk", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], -1])
            return contracted

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border[1:-1, ...], qn[0, 2:-2])
        boundary_middle_down = jax.vmap(select_tensor)(self.down_border[1:-1, ...], qn[-1, 2:-2])

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")

            left_border_up_selected = self.left_border[idx, qn[idx + 1, 0], ...]
            left_border_down_selected = self.left_border[-idx - 1, qn[-idx - 2, 0], ...]
            right_border_up_selected = self.right_border[idx, qn[idx + 1, -1], ...]
            right_border_down_selected = self.right_border[-idx - 1, qn[-idx - 2, -1], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_down_selected.shape = {left_border_down_selected.shape}")
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_down_selected.shape = {right_border_down_selected.shape}")

            boundary_left_up = contract_boundary_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_down = contract_boundary_tensors(left_border_down_selected, boundary_left_down)
            boundary_right_up = contract_boundary_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_down = contract_boundary_tensors(right_border_down_selected, boundary_right_down)
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

            left_border_up2_selected = select_tensor(self.grid[idx, 0, ...], qn[idx + 1, 1])
            left_border_down2_selected = select_tensor(self.grid[-idx - 1, 0, ...], qn[-idx - 2, 1])
            right_border_up2_selected = select_tensor(self.grid[idx, -1, ...], qn[idx + 1, -2])
            right_border_down2_selected = select_tensor(self.grid[-idx - 1, -1, ...], qn[-idx - 2, -2])

            boundary_left_up2 = contract_middle_mpo_mps_tensor(left_border_up2_selected, boundary_left_up2)
            boundary_left_down2 = contract_middle_mpo_mps_tensor(left_border_down2_selected, boundary_left_down2)
            boundary_right_up2 = contract_middle_mpo_mps_tensor(right_border_up2_selected, boundary_right_up2)
            boundary_right_down2 = contract_middle_mpo_mps_tensor(right_border_down2_selected, boundary_right_down2)

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx, 1:-1], qn[idx + 1, 2:-2])
            grid_middle_down_selected = jax.vmap(select_tensor)(self.grid[-idx - 1, 1:-1], qn[-idx - 2, 2:-2])
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_down_selected.shape = {grid_middle_down_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_down_selected, boundary_middle_down)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        left_edge = jnp.einsum("ml,il->mi", boundary_left_down, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_down, boundary_right_up)

        triangle_tensor_left = jnp.einsum("mi,ijl->mjl", left_edge, boundary_left_up2)
        left_edge = jnp.einsum("mjl,mnl->nj", triangle_tensor_left, boundary_left_down2)
        triangle_tensor_right = jnp.einsum("mi,jil->mjl", right_edge, boundary_right_up2)
        right_edge = jnp.einsum("mjl,nml->nj", triangle_tensor_right, boundary_right_down2)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        psi = jnp.einsum("mi,mi->", edge, right_edge)
        return psi


class PEPSOpenExact(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self._N, self._d, self._D = N, d, D
        L = isqrt(N)
        self._L = L

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        corner_shape = (d, D, D)
        iden_corner = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, ...], d, axis=0)
        iden_corner = iden_corner.reshape(corner_shape)

        self.left_up_corner = self.param("left_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.left_down_corner = self.param("left_down_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_down_corner = self.param("right_down_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner

        border_shape = (L - 2, d, D, D, D)
        self.up_border = self.param("up_border", self.kernel_init, border_shape, self.param_dtype)
        self.left_border = self.param("left_border", self.kernel_init, border_shape, self.param_dtype)
        self.right_border = self.param("right_border", self.kernel_init, border_shape, self.param_dtype)
        self.down_border = self.param("down_border", self.kernel_init, border_shape, self.param_dtype)

        grid_shape = (L - 2, L - 2, d, D, D, D, D)
        self.grid = self.param("grid", self.kernel_init, grid_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = qn_x.reshape((-1, self._L, self._L))

        ψ = jax.vmap(self.contract_peps)(qn_x)
        ψ = ψ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ψ.astype(self.param_dtype_cplx))
        else:
            return ψ

    def contract_peps(self, qn):
        D = self._D

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_down = self.left_down_corner[qn[-1, 0], ...]

        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_down = self.right_down_corner[qn[-1, -1], ...]

        def select_tensor(tensor, index):
            return tensor[index, ...]

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        boundary_middle_down = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        def contract_boundary_tensors(border_selected, boundary):
            # boundary = jnp.einsum("lio,ml->mio", border_selected, boundary)
            boundary = jnp.einsum("ml,lio->mio", boundary, border_selected)
            boundary = boundary.reshape([-1, D])
            return boundary

        def contract_middle_mpo_mps_tensor(mpo_tensor, mps_tensor):
            # contracted = jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)
            contracted = jnp.einsum("lijk,mnl->minjk", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], -1])
            return contracted

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            left_border_up_selected = self.left_border[idx, qn[idx + 1, 0], ...]
            left_border_down_selected = self.left_border[-idx - 1, qn[-idx - 2, 0], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_down_selected.shape = {left_border_down_selected.shape}")

            right_border_up_selected = self.right_border[idx, qn[idx + 1, -1], ...]
            right_border_down_selected = self.right_border[-idx - 1, qn[-idx - 2, -1], ...]
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_down_selected.shape = {right_border_down_selected.shape}")

            boundary_left_up = contract_boundary_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_down = contract_boundary_tensors(left_border_down_selected, boundary_left_down)
            boundary_right_up = contract_boundary_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_down = contract_boundary_tensors(right_border_down_selected, boundary_right_down)
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx, :], qn[idx + 1, 1:-1])
            grid_middle_down_selected = jax.vmap(select_tensor)(self.grid[-idx - 1, :], qn[-idx - 2, 1:-1])

            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_down_selected.shape = {grid_middle_down_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_down_selected, boundary_middle_down)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        left_edge = jnp.einsum("ml,il->mi", boundary_left_down, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_down, boundary_right_up)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        psi = jnp.einsum("im,im->", edge, right_edge)
        return psi
